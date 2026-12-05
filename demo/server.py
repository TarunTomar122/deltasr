#!/usr/bin/env python3
"""DeltaSR live demo server: one stateful DeltaSR stream behind a WebSocket, plus the page that drives it.

The browser captures a frame, downsizes it to 320x180 and sends the RGBA bytes. The server runs one causal model step
on the newest frame (older frames are dropped) and returns the 1280x720 output as JPEG with its event count and the
4x4-tile recompute mask."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import io
import ipaddress
import json
from pathlib import Path
import socket
import struct
import sys
import time
from urllib.parse import urlparse

import numpy as np
from aiohttp import ClientSession, ClientTimeout, WSMsgType, web
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import engine  # noqa: E402

FRAME_BYTES = engine.W * engine.H * 4


class Session:
    """The single active stream. A new page connection takes it over and starts from a cold state."""

    def __init__(self, live, prep, quality):
        self.live = live
        self.prep = prep
        self.quality = quality
        self.gpu = ThreadPoolExecutor(1, thread_name_prefix="model")
        self.cpu = ThreadPoolExecutor(1, thread_name_prefix="prep")
        self.jpeg = ThreadPoolExecutor(2, thread_name_prefix="jpeg")
        self.ws = None
        self.latest = None
        self.wake = asyncio.Event()
        self.workers = []
        self.default_mode = "sparse" if live.sparse is not None else "fast"

    def encode(self, img, mask, stats):
        t = time.perf_counter()
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "JPEG", quality=self.quality, subsampling=0 if self.quality >= 90 else 2)
        stats["encode_ms"] = (time.perf_counter() - t) * 1000
        head = json.dumps(stats).encode()
        return struct.pack("<I", len(head)) + head + mask.tobytes() + buf.getvalue()

    async def send(self, ws, img, mask, stats):
        loop = asyncio.get_running_loop()
        payload = await loop.run_in_executor(self.jpeg, self.encode, img, mask, stats)
        if not ws.closed:
            try:
                await ws.send_bytes(payload)
            except ConnectionError:
                pass

    async def prepare(self, ws, handoff):
        """Stage 1 (CPU): take the newest frame, compute its flow and block motion, hand it to the GPU stage."""
        loop = asyncio.get_running_loop()
        while not ws.closed:
            await self.wake.wait()
            self.wake.clear()
            if self.latest is None or ws is not self.ws:
                continue
            seq, rgb, dropped = self.latest
            self.latest = None
            item = None
            if self.prep is not None and self.live.mode in ("fast", "sparse"):
                try:
                    item = await loop.run_in_executor(self.cpu, self.prep, rgb)
                except Exception as exc:
                    print(f"prep failed: {exc}", flush=True)
            await handoff.put((seq, rgb, dropped, item))

    async def run(self, ws, handoff):
        """Stage 2 (GPU): one model step per frame, then encode and send in the background."""
        loop = asyncio.get_running_loop()
        while not ws.closed:
            seq, rgb, dropped, item = await handoff.get()
            if ws is not self.ws:
                continue
            try:
                img, mask, stats = await loop.run_in_executor(self.gpu, self.live.step, rgb, item)
            except Exception as exc:  # report to the page and keep serving
                if not ws.closed:
                    await ws.send_str(json.dumps(dict(type="error", message=f"{type(exc).__name__}: {exc}")))
                continue
            stats.update(seq=seq, dropped=dropped)
            asyncio.create_task(self.send(ws, img, mask, stats))

    async def attach(self, ws):
        if self.ws is not None and not self.ws.closed:
            await self.ws.close(message=b"replaced")
        for worker in self.workers:
            worker.cancel()
        self.ws = ws
        self.latest = None
        await asyncio.get_running_loop().run_in_executor(self.gpu, self.live.set_mode, self.default_mode)
        await asyncio.get_running_loop().run_in_executor(self.gpu, self.live.reset)
        handoff = asyncio.Queue(maxsize=1)
        self.workers = [asyncio.create_task(self.prepare(ws, handoff)), asyncio.create_task(self.run(ws, handoff))]

    def offer(self, data):
        if len(data) != 4 + FRAME_BYTES:
            return
        seq = struct.unpack_from("<I", data)[0]
        rgba = np.frombuffer(data, np.uint8, offset=4).reshape(engine.H, engine.W, 4)
        dropped = 0 if self.latest is None else self.latest[2] + 1
        self.latest = (seq, rgba[..., :3], dropped)
        self.wake.set()


async def ws_handler(request):
    session = request.app["session"]
    live = session.live
    ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024, heartbeat=20)
    await ws.prepare(request)
    await session.attach(ws)
    await ws.send_str(json.dumps(dict(type="hello", device=live.device, tau=live.tau, w=engine.W, h=engine.H,
                                      dense_g=live.calib["dense"] / 1e9, tiles=engine.TILES, mode=live.mode,
                                      sparse=live.sparse is not None,
                                      bench_ms=request.app["bench_ms"])))
    loop = asyncio.get_running_loop()
    async for msg in ws:
        if msg.type == WSMsgType.BINARY:
            session.offer(msg.data)
        elif msg.type == WSMsgType.TEXT:
            try:
                cmd = json.loads(msg.data)
            except ValueError:
                continue
            if cmd.get("type") == "tau":
                tau = live.set_tau(float(cmd.get("value", 2)))
                await ws.send_str(json.dumps(dict(type="tau", tau=tau)))
            elif cmd.get("type") == "mode":
                session.latest = None
                mode = await loop.run_in_executor(session.gpu, live.set_mode, cmd.get("value", "fast"))
                await ws.send_str(json.dumps(dict(type="mode", mode=mode)))
            elif cmd.get("type") == "reset":
                session.latest = None
                await loop.run_in_executor(session.gpu, live.reset)
                await ws.send_str(json.dumps(dict(type="reset")))
    return ws


def public_host(host):
    """Resolve a hostname and refuse loopback, private and link-local targets."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            return False
    return True


async def proxy(request):
    """Relay a direct video URL from the same origin, so the page can read its pixels (range requests pass through)."""
    url = request.query.get("url", "")
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise web.HTTPBadRequest(text="Expected an http(s) video URL")
    if not await asyncio.get_running_loop().run_in_executor(None, public_host, parts.hostname):
        raise web.HTTPBadRequest(text="Host not allowed")
    headers = {"User-Agent": "deltasr-live-demo"}
    if "Range" in request.headers:
        headers["Range"] = request.headers["Range"]
    client = request.app["client"]
    try:
        upstream = await client.get(url, headers=headers, allow_redirects=True)
    except Exception as exc:
        raise web.HTTPBadGateway(text=f"Fetch failed: {exc}")
    async with upstream:
        if upstream.status >= 400:
            raise web.HTTPBadGateway(text=f"Upstream returned {upstream.status}")
        response = web.StreamResponse(status=upstream.status)
        for key in ("Content-Type", "Content-Length", "Content-Range", "Accept-Ranges", "Last-Modified", "ETag"):
            if key in upstream.headers:
                response.headers[key] = upstream.headers[key]
        await response.prepare(request)
        try:
            async for chunk in upstream.content.iter_chunked(1 << 16):
                await response.write(chunk)
        except (ConnectionError, asyncio.CancelledError):
            pass
        return response


async def index(request):
    return web.FileResponse(HERE / "static/index.html", headers={"Cache-Control": "no-store"})


@web.middleware
async def no_cache(request, handler):
    response = await handler(request)
    if request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


async def on_startup(app):
    app["session"] = Session(app["live"], app["prep"], app["quality"])
    app["client"] = ClientSession(timeout=ClientTimeout(total=None, sock_connect=15, sock_read=60))


async def on_cleanup(app):
    await app["client"].close()


def warm_up(live, frames=8):
    """Compile and time a few steps of each mode on synthetic moving content; leave the fast mode selected."""
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (engine.H + 16, engine.W + 16, 3), dtype=np.uint8)
    result = {}
    for mode in ("exact", "fast", "sparse"):   # sparse last: its buffers are built after the others ran
        if mode == "sparse" and live.build_sparse() is None:
            continue
        live.set_mode(mode)
        times = []
        for i in range(frames):
            _, _, stats = live.step(base[i:i + engine.H, i:i + engine.W])
            times.append(stats["ms"])
        result[mode] = float(np.median(times[3:]))
    live.reset()
    return result


def main():
    parser = argparse.ArgumentParser(description="DeltaSR live demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"))
    parser.add_argument("--tau", type=float, default=2.0, help="initial alertness (1-8)")
    parser.add_argument("--quality", type=int, default=88, help="JPEG quality of the 720p output")
    parser.add_argument("--no-compile", action="store_true", help="skip torch.compile of the neuron ops")
    parser.add_argument("--gpu-flow", action="store_true", help="keep optical flow on the GPU (no Core ML CPU stage)")
    parser.add_argument("--checkpoint", help="DeltaSR checkpoint (default: release/deltasr-130k.pt)")
    args = parser.parse_args()

    print("Loading DeltaSR ...", flush=True)
    live = engine.Live(device=args.device, checkpoint=args.checkpoint, tau=args.tau,
                       compile_ops=False if args.no_compile else None)
    print(f"Warming up on {live.device} ...", flush=True)
    bench_ms = warm_up(live)
    for mode, ms in bench_ms.items():
        print(f"  {mode:5s} step: {ms:.0f} ms ({1000 / ms:.1f} fps) on {live.device}", flush=True)

    app = web.Application(middlewares=[no_cache], client_max_size=8 * 1024 * 1024)
    app["live"], app["quality"], app["bench_ms"] = live, args.quality, bench_ms
    app["prep"] = None
    if not args.gpu_flow:
        if live.sparse is not None:
            # Flow in a child process: in-process CPU work slows the GPU dispatch thread (see README).
            from prep_proc import PrepProcess
            prep = PrepProcess(live.spy)
            note = "optical flow on the CPU (Core ML, child process); block motion on the GPU"
        else:
            prep = engine.Prep(live.spy)
            note = "optical flow + block motion on the CPU (Core ML)"
        if prep.available:
            app["prep"] = prep
            print(f"  {note}, one frame ahead of the GPU", flush=True)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/proxy", proxy)
    app.router.add_static("/static/", HERE / "static")
    host = "localhost" if args.host in ("127.0.0.1", "::1", "localhost") else args.host
    print(f"\n  DeltaSR live:  http://{host}:{args.port}\n", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
