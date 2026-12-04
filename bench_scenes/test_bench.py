"""Tiny CPU regression tests, including native-cadence decode and exact v4 parity."""
import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from lv.flow import SpyNet, flow_half, flow_warp
from lv.gate import run_clip_gated, run_clip_spiking
from lv.metrics_data import psnr_frames, ssim_frames
from lv.model import LiveVSR4

from .baselines import Bicubic, MobileRRN, check_causal, count_clip, load, stream, synthetic_codec
from .compressed import decode, encode, freeze_compressed
from .manifest import compressed_scene, downsample, frame_hash, prepare_video, read_manifest, resize_weights, sha256
from .plot import frontier, interval, read_results
from .run import codec_frames, measure, v4_smoke_codec
from .score import ClipScore, paper_summary, psnr
from .v4 import V4, Setting, check_forced, codec_flow, count_v4


class BenchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(59)

    def test_freeze_and_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "synthetic.mkv"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error",
                            "-f", "lavfi", "-i", "testsrc2=size=36x28:rate=7",
                            "-frames:v", "6", "-c:v", "ffv1", str(path)], check=True)
            target = root / "calls" / "synthetic"
            target.parent.mkdir()
            spec = dict(url="local synthetic", licence="test", id="synthetic", cluster="synthetic")
            row = prepare_video(path, target, spec, frames=5, width=32, height=24)
            self.assertEqual(row["crop"], [2, 2, 32, 24])
            self.assertEqual(row["pts"], [0, 143, 286, 429, 571])
            self.assertEqual(row["source_sha256"], sha256(path))
            self.assertNotEqual(row["decoded_sha256"], row["hr_sha256"])
            (target.parent / "manifest.json").write_text(json.dumps(dict(type="calls", clips=[row])))
            read_manifest(root, "calls", verify=True)
            lr, gt = (np.load(target / f"{pair}.npy") for pair in ("lr", "hr"))
            output = measure(Bicubic(), lr, gt, SimpleNamespace(device="cpu", repeats=5), root / "motion.npz")
            self.assertEqual(len(output["quality_by_frame"]), 5)
            self.assertGreater(output["resident_ms"]["worst"], 0)
            self.assertGreater(output["event_macs"], 0)
            self.assertEqual(output["dense_conv_macs"], 0)
            self.assertEqual(frame_hash(gt), row["hr_sha256"])
            lr[0, 0, 0, 0] ^= 1
            np.save(target / "lr.npy", lr)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                read_manifest(root, "calls", verify=True)

    def test_compressed_freeze(self):
        decoder = Path(os.getenv("BENCH_CODEC_DECODER", "assets/bench_scenes/codec/cda-decode"))
        if not decoder.is_file():
            self.skipTest("Build the benchmark decoder or set BENCH_CODEC_DECODER")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "calls" / "synthetic"
            target.mkdir(parents=True)
            rng = np.random.default_rng(9)
            pattern = rng.integers(0, 256, (40, 64, 3), dtype=np.uint8)
            lr = np.stack([np.roll(pattern, 3*i, axis=1) for i in range(32)])
            lr[:, 14:22, 20:30] = rng.integers(0, 256, (32, 8, 10, 3), dtype=np.uint8)
            hr = lr.repeat(4, axis=1).repeat(4, axis=2)
            np.save(target / "lr.npy", lr)
            np.save(target / "hr.npy", hr)
            row = dict(id="synthetic", cluster="synthetic", frames=len(lr), nominal_fps="7",
                       degradation="matlab-compatible-bicubic-x4-aa", lr_sha256=frame_hash(lr),
                       hr_sha256=frame_hash(hr))
            (target.parent / "manifest.json").write_text(json.dumps(dict(type="calls", clips=[row])))
            scene = "calls-crf23"
            freeze_compressed(root, "calls", 23, decoder)
            freeze_compressed(root, "calls", 23, decoder)
            frozen = read_manifest(root, scene, verify=True)
            clip = root / scene / "synthetic"
            out_row = frozen["clips"][0]
            self.assertEqual(out_row["clean_lr_sha256"], frame_hash(lr))
            self.assertEqual(out_row["hr_sha256"], frame_hash(hr))
            self.assertNotEqual(out_row["lr_sha256"], out_row["clean_lr_sha256"])
            decoded = np.load(clip / "lr.npy")
            decoded_valid = decode(decoder, clip / "input.mp4", lr.shape, validity=True)
            for values, key in zip(decoded_valid[:4], ("lr", "mv", "residual", "is_i"), strict=True):
                np.testing.assert_array_equal(values, np.load(clip / f"{key}.npy"))
            valid = decoded_valid[-1]
            self.assertFalse(valid[decoded_valid[3] == 1].any())
            self.assertTrue(valid[1].any())
            self.assertFalse(decoded_valid[1][valid == 0].any())
            self.assertFalse(decoded_valid[2][valid == 0].any())
            stock = subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", str(clip / "input.mp4"), "-vf",
                "scale=in_color_matrix=bt601:in_range=limited:out_range=full:flags=bilinear+accurate_rnd",
                "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
            ])
            np.testing.assert_allclose(decoded.astype(np.int16), np.frombuffer(stock, np.uint8).reshape(lr.shape),
                                       atol=4, rtol=0)  # swscale versions can round chroma differently.
            priors = codec_frames(clip)
            self.assertEqual([i for i, (is_i, _) in enumerate(priors) if is_i], [0, 30])
            self.assertTrue(priors[0][1].eq(0).all())
            self.assertTrue(priors[30][1].eq(0).all())
            self.assertTrue(priors[1][1][:2].ne(0).any())
            self.assertTrue(priors[1][1][2].gt(0).any())
            self.assertGreater(out_row["extraction"]["inter_macroblocks_by_frame"][1], 0)
            prefix = root / "prefix.mp4"
            encode(lr[:4], prefix, 23, 7)
            short = decode(decoder, prefix, lr[:4].shape)
            for values, key in zip(short[:4], ("lr", "mv", "residual", "is_i"), strict=True):
                np.testing.assert_array_equal(values, np.load(clip / f"{key}.npy")[:4])
            for model in ("bicubic", "egvsr"):
                path = root / "results" / scene / f"{model}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(dict(scene=scene, track="compressed", crf=23, precision="fp32",
                                                model=model, manifest_sha256="pair", clips=[dict(
                                                    clip="synthetic", cluster="synthetic",
                                                    hr_sha256=out_row["hr_sha256"], lr_sha256=out_row["lr_sha256"])])))
            self.assertEqual(set(read_results(root / "results")[scene]), {"bicubic", "egvsr"})
            with (clip / "mv.npy").open("ab") as handle:
                handle.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "codec artifact hash mismatch"):
                read_manifest(root, scene, verify=True)

    def test_paper_tracks(self):
        decoder = Path(os.getenv("BENCH_CODEC_DECODER", "assets/bench_scenes/codec/cda-decode"))
        if not decoder.is_file():
            self.skipTest("Build the benchmark decoder or set BENCH_CODEC_DECODER")
        rng = np.random.default_rng(72)
        pattern = rng.integers(0, 256, (40, 64, 3), dtype=np.uint8)
        lr = np.stack([np.roll(pattern, 2*i, axis=1) for i in range(28)])
        hr = lr.repeat(4, axis=1).repeat(4, axis=2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for scene, fps, keys in (("reds4", "24", [0, 25]), ("vid4", "10", [0])):
                source = root / scene / "synthetic"
                source.mkdir(parents=True)
                np.save(source / "hr.npy", hr)
                np.save(source / "lr.npy", lr)
                row = dict(id="synthetic", nominal_fps=fps, degradation="test",
                           lr_sha256=frame_hash(lr), hr_sha256=frame_hash(hr))
                (source.parent / "manifest.json").write_text(json.dumps(dict(type=scene, clips=[row])))
                freeze_compressed(root, scene, 23, decoder)
                name = compressed_scene(scene, 23)
                frozen = read_manifest(root, name, verify=True)["clips"][0]
                self.assertEqual(frozen["encoded_fps"], fps)
                argv = frozen["encoder_argv"]
                self.assertEqual(argv[argv.index("-pix_fmt") + 1], "yuv444p")
                if scene == "reds4":
                    self.assertEqual(argv[argv.index("-maxrate") + 1], "500k")
                    self.assertEqual(argv[argv.index("-bufsize") + 1], "1000k")
                else:
                    self.assertIn("encoder_prep_argv", frozen)
                clip = root / name / "synthetic"
                priors = codec_frames(clip)
                self.assertEqual([i for i, (is_i, _) in enumerate(priors) if is_i], keys)
                self.assertTrue(all(priors[i][1].eq(0).all() for i in keys))
                self.assertTrue(priors[1][1][:2].ne(0).any())
                self.assertTrue(priors[1][1][2].gt(0).any())
                with_validity = codec_frames(clip, flow_only=True, decoder=decoder)
                self.assertTrue(with_validity[1][2][1].any())

    def test_paper_scores(self):
        image = np.broadcast_to(np.arange(72, dtype=np.uint8)[None, :, None] + 50, (64, 72, 3)).copy()
        cda, comisr = ClipScore(paper="cda-vsr"), ClipScore(paper="comisr-vid4")
        for i in range(7):
            sr = image + (2 if 2 <= i < 5 else 30)
            sr[:12] += 80
            for scorer in (cda, comisr):
                scorer.add(sr, image)
        a, b = cda.result(), comisr.result()
        self.assertEqual(a["paper_quality"], dict(psnr=a["rgb_psnr"], ssim=a["rgb_ssim"]))
        self.assertEqual(a["y_psnr"], b["y_psnr"])
        self.assertEqual(a["y_ssim"], b["y_ssim"])
        self.assertAlmostEqual(b["paper_quality"]["psnr"], psnr(np.array([2 * 219 / 255])))
        self.assertAlmostEqual(b["paper_quality"]["rgb_psnr"], psnr(np.array([2])))
        self.assertGreater(b["paper_quality"]["ssim"], 0.99)
        self.assertEqual(paper_summary([b])["paper_quality"], b["paper_quality"])

    @torch.inference_mode()
    def test_released_streaming_baselines(self):
        root = Path(os.getenv("BENCH_BASELINES", "assets/bench_scenes/baselines"))
        lr = torch.rand(4, 3, 16, 24)
        exercised = 0
        for name in ("cda-vsr", "comisr", "egvsr"):
            if not (root / f"{name}.pth").is_file():
                continue
            model, _ = load(name, root, "cpu")
            codec = synthetic_codec(lr) if name == "cda-vsr" else None
            check_causal(model, lr, codec=codec)
            outputs = list(stream(model, lr, codec))
            self.assertTrue(all(output.shape == (1, 3, 64, 96) and output.isfinite().all() for output in outputs))
            ledger = count_clip(model, lr, codec)
            if codec is not None:
                self.assertEqual([step["frame_type"] for step in ledger], ["I", "P", "I", "P"])
                torch.testing.assert_close(outputs[2], next(stream(model, lr[2:], codec[2:])), atol=0, rtol=0)
                alternative = codec.copy()
                alternative[1] = (False, torch.zeros_like(codec[1][1]))
                self.assertGreater((outputs[1] - list(stream(model, lr, alternative))[1]).abs().max().item(), 0)
            if name == "egvsr":
                expected = model.net.infer_sequence(lr, "cpu")
                actual = (torch.cat(outputs).clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()
                np.testing.assert_array_equal(actual, expected)
            exercised += 1
        if not exercised:
            self.skipTest("Fetch the public checkpoints or set BENCH_BASELINES")

    def test_resizing(self):
        weights = resize_weights(8)
        constant = np.full((8, 8, 3), 115, np.uint8)
        np.testing.assert_array_equal(downsample(constant, weights, weights), np.full((2, 2, 3), 115))
        ramp = np.broadcast_to(np.arange(8, dtype=np.uint8)[None, :, None]*32, (8, 8, 3))
        np.testing.assert_array_equal(downsample(ramp, weights, weights)[0, :, 0], [44, 180])

    def test_metrics(self):
        rng = np.random.default_rng(59)
        a = rng.integers(0, 250, (3, 20, 32, 3), dtype=np.uint8)
        b = a.copy()
        b[1, :10] = a[0, :10]
        b[2, :10] = b[1, :10]
        score = ClipScore()
        for sr, gt in zip(a, b):
            score.add(sr, gt)
        x, y = (torch.from_numpy(arr).permute(0, 3, 1, 2).float()/255 for arr in (a, b))
        for key, metric, is_y in (("rgb_psnr", psnr_frames, False), ("y_psnr", psnr_frames, True),
                                  ("rgb_ssim", ssim_frames, False), ("y_ssim", ssim_frames, True)):
            np.testing.assert_allclose([r[key] for r in score.quality], metric(x, y, is_y), atol=2e-5)
        self.assertGreater(score.result()["static_coverage"], 0.5 - 1e-8)
        self.assertGreater(score.result()["static_flicker"], 0)

    @torch.no_grad()
    def test_v4_streaming_and_ledger(self):
        student = LiveVSR4(c_f=4, c_r=4, n_feat=1, n_rec=1, up=(4, 4), c_o=4, c_h=4).eval()
        student.set_quant(True)
        spy = SpyNet().eval()
        lr = torch.rand(4, 3, 16, 24)
        lr[1] = lr[0]
        flows = torch.cat((torch.zeros(1, 2, *lr.shape[-2:]),
                           *(flow_half(spy, lr[i:i+1], lr[i-1:i]) for i in range(1, len(lr)))))
        check_forced(student, spy, lr)
        for charge in (False, True):
            model = V4(student, spy, Setting("test", 1, reuse=True, sends=charge)).eval()
            check_causal(model, lr)
            actual = torch.cat(list(stream(model, lr))).clamp(0, 1)
            ref = (run_clip_spiking if charge else run_clip_gated)(student, lr, 1, dev="cpu", flows=flows)[0]
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)
            rows = count_v4(model, lr)
            self.assertEqual(rows[0]["flow_conv_macs"], 0)
            self.assertGreater(rows[1]["fixed_conv_macs"], 0)
            self.assertEqual(rows[1]["event_conv_macs"], rows[1]["fixed_conv_macs"])
            for row in rows:
                self.assertEqual(row["event_conv_macs"],
                                 row["fixed_conv_macs"] + sum(v["sends"] * v["fanout"] for v in row["student_layers"].values()))
                self.assertLessEqual(row["event_macs"], row["dense_macs"])

    @torch.no_grad()
    @torch.inference_mode()
    def test_v4_codec_translation_reset_and_disabled_parity(self):
        from .deployed import Deployed
        from scripts import bench_spk_packed as packed

        prev = torch.rand(1, 3, 16, 16)
        current = prev.roll((2, -3), dims=(-2, -1))
        mv = torch.empty(2, 16, 16, dtype=torch.int16)
        mv[0], mv[1] = 12, -8
        flow = codec_flow(mv[None])
        aligned = flow_warp(prev, flow)
        torch.testing.assert_close(aligned[:, :, 2:, :-3], current[:, :, 2:, :-3], atol=2e-6, rtol=0)

        frames = torch.cat((prev, current, prev, current))
        priors = [(True, mv), (False, mv), (True, mv), (False, mv)]
        student = LiveVSR4(c_f=8, n_feat=1, c_r=8, n_rec=1, up=(4, 4), c_o=4).eval()
        spy = SpyNet().eval()
        cfg = Setting("codec-test", reuse=True, sends=True, still_refresh=2)
        baseline = V4(student, spy, cfg)
        codec = V4(student, None, cfg, flow="codec")
        torch.testing.assert_close(torch.cat(list(stream(baseline, frames))),
                                   torch.cat(list(stream(baseline, frames, priors))), atol=0, rtol=0)
        baseline_ledger = count_v4(baseline, frames)
        self.assertEqual(baseline_ledger, count_v4(baseline, frames, priors))
        check_causal(codec, frames, codec=priors)
        check_forced(student, None, frames, v4_smoke_codec(codec, frames))
        outputs = list(stream(codec, frames, priors))
        torch.testing.assert_close(outputs[2], outputs[0], atol=0, rtol=0)
        ledger = count_v4(codec, frames, priors)
        self.assertEqual([r["reset"] for r in ledger], [True, False, True, False])
        self.assertEqual([r["flow_conv_macs"] for r in ledger], [0] * 4)
        for i in (0, 2):
            self.assertEqual(ledger[i]["event_macs"], ledger[i]["dense_macs"])
        self.assertGreater(baseline_ledger[1]["flow_conv_macs"], 0)
        self.assertEqual(baseline_ledger[1]["student_conv_macs"], ledger[1]["student_conv_macs"])

        bench = Deployed(student, None, 1, "cpu", cfg, flow="codec")
        bench.prepare(frames[:2])
        with packed.buffered(student, bench.layout, impl="op", count=True):
            try:
                bench.runner = packed.BufRunner(student, 1, bench.layout, bench.total)
                for i, output in enumerate(stream(bench, frames, priors)):
                    torch.testing.assert_close(output, outputs[i], atol=0, rtol=0)
                    for key in ("reset", "codec_i_reset", "flow_conv_macs", "dense_macs", "event_macs"):
                        self.assertEqual(bench.counts(i)[key], ledger[i][key], key)
            finally:
                packed.CX.on = False
                packed.CX.states_in = packed.CX.states_out = packed.CX.mask = None

    def test_v4_codec_adapters_and_mixed_i_frames(self):
        from .deployed import Deployed
        from scripts import bench_spk_packed as packed

        kwargs = dict(c_f=8, n_feat=1, c_r=8, n_rec=1, up=(4, 4), c_o=4)
        parent = LiveVSR4(**kwargs).eval()
        student = LiveVSR4(**kwargs, codec_adapter=True).eval()
        missing, unexpected = student.load_state_dict(parent.state_dict(), strict=False)
        self.assertEqual(set(missing), {"codec_align.weight", "codec_rec.weight"})
        self.assertFalse(unexpected)
        frames = torch.rand(2, 5, 3, 12, 16)
        flows = torch.rand(2, 5, 2, 12, 16)
        codec = torch.rand(2, 5, 3, 12, 16)
        codec[:, :, 2] = 0
        codec[0, 2:, :2] = 0
        codec[0, 2, 2] = 1
        with torch.no_grad():
            torch.testing.assert_close(parent(frames, flows=flows)[0], student(frames, flows=flows)[0],
                                       atol=0, rtol=0)
            torch.testing.assert_close(parent(frames[1:], flows=flows[1:])[0],
                                       student(frames[1:], flows=flows[1:], codec=codec[1:])[0], atol=0, rtol=0)
            student.codec_rec.weight.fill_(0.03)
            student.codec_align.weight.fill_(0.01)
            result = student(frames, flows=flows, codec=codec)[0]
            fresh = student(frames[:1, 2:], flows=flows[:1, 2:], codec=codec[:1, 2:])[0]
            torch.testing.assert_close(result[:1, 2:], fresh, atol=2e-6, rtol=0)

        cfg = Setting("adapter-test", reuse=True, sends=True)
        x = frames[0]
        mv = torch.zeros(2, 12, 16, dtype=torch.int16)
        maps = torch.ones_like(mv, dtype=torch.uint8)
        priors = [(t in (0, 2), mv, maps) for t in range(len(x))]
        model = V4(student, None, cfg, flow="codec")
        base = count_v4(V4(parent, None, cfg, flow="codec"), x, priors)
        counts = count_v4(model, x, priors)
        for i, (old, new) in enumerate(zip(base, counts, strict=True)):
            width = student.codec_rec.out_channels
            if i not in (0, 2):
                width += student.codec_align.out_channels
            self.assertEqual(new["adapter_conv_macs"], 3 * width * 12 * 16)
            self.assertEqual(new["fixed_conv_macs"] - old["fixed_conv_macs"], new["adapter_conv_macs"])
        bench = Deployed(student, None, 1, "cpu", cfg, flow="codec")
        bench.prepare(x[:2])
        expected = list(stream(model, x, priors))
        with packed.buffered(student, bench.layout, impl="op", count=True):
            try:
                bench.runner = packed.BufRunner(student, 1, bench.layout, bench.total)
                for i, output in enumerate(stream(bench, x, priors)):
                    torch.testing.assert_close(output, expected[i], atol=0, rtol=0)
                    self.assertEqual(bench.counts(i)["adapter_conv_macs"], counts[i]["adapter_conv_macs"])
                    self.assertEqual(bench.counts(i)["event_macs"], counts[i]["event_macs"])
            finally:
                packed.CX.on = False
                packed.CX.states_in = packed.CX.states_out = packed.CX.mask = None

    @torch.inference_mode()
    def test_v4_warm_codec_i_frames(self):
        from lv.motion import block_motion
        from scripts import bench_spk_packed as packed
        from .deployed import Deployed

        student = LiveVSR4(c_f=8, n_feat=1, c_r=8, n_rec=1, up=(4, 4), c_o=4, codec_adapter=True).eval()
        student.codec_align.weight.fill_(0.01)
        student.codec_rec.weight.fill_(0.03)
        first = torch.rand(3, 12, 16) * 0.2
        second = first + 0.5
        frames = torch.stack([first, first, first, second, second, first, first])
        i_frames = (0, 2, 3, 5)
        zero = torch.zeros(2, 12, 16, dtype=torch.int16)
        maps = torch.ones_like(zero, dtype=torch.uint8)
        priors = [(t in i_frames, zero, maps) for t in range(len(frames))]
        dirty = [(is_i, mv + 8 if is_i else mv, maps) for is_i, mv, maps in priors]
        cfg = Setting("warm-test", reuse=True, sends=True)
        default = V4(student, None, cfg, flow="codec")
        cold = V4(student, None, cfg, flow="codec", codec_i="cold")
        cold_frames = torch.cat(list(stream(default, frames, priors)))
        torch.testing.assert_close(cold_frames, torch.cat(list(stream(cold, frames, priors))), atol=0, rtol=0)
        self.assertEqual(count_v4(default, frames, priors), count_v4(cold, frames, priors))
        for i in i_frames:
            torch.testing.assert_close(cold_frames[i:i+1], next(stream(cold, frames[i:], priors[i:])), atol=0, rtol=0)

        for interval, resets in ((0, [0]), (4, [0, 5])):
            options = dict(flow="codec", codec_i="warm", codec_i_cold_every=interval)
            model = V4(student, None, cfg, **options)
            adapter_inputs = []
            hook = student.codec_rec.register_forward_pre_hook(lambda _, args: adapter_inputs.append(args[0]))
            try:
                expected = list(stream(model, frames, priors))
            finally:
                hook.remove()
            for t in i_frames:
                self.assertTrue((adapter_inputs[t][:, 2] == 1).all())
                torch.testing.assert_close(adapter_inputs[t][0, 0], maps[0] / 255, atol=0, rtol=0)
            torch.testing.assert_close(torch.cat(expected), torch.cat(list(stream(model, frames, dirty))), atol=0, rtol=0)
            torch.testing.assert_close(expected[2], cold_frames[0:1].clamp(0, 1), atol=0, rtol=0)
            model.reset_codec_history = True
            self.assertFalse(torch.equal(expected[3], list(stream(model, frames, priors))[3]))
            model.reset_codec_history = False
            check_causal(model, frames, codec=priors)
            rows = count_v4(model, frames, priors)
            self.assertEqual([t for t, row in enumerate(rows) if row["codec_i"]], list(i_frames))
            self.assertEqual([t for t, row in enumerate(rows) if row["codec_i_reset"]], resets)
            self.assertEqual([t for t, row in enumerate(rows) if row["reset"]], resets)
            self.assertLess(rows[2]["event_macs"], rows[3]["event_macs"])
            self.assertLess(rows[2]["event_macs"], rows[2]["dense_macs"])
            self.assertGreater(rows[2]["adapter_conv_macs"], rows[0]["adapter_conv_macs"])
            self.assertGreater(rows[2]["block_match_absdiffs"], 0)
            self.assertNotIn("cold_dense_overhead_macs", rows[2])
            for t in resets:
                self.assertEqual(rows[t]["event_macs"], rows[t]["dense_macs"])

            bench = Deployed(student, None, 1, "cpu", cfg, **options)
            bench.prepare(frames[:2])
            bench.motion = block_motion
            with packed.buffered(student, bench.layout, impl="op", count=True):
                try:
                    bench.runner = packed.BufRunner(student, 1, bench.layout, bench.total,
                                                    reset_codec_history=bench.reset_codec_history)
                    for t, output in enumerate(stream(bench, frames, dirty)):
                        torch.testing.assert_close(output, expected[t], atol=0, rtol=0)
                        observed = bench.counts(t)
                        for key in ("reset", "codec_i", "codec_i_reset", "event_macs", "adapter_conv_macs",
                                    "student_layers", "interpolation_macs"):
                            self.assertEqual(observed[key], rows[t][key], key)
                finally:
                    packed.CX.on = False
                    packed.CX.states_in = packed.CX.states_out = packed.CX.mask = None

    def test_codec_staging_and_augmentations(self):
        from fractions import Fraction
        from lv.data import MixedWindows
        from scripts.prep_still import prep_codec

        decoder = Path(os.getenv("BENCH_CODEC_DECODER", "assets/bench_scenes/codec/cda-decode"))
        if not decoder.is_file():
            self.skipTest("Build the benchmark decoder or set BENCH_CODEC_DECODER")
        with tempfile.TemporaryDirectory() as temp:
            reds, vcd, out = (Path(temp) / name for name in ("reds", "vcd", "codec"))
            rng = np.random.default_rng(71)
            lr = rng.integers(0, 256, (32, 24, 32, 3), dtype=np.uint8)
            targets = [(reds, "001"), (vcd, "021")]
            for root, cid in targets:
                clip = root / cid
                clip.mkdir(parents=True)
                np.save(clip / "lr.npy", lr)
                np.save(clip / "hr.npy", lr.repeat(4, axis=1).repeat(4, axis=2))
                np.save(clip / "mv.npy", np.zeros((32, 2, 3, 4), dtype=np.int8))
                np.save(clip / "flow.npy", np.zeros((32, 2, 24, 32), dtype=np.float16))
            (vcd / "manifest.json").write_text(json.dumps(dict(type="vcd-train", holdouts=["held"],
                review_sha256="review", audit_sha256="audit", clips=[dict(id="021", recipe=dict(vcd_id="reviewed"))])))
            args = SimpleNamespace(reds=reds, vcd=vcd, out=out, decoder=decoder, fps=Fraction(24))
            prep_codec(args)
            prep_codec(args)
            opts = dict(mix="reds:0.5,vcd:0.5", vcd=vcd, T=32, crop=16, p_rep=0, seed=71, flow="lr")
            ds = MixedWindows(reds, **opts, h264_frac=0.5, codec_root=out)
            clean = MixedWindows(reds, **opts, h264_frac=0)
            for index in range(14):
                sample = ds[index]
                torch.testing.assert_close(sample[1], clean[index][1], atol=0, rtol=0)
                if not sample[-1].any():
                    for a, b in zip(sample[:-1], clean[index], strict=True):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)

            class FixedCrop:
                positions = iter([0, 1, 2])
                choices = iter([1.0, 0.0, 0.0, 0.0])

                def randint(self, *_):
                    return next(self.positions)

                def random(self):
                    return next(self.choices)

            from lv.data import Clip
            clip = Clip(reds, 1, out / "reds/001", reds / "001/hr.npy", codec=True)
            _, _, _, _, flow, priors = ds.windows["reds"].window(FixedCrop(), clip)
            mv, residual, valid, is_i = clip.codec
            raw = torch.tensor(np.array(mv[:, 8:24, 16:32])).permute(0, 3, 1, 2).float() / 4
            expected = -raw.flip((-2, -1)).transpose(-1, -2).flip(1)
            torch.testing.assert_close(flow, expected, atol=0, rtol=0)
            for i, array in enumerate((residual, valid)):
                expected = torch.tensor(np.array(array[:, 8:24, 16:32])).float() / (255 if i == 0 else 1)
                torch.testing.assert_close(priors[:, i], expected.flip((-2, -1)).transpose(-1, -2), atol=0, rtol=0)
            self.assertEqual(np.flatnonzero(is_i).tolist(), [0, 30])
            self.assertEqual(priors[:, 2, 0, 0].nonzero().flatten().tolist(), [0, 30])
            with (out / "reds/001/input.mp4").open("ab") as handle:
                handle.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "staged codec artifacts changed"):
                prep_codec(args)

    def test_v4_still_refresh(self):
        student = LiveVSR4(c_f=4, c_r=4, n_feat=1, n_rec=1, up=(4, 4), c_o=4, c_h=4).eval()
        model = V4(student, SpyNet().eval(), Setting("refresh", reuse=True, sends=True, still_refresh=2))
        base = torch.full((3, 16, 20), 0.25)
        almost_still = base.clone()
        almost_still[:, :4, :4] = 0.75
        moving = 1 - base
        frames = torch.stack([base, almost_still, moving, moving, moving, base, base, base])
        ledger = count_v4(model, frames)
        self.assertEqual(ledger[1]["quiet_tiles"], [19, 20])
        self.assertTrue(count_v4(model, frames[[0, 1, 1]])[-1]["refresh"])
        self.assertEqual([i for i, row in enumerate(ledger) if row["refresh"]], [4, 7])
        self.assertEqual([i for i, row in enumerate(ledger) if row["motion_resumed"]], [5])
        self.assertEqual(ledger[4]["flow_conv_macs"], 0)
        self.assertEqual(ledger[7]["refresh_event_macs"], ledger[0]["event_macs"])
        check_causal(model, frames, prefix=5)
        stream_output = list(stream(model, frames))
        fresh = list(stream(model, frames[4:6]))
        for continued, cold in zip(stream_output[4:6], fresh, strict=True):
            torch.testing.assert_close(continued, cold, atol=0, rtol=0)
        lr = (frames * 255).round().byte().permute(0, 2, 3, 1).numpy()
        hr = np.repeat(np.repeat(lr, 4, axis=1), 4, axis=2)
        result = measure(model, lr, hr, SimpleNamespace(device="cpu", repeats=0), None)
        self.assertEqual([row["frame"] for row in result["refresh_frames"]], [4, 7])
        self.assertEqual(result["motion_resumed_frames"][0]["frame"], 5)
        self.assertIsNotNone(result["refresh_frames"][0]["static_flicker"])
        self.assertIsNotNone(result["motion_resumed_frames"][0]["moving_temporal_mae"])

    @torch.inference_mode()
    def test_v4_period_and_fraction(self):
        student = LiveVSR4(c_f=4, c_r=4, n_feat=1, n_rec=1, up=(4, 4), c_o=4, c_h=4).eval()
        cfg = Setting("test", reuse=True, sends=True, refresh_period=2)
        model = V4(student, SpyNet().eval(), cfg)
        start = torch.full((3, 16, 20), 0.25)
        next_frame = start.clone()
        next_frame[:, :8, :12] = 0.75  # six of twenty tiles change
        last = next_frame.clone()
        last[:, 8:] = 0.75  # ten of twenty tiles change
        frames = torch.stack([start, next_frame, last, last, next_frame])
        ledger = count_v4(model, frames)
        self.assertEqual([i for i, row in enumerate(ledger) if row["reset"]], [0, 2, 4])
        outputs = list(stream(model, frames))
        for t in (2, 4):
            torch.testing.assert_close(outputs[t], next(stream(model, frames[t:])), atol=0, rtol=0)
            self.assertEqual(ledger[t]["event_macs"], ledger[t]["dense_macs"])
            self.assertEqual(ledger[t]["flow_conv_macs"], 0)
            self.assertGreater(ledger[t]["refresh_dense_overhead_macs"], 0)
        lr = frames.mul(255).round().byte().permute(0, 2, 3, 1).numpy()
        hr = lr.repeat(4, axis=1).repeat(4, axis=2)
        result = measure(model, lr, hr, SimpleNamespace(device="cpu", repeats=0), None)
        self.assertEqual([row["frame"] for row in result["refresh_frames"]], [2, 4])
        self.assertIsNotNone(result["refresh_frames"][0]["static_flicker"])
        for frac, expected in [(0.95, []), (0.7, [1]), (0.5, [1, 2])]:
            still = V4(student, model.spy, replace(cfg, refresh_period=0, still_refresh=1, refresh_frac=frac))
            self.assertEqual([i for i, row in enumerate(count_v4(still, frames[:3])) if row["refresh"]], expected)

    @torch.inference_mode()
    def test_v4_tile_refresh_and_deployed_replay(self):
        from lv.motion import block_motion
        from scripts import bench_spk_packed as packed
        from .deployed import Deployed

        student = LiveVSR4(c_f=4, c_r=4, n_feat=1, n_rec=1, up=(4, 4), c_o=4, c_h=4).eval()
        student.set_quant(True)
        spy = SpyNet().eval()
        first = torch.rand(3, 16, 24) * 0.2 + 0.15
        second = first + 0.5
        second[:, :4, :4] = first[:, :4, :4]
        frames = torch.stack([first, second, second])
        cfg = Setting("tile", reuse=True, sends=True, still_refresh=2, refresh_mode="tile")
        model = V4(student, spy, cfg)
        baseline = V4(student, spy, replace(cfg, still_refresh=0))
        before = list(stream(baseline, frames))[-1]
        output = list(stream(model, frames))[-1]
        torch.testing.assert_close(output[..., 32:, :], before[..., 32:, :], atol=0, rtol=0)
        torch.testing.assert_close(output[..., :, 32:], before[..., :, 32:], atol=0, rtol=0)
        self.assertFalse(torch.equal(output[..., :32, :32], before[..., :32, :32]))
        row = count_v4(model, frames)[-1]
        self.assertEqual(row["refresh_tiles"], [1, 4])
        self.assertFalse(row["reset"])
        self.assertGreater(row["event_conv_macs"], count_v4(baseline, frames)[-1]["event_conv_macs"])
        self.assertLess(row["event_conv_macs"], row["dense_conv_macs"])

        for setting in (cfg, replace(cfg, still_refresh=0, refresh_mode="frame", refresh_period=2)):
            bench = Deployed(student, spy, 1, "cpu", setting)
            bench.prepare(frames)
            bench.flow, bench.motion = flow_half, block_motion
            expected = count_v4(V4(student, spy, setting), frames)[-1]
            replays = []
            for count in (False, True):
                with packed.buffered(student, bench.layout, impl="op", count=count):
                    try:
                        bench.runner = packed.BufRunner(student, 1, bench.layout, bench.total,
                                                        compile_=count, backend="eager")
                        replays.append(torch.cat(list(stream(bench, frames))))
                        if count:
                            row = bench.counts(2)
                            self.assertTrue(row["refresh"])
                            self.assertEqual(row["reset"], bool(setting.refresh_period))
                            self.assertEqual(row["student_layers"], expected["student_layers"])
                            self.assertEqual(row["event_macs"], expected["event_macs"])
                    finally:
                        packed.CX.on = False
                        packed.CX.states_in = packed.CX.states_out = packed.CX.mask = None
            torch.testing.assert_close(*replays, atol=0, rtol=0)

    def test_baseline_and_aggregation(self):
        lr = torch.rand(4, 3, 12, 16)
        model = MobileRRN().eval()
        check_causal(model, lr)
        self.assertEqual(count_clip(model, lr[:1])[0]["dense_conv_macs"], 473_472 * 12 * 16)
        p = interval([[("a", 1), ("a", 3), ("b", 2)], [("c", 10), ("d", 10)]])
        self.assertEqual(p, {"mean": 6, "ci95": [6, 6]})
        self.assertEqual(frontier([(1, 5), (2, 4), (3, 6)]), [(1, 5), (3, 6)])


if __name__ == "__main__":
    unittest.main()
