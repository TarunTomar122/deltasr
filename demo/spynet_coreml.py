"""SPyNet (the frozen DeltaSR optical flow) as a fixed-size Core ML program, so it can run on the Neural Engine
beside the GPU. Same layers and weights as lv.flow.SpyNet; shapes are static for 320x180 input frames."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class StaticSpyNet(nn.Module):
    """lv.flow.flow_half for a fixed LR size, written with static shapes (traceable for Core ML)."""

    def __init__(self, spy, h=180, w=320):
        super().__init__()
        self.spy = spy
        self.h, self.w = h, w
        self.h2, self.w2 = h // 2, w // 2
        self.hf, self.wf = max(64, -(-self.h2 // 32) * 32), max(64, -(-self.w2 // 32) * 32)
        sizes = [(self.hf, self.wf)]
        for _ in range(5):
            sizes.insert(0, (sizes[0][0] // 2, sizes[0][1] // 2))
        self.sizes = sizes
        self.grids = nn.ParameterList()
        for hh, ww in sizes:
            gy, gx = torch.meshgrid(torch.arange(hh, dtype=torch.float32), torch.arange(ww, dtype=torch.float32), indexing="ij")
            self.grids.append(nn.Parameter(torch.stack([gx, gy])[None], requires_grad=False))

    def warp(self, x, flow, level):
        hh, ww = self.sizes[level]
        g = self.grids[level] + flow
        gx = g[:, 0] / max(ww - 1, 1) * 2 - 1
        gy = g[:, 1] / max(hh - 1, 1) * 2 - 1
        return F.grid_sample(x, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="border", align_corners=True)

    def forward(self, cur, prev):
        """cur, prev: [1, 3, h, w] in [0, 1]. Returns the current-to-previous flow [1, 2, h, w] in LR pixels."""
        c2 = F.interpolate(cur, size=(self.h2, self.w2), mode="bilinear", align_corners=False, antialias=True)
        p2 = F.interpolate(prev, size=(self.h2, self.w2), mode="bilinear", align_corners=False, antialias=True)
        r = F.interpolate(c2, size=(self.hf, self.wf), mode="bilinear", align_corners=False)
        s = F.interpolate(p2, size=(self.hf, self.wf), mode="bilinear", align_corners=False)
        ref = [(r - self.spy.mean) / self.spy.std]
        supp = [(s - self.spy.mean) / self.spy.std]
        for _ in range(5):
            ref.insert(0, F.avg_pool2d(ref[0], 2, 2, count_include_pad=False))
            supp.insert(0, F.avg_pool2d(supp[0], 2, 2, count_include_pad=False))
        h0, w0 = self.sizes[0]
        fh, fw = h0 // 2, w0 // 2
        flow = torch.zeros(1, 2, fh, fw, dtype=cur.dtype, device=cur.device)
        for lv in range(6):
            hh, ww = self.sizes[lv]
            up = F.interpolate(flow, size=(fh * 2, fw * 2), mode="bilinear", align_corners=True) * 2.0
            if fh * 2 != hh:
                up = F.pad(up, [0, 0, 0, 1], mode="replicate")
            if fw * 2 != ww:
                up = F.pad(up, [0, 1, 0, 0], mode="replicate")
            fh, fw = hh, ww
            flow = self.spy.basic_module[lv](torch.cat([ref[lv], self.warp(supp[lv], up, lv), up], 1)) + up
        flow = F.interpolate(flow, size=(self.h2, self.w2), mode="bilinear", align_corners=False)
        scale = torch.tensor([self.w2 / self.wf, self.h2 / self.hf], dtype=flow.dtype, device=flow.device).view(1, 2, 1, 1)
        flow = flow * scale
        return F.interpolate(flow, size=(self.h, self.w), mode="bilinear", align_corners=False) * 2.0


def convert(spy, path, compute_units="CPU_AND_NE", h=180, w=320):
    import coremltools as ct
    import copy
    net = StaticSpyNet(copy.deepcopy(spy).cpu().eval(), h, w).eval()
    a = torch.rand(1, 3, h, w)
    traced = torch.jit.trace(net, (a, a))
    ml = ct.convert(traced, inputs=[ct.TensorType(name="cur", shape=a.shape), ct.TensorType(name="prev", shape=a.shape)],
                    outputs=[ct.TensorType(name="flow")], compute_units=getattr(ct.ComputeUnit, compute_units),
                    compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS14,
                    convert_to="mlprogram")
    ml.save(str(path))
    return ml
