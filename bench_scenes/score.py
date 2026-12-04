"""Independent frame scorer. All units are 8-bit code values or dB."""
from math import log10

import numpy as np
from scipy.ndimage import convolve1d, uniform_filter


Y601 = np.array([65.481, 128.553, 24.966]) / 255
WINDOW = np.exp(-(np.arange(11) - 5) ** 2 / (2 * 1.5**2))
WINDOW /= WINDOW.sum()


def luma(rgb):
    return 16 + np.einsum("...c,c->...", rgb, Y601)


def psnr(err):
    mse = np.square(err).mean()
    return float("inf") if mse == 0 else 10 * log10(255**2 / mse)


def ssim(a, b):
    def blur(x):
        return convolve1d(convolve1d(x, WINDOW, axis=0), WINDOW, axis=1)[5:-5, 5:-5]

    # Match the repo's valid 11x11 SSIM window, with zero pre-metric border shave.
    ma, mb = blur(a), blur(b)
    va, vb, ab = blur(a*a) - ma*ma, blur(b*b) - mb*mb, blur(a*b) - ma*mb
    c1, c2 = (0.01*255)**2, (0.03*255)**2
    return float(np.mean(((2*ma*mb + c1) * (2*ab + c2)) / ((ma*ma + mb*mb + c1) * (va + vb + c2))))


def comisr_ssim(sr, gt):
    # Match scikit-image's released seven-pixel uniform window and sample covariance.
    size = (7, 7, 1) if sr.ndim == 3 else 7

    def blur(x):
        return uniform_filter(x, size=size)[3:-3, 3:-3]

    ma, mb = blur(sr), blur(gt)
    va, vb = (blur(sr*sr) - ma*ma) * (49/48), (blur(gt*gt) - mb*mb) * (49/48)
    ab = (blur(sr*gt) - ma*mb) * (49/48)
    data_range = float(np.ptp(sr))
    c1, c2 = (0.01 * data_range)**2, (0.03 * data_range)**2
    with np.errstate(divide="ignore", invalid="ignore"):
        similarity = ((2*ma*mb + c1) * (2*ab + c2)) / ((ma*ma + mb*mb + c1) * (va + vb + c2))
    return float(np.mean(similarity))


def comisr_quality(a, b, y, gt):
    # Crop to multiples of 32 while shaving at least 8 pixels per edge.
    h, w = a.shape[:2]
    y_border = (h - (h - 16) // 32 * 32) // 2
    x_border = (w - (w - 16) // 32 * 32) // 2
    crop = np.s_[y_border:h-y_border, x_border:w-x_border]
    a, b, y, gt = (image[crop] for image in (a, b, y, gt))
    if min(y.shape) < 7:
        raise ValueError("COMISR crop needs at least a 7x7 SSIM window")
    return dict(psnr=psnr(y - gt), ssim=comisr_ssim(y, gt),
                rgb_psnr=psnr(a - b), rgb_ssim=comisr_ssim(a, b))


def paper_protocol(scene):
    return {"reds4": "cda-vsr", "vid4": "comisr-vid4"}.get(scene)


def paper_summary(clips):
    if clips and "paper_quality" in clips[0]:
        return {"paper_quality": {
            key: float(np.mean([clip["paper_quality"][key] for clip in clips])) for key in clips[0]["paper_quality"]
        }}
    return {}


class ClipScore:
    def __init__(self, diagnostics=False, transitions=False, *, paper=None):
        self.prev = None
        self.transitions = [] if transitions else None
        self.quality = []
        self.paper = paper
        self.paper_frames = []
        self.static_pixels = 0
        self.transition_pixels = 0
        self.static_error = 0.0
        self.moving_temporal = 0.0
        self.moving_spatial = 0.0
        self.diagnostics = diagnostics
        self.best_motion = 0
        self.example = None

    def add(self, sr, hr):
        if sr.dtype != np.uint8 or hr.dtype != np.uint8 or sr.shape != hr.shape or min(sr.shape[:2]) < 11:
            raise ValueError("Scorer needs same-shape HWC RGB uint8 images, at least 11x11")
        a, b = sr.astype(np.float64), hr.astype(np.float64)
        y, g = luma(a), luma(b)
        self.quality.append(dict(y_psnr=psnr(y - g), rgb_psnr=psnr(a - b), y_ssim=ssim(y, g), rgb_ssim=ssim(a, b)))
        if self.paper == "comisr-vid4":
            self.paper_frames.append(comisr_quality(a, b, y, g))
        if self.prev is not None:
            yp, gp = self.prev
            dg = g - gp
            dy = y - yp
            static = np.abs(dg) <= 1 + 1e-12
            error = np.abs(dy - dg)
            n_static = int(static.sum())
            static_error = error[static].sum()
            moving_temporal = error[~static].sum()
            self.static_pixels += n_static
            self.transition_pixels += static.size
            self.static_error += static_error
            self.moving_temporal += moving_temporal
            self.moving_spatial += np.abs(y - g)[~static].sum()
            if self.transitions is not None:
                self.transitions.append(dict(frame=len(self.quality)-1, static_flicker=ratio(static_error, n_static),
                                             moving_temporal_mae=ratio(moving_temporal, static.size - n_static),
                                             output_change=float(np.abs(dy).mean())))
            motion = float(np.abs(dg[~static]).sum())
            if self.diagnostics and motion > self.best_motion:
                self.best_motion = motion
                # Select a crop by ground-truth motion alone, identically across models.
                h, w = g.shape
                tile = min(8, h // 4, w // 4)
                grid = np.abs(dg[:h//tile*tile, :w//tile*tile]).reshape(h//tile, tile, w//tile, tile)
                iy, ix = np.unravel_index(grid.sum(axis=(1, 3)).argmax(), (h//tile, w//tile))
                top = int(np.clip(iy*tile - 64, 0, max(h - 128, 0)))
                left = int(np.clip(ix*tile - 64, 0, max(w - 128, 0)))
                crop = np.s_[top:top+128, left:left+128]
                self.example = dict(t=len(self.quality)-1, delta_y_sr=dy.astype(np.float32),
                                    delta_y_gt=dg.astype(np.float32), delta_y_error=(dy-dg).astype(np.float32),
                                    moving_mask=~static, crop_yx=[top, left], sr_crop=sr[crop], hr_crop=hr[crop])
        self.prev = y, g

    def result(self):
        quant = {k: float(np.mean([q[k] for q in self.quality])) for k in self.quality[0]}
        if self.paper == "cda-vsr":
            quant["paper_quality"] = dict(psnr=quant["rgb_psnr"], ssim=quant["rgb_ssim"])
        elif self.paper == "comisr-vid4":
            interior = self.paper_frames[2:-2]
            if not interior:
                raise ValueError("COMISR needs at least five frames to score the interior")
            quant["paper_quality"] = {key: float(np.mean([frame[key] for frame in interior]))
                                      for key in interior[0]}
        moving = self.transition_pixels - self.static_pixels
        return dict(quant, static_coverage=ratio(self.static_pixels, self.transition_pixels),
                    static_flicker=ratio(self.static_error, self.static_pixels),
                    moving_temporal_mae=ratio(self.moving_temporal, moving),
                    moving_luma_mae=ratio(self.moving_spatial, moving),
                    static_pixels=self.static_pixels, moving_pixels=moving)


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None
