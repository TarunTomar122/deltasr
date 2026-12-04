"""Causal 4x4 LR tile cache for crop-local x4 baselines."""
from dataclasses import dataclass
from itertools import groupby

import numpy as np
import torch
from torch import nn

from lv.gate import tile_mask
from .baselines import MobileRRN


TILE = 4
# The last two EDSR stages run at 2x and 4x. Their combined dependency adds
# one LR pixel to the radius after the first upsampling convolution.
HALOS = {"mobile-rrn": 12, "edsr": 36, "bicubic": 2}


@dataclass
class Cache:
    reference: torch.Tensor
    output: torch.Tensor
    state: object
    next_refresh: int
    frame: int


def rectangles(mask):
    """Merge equal horizontal runs across successive rows."""
    open_runs = {}
    for y, row in enumerate(mask):
        spans = {}
        for active, indices in groupby(range(len(row)), key=row.__getitem__):
            if active:
                run = list(indices)
                span = (run[0], run[-1] + 1)
                spans[span] = open_runs.get(span, y)
        for (x0, x1), y0 in open_runs.items():
            if (x0, x1) not in spans:
                yield y0, y, x0, x1
        open_runs = spans
    for (x0, x1), y0 in open_runs.items():
        yield y0, len(mask), x0, x1


def crop(box, scale=1):
    y0, y1, x0, x1 = box
    return np.s_[..., y0*scale:y1*scale, x0*scale:x1*scale]


def plan(mask, h, w, halo):
    cores = [(TILE*y0, min(TILE*y1, h), TILE*x0, min(TILE*x1, w))
             for y0, y1, x0, x1 in rectangles(mask)]

    def group(boxes):
        a = min(box[0] for box in boxes)
        b = max(box[1] for box in boxes)
        c = min(box[2] for box in boxes)
        d = max(box[3] for box in boxes)
        outer = (max(0, a-halo), min(h, b+halo), max(0, c-halo), min(w, d+halo))
        if len(boxes) == 1:
            return area(outer), [(boxes, outer)]

        # Schedule nearby cores together if that is cheaper than repeating their halos.
        axis = 0 if b-a >= d-c else 2
        ordered = sorted(boxes, key=lambda box: box[axis] + box[axis+1])
        middle = len(ordered)//2
        left_cost, left = group(ordered[:middle])
        right_cost, right = group(ordered[middle:])
        if area(outer) <= left_cost + right_cost:
            return area(outer), [(boxes, outer)]
        return left_cost + right_cost, left + right

    return group(cores)[1] if cores else []


def area(box):
    y0, y1, x0, x1 = box
    return (y1-y0) * (x1-x0)


class Reuse(nn.Module):
    """Use a known LR halo and spatial state contract for the wrapped baseline.

    Mobile RRN advances previous LR every frame and freezes hidden values at
    inactive sites. EDSR and other stateless crop-local models have no state.
    """
    def __init__(self, model, threshold, refresh, halo):
        super().__init__()
        if not np.isfinite(threshold) or threshold < 0 or refresh < 1 or halo < 0:
            raise ValueError("Need a finite nonnegative threshold and halo, and a positive refresh period")
        if getattr(model, "requires_codec", False):
            raise TypeError("Reuse requires a crop-local baseline without codec inputs")
        self.model = model
        self.threshold = threshold
        self.refresh = refresh
        self.halo = halo
        self.recurrent = isinstance(model, MobileRRN)
        self.work = {}

    def step(self, x, state=None):
        if x.ndim != 4 or x.shape[:2] != (1, 3):
            raise ValueError("Reuse needs one NCHW RGB frame")
        h, w = x.shape[-2:]
        pixels = h*w
        tiles = ((h+TILE-1)//TILE) * ((w+TILE-1)//TILE)
        frame = 0 if state is None else state.frame + 1
        refresh = state is None or frame == state.next_refresh
        mask = None if refresh else tile_mask(
            x, state.reference, self.threshold, tile=TILE, border=0)[0, 0].cpu().numpy()
        full_update = refresh or bool(mask.all())
        if full_update:
            output, inner = self.model.step(x, None if state is None else state.state)
            self.check_contract(output, inner, h, w)
            next_refresh = frame + self.refresh if refresh else state.next_refresh
            state = Cache(x.clone(), output, inner, next_refresh, frame)
            active_tiles, active_pixels, processed_pixels = tiles, pixels, pixels
            crops = 1
        else:
            regions = plan(mask, h, w, self.halo)
            output = state.output
            hidden = state.state[1] if self.recurrent else None
            reference = state.reference
            if regions:
                # Preserve prior outputs and read all crops from the same previous hidden state.
                output = output.clone()
                reference = reference.clone()
                if self.recurrent:
                    hidden = hidden.clone()
            for cores, outer in regions:
                a, _, c, _ = outer
                prev = tuple(value[crop(outer)] for value in state.state) if self.recurrent else None
                sr, inner = self.model.step(x[crop(outer)], prev)
                for core in cores:
                    local = tuple(i - off for i, off in zip(core, (a, a, c, c)))
                    output[crop(core, 4)] = sr[crop(local, 4)]
                    reference[crop(core)] = x[crop(core)]
                    if self.recurrent:
                        hidden[crop(core)] = inner[1][crop(local)]
            state = Cache(reference, output, (x, hidden) if self.recurrent else None,
                          state.next_refresh, frame)
            active_tiles = int(mask.sum())
            active_pixels = sum(area(core) for cores, _ in regions for core in cores)
            processed_pixels = sum(area(outer) for _, outer in regions)
            crops = len(regions)

        # Use one scalar-op equivalent per subtract, abs, add/reduction, scale,
        # compare, or assignment. Report these separately from network MACs.
        channels = 3 * 16 + 3 + (64 if self.recurrent else 0)
        copied = (pixels * channels if not full_update and crops else 0)
        written = (pixels * 3 if full_update else active_pixels * channels)
        # Count values entering the recurrent crops from previous frame LR and hidden state.
        routed = 67 * processed_pixels if self.recurrent and frame else 0
        self.work = dict(
            refresh=refresh, active_tiles=active_tiles, total_tiles=tiles,
            active_lr_pixels=active_pixels, processed_lr_pixels=processed_pixels, crops=crops,
            detection_ops=0 if refresh else 11*pixels + tiles,
            refresh_ops=2*int(frame > 0), state_ops=copied + written + routed,
            routing_values=copied + written + routed,
        )
        return state.output, state

    def check_contract(self, sr, inner, h, w):
        if sr.shape != (1, 3, 4*h, 4*w):
            raise ValueError("Reuse needs an aligned, crop-local x4 baseline")
        if inner is not None and not self.recurrent:
            raise TypeError("A recurrent baseline needs a spatial state adapter")
