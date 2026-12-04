"""Work counter: multiply-adds (one MAC = one multiply-accumulate) of every Conv2d / Linear call, via forward hooks.
Deformable convolutions are counted as the equivalent dense conv (their sampling arithmetic is reported separately by
callers). All work ratios in this repo use this one counter."""
import torch
import torch.nn as nn


class MacCounter:
    def __init__(self, model):
        self.total = 0
        self.by_module = {}
        self.hooks = []
        for name, m in model.named_modules():
            w = getattr(m, 'weight', None)
            is_dcn = 'Deform' in type(m).__name__ and isinstance(w, torch.Tensor) and w.dim() == 4
            if isinstance(m, (nn.Conv2d, nn.Linear)) or is_dcn:
                self.hooks.append(m.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def f(m, inp, out):
            if isinstance(m, nn.Linear):
                n = out.numel() * m.in_features
            else:
                w = m.weight
                k = w.shape[1] * w.shape[2] * w.shape[3]
                n = out.numel() * k
            self.total += n
            self.by_module[name] = self.by_module.get(name, 0) + n
        return f

    def add(self, name, n):
        """Count work done outside Conv2d/Linear modules (e.g. functional convs)."""
        self.total += n
        self.by_module[name] = self.by_module.get(name, 0) + n

    def reset(self):
        self.total = 0
        self.by_module = {}

    def remove(self):
        for h in self.hooks:
            h.remove()
