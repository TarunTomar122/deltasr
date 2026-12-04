"""Load raw, primary EMA, decision EMA ('ema2'), or the trainer's primary dev weights ('auto')."""
import importlib.util, os, sys
import torch
from .model import build as _build_base


def rw_module():
    """scripts/rw_model.py (routed width / H60 hybrid), imported once as the module 'rw_model'."""
    if 'rw_model' not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts', 'rw_model.py')
        spec = importlib.util.spec_from_file_location('rw_model', path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules['rw_model'] = mod
        spec.loader.exec_module(mod)
    return sys.modules['rw_model']


def build(args):
    """Build a model from the trainer or checkpoint arguments."""
    if args.get('arch') == 'v5':
        from .tiles import build_v5
        return build_v5(args)
    if args.get('arch') == 'v4rw':
        return rw_module().build_rw(args)
    if args.get('arch') == 'v6':   # track-and-pick
        from .model6 import build_v6
        return build_v6(args)
    if args.get('arch') == 'v8':
        from .model8 import build_v8
        return build_v8(args)
    if args.get('arch') == 'v9':
        from .model9 import build_v9
        return build_v9(args)
    return _build_base(args)


# Keys an older checkpoint may legitimately lack (the module's default init is used, as before): the charge-neuron
# thresholds ('.theta', added after the first v1 runs, e.g. runs/smoke) and the quantiser-initialised flags ('.ready').
LEGACY_MISSING = ('.theta', '.ready')


def load_checked(model, sd, what='model', path='', raw=None):
    """load_state_dict(strict=False) that fails loudly on anything but the known legacy gaps: no unexpected keys, and
    missing keys only from LEGACY_MISSING. For an EMA load (raw = the raw state dict already loaded), a key the raw
    weights have but the EMA dict lacks is refused too: it would leave a raw tensor inside weights labelled EMA."""
    miss, unexp = model.load_state_dict(sd, strict=False)
    bad = [k for k in miss if not k.endswith(LEGACY_MISSING) or (raw is not None and k in raw)]
    if bad or unexp:
        raise RuntimeError(f'{path} [{what}]: state dict does not match the model built from its args: '
                           f'missing {bad[:8]}{"..." if len(bad) > 8 else ""} ({len(bad)}), '
                           f'unexpected {list(unexp)[:8]}{"..." if len(unexp) > 8 else ""} ({len(unexp)})')
    return list(miss)


def load_eval_model(path, dev, weights='auto'):
    ck = torch.load(path, map_location=dev, weights_only=False)
    ar = ck['args']
    model = build(ar).to(dev).eval()
    raw = ck.get('model')
    if raw is not None:
        load_checked(model, raw, 'model', path)
    elif weights == 'auto':
        weights = 'ema'
    elif weights not in ('ema', 'ema2'):
        raise ValueError(f'{path} has no {weights} weights')
    label = 'raw'
    shadow = bool(((ck.get('anchors') or {}).get('ema_start') or {}).get('shadow'))   # r41: the trainer scores raw
    if weights == 'auto' and not shadow and 'ema' in ck:
        weights = 'ema'
    if weights in ('ema', 'ema2'):
        if weights not in ck:
            raise ValueError(f'{path} has no {weights.upper()} weights')
        load_checked(model, ck[weights], weights, path, raw=raw)
        label = weights
    model.set_quant(bool(ar.get('quant', 1)))
    if ck.get('rw_quota') is not None:   # v4rw trained by scripts/train.py: the quota the checkpoint was evaluated at
        model.set_quota(int(ck['rw_quota']))
    done = int(ck['done']) if 'done' in ck else int(ck['it'])
    return model, ck, label, done


def paired_weights(spec):
    """Parse raw,ema2:ema as raw/raw and decision EMA/primary EMA, keyed by the requested set."""
    for key in spec.split(','):
        left, sep, right = key.partition(':')
        right = right if sep else left
        if left not in ('raw', 'ema', 'ema2') or right not in ('raw', 'ema', 'ema2'):
            raise ValueError(f'invalid paired weights: {key}')
        yield key, left, right
