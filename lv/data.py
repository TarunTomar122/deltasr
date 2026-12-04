"""REDS training windows from the per-clip arrays written by scripts/prep_reds.py.

Splits (frozen): test = REDS4 clips 000/011/015/020 (never trained on); dev = 240/245/250/255 (held out, used for
in-training checks and gates); train = the other 262 clips.
A window is T consecutive frames, a random LR crop aligned to the 8-px motion blocks, and the matching HR crop and
block motion. With probability p_rep it is one frame repeated T times (motion zero): the settling lesson.
hr_from = N > 0 (carried-state burn-in): HR (and teacher) targets only for window frames N.. (the scored frames); the
sample, crop, repeat and flip choices are exactly those of hr_from = 0, and the targets equal hr[N:] of that sample.
hd = dict(tag, pairs=((W, j), ...), lo) (history distillation, lv/hd.py; None = off): for each teacher window W the
clip frame at window frame j, crops of hd_{tag}_d{W}_{lo}.npy (int8 residual / 255) and hd_{tag}_m{W}_{lo}.npy (16x16
HR-tile mask), flipped / transposed with the sample and appended last as d [P,3,4cs,4cs], m [P,1,4cs/16,4cs/16]. It
draws nothing from the sample RNG, so every other tensor equals the hd-off sample."""
import hashlib, json, math, os, random
import numpy as np
import torch
from torch.utils.data import Dataset

TEST = [0, 11, 15, 20]
DEV = [240, 245, 250, 255]
BLOCK = 8


def train_clips(root):
    have = sorted(int(d) for d in os.listdir(root) if os.path.exists(os.path.join(root, d, 'mv.npy')))
    return [c for c in have if c not in TEST and c not in DEV]


DECODER_PRIORS = ('decoder_mv', 'decoder_residual', 'decoder_validity', 'decoder_is_i')


def vcd_training_ids(manifest):
    source_ids = [row['recipe']['vcd_id'] for row in manifest['clips']]
    ids = [int(row['id']) for row in manifest['clips']]
    if (manifest.get('type') != 'vcd-train' or not manifest.get('audit_sha256') or not manifest.get('review_sha256')
            or not manifest.get('holdouts') or set(source_ids) & set(manifest['holdouts'])
            or len(set(source_ids)) != len(source_ids) or not ids or len(set(ids)) != len(ids)):
        raise ValueError('expected distinct VCD sources in a reviewed training manifest')
    return ids


class Clip:
    def __init__(self, root, cid, d=None, hr_path=None, codec=False):
        d = d if d is not None else os.path.join(root, f'{cid:03d}')
        self.lr = np.load(os.path.join(d, 'lr.npy'), mmap_mode='r')
        self.hr = np.load(hr_path or os.path.join(d, 'hr.npy'), mmap_mode='r')
        self.mv = np.load(os.path.join(root, f'{cid:03d}', 'mv.npy') if codec else os.path.join(d, 'mv.npy'),
                          mmap_mode='r')
        self.codec = tuple(np.load(os.path.join(d, key + '.npy'), mmap_mode='r')
                           for key in DECODER_PRIORS) if codec else None
        self.d = d
        self._flow = {}

    def flow(self, src='lr'):
        if src not in self._flow:
            f = os.path.join(self.d, 'flow.npy' if src == 'lr' else 'flow_sharp.npy')
            self._flow[src] = np.load(f, mmap_mode='r')
        return self._flow[src]


class REDSWindows(Dataset):
    def __init__(self, root, T=15, crop=64, p_rep=0.2, n=10 ** 9, seed=0, flow='', teacher=0, hr_from=0, hd=None, ids=None, codec=False):
        self.root, self.T, self.crop, self.p_rep, self.n = root, T, crop, p_rep, n
        self.hd = hd   # None = off (history distillation targets, see the module docstring)
        self.hr_from = int(hr_from)   # targets only for window frames hr_from.. (no RNG draw depends on it)
        self.flow_src = flow   # '' (none) | 'lr' | 'sharp'
        self.teacher = teacher  # 0 = none; W = causal teacher window (teacher_c{W}.npy, HR uint8)
        self.ids = train_clips(root) if ids is None else ids
        self.cache = {}
        self.seed = seed
        self.codec = codec

    def __len__(self):
        return self.n

    def clip(self, cid):
        if cid not in self.cache:
            self.cache[cid] = Clip(self.root, cid)
        return self.cache[cid]

    def __getitem__(self, i):
        rng = random.Random(hash((self.seed, i)))
        return self.window(rng, self.clip(rng.choice(self.ids)))

    def window(self, rng, c):
        Tn, H, W = c.lr.shape[:3]
        T, cs = self.T, self.crop
        t0 = rng.randint(0, Tn - T)
        y0 = rng.randint(0, (H - cs) // BLOCK) * BLOCK
        x0 = rng.randint(0, (W - cs) // BLOCK) * BLOCK
        rep = rng.random() < self.p_rep
        ts = [t0] * T if rep else list(range(t0, t0 + T))
        lr = np.stack([c.lr[t, y0:y0 + cs, x0:x0 + cs] for t in ts])
        hr = np.stack([c.hr[t, 4 * y0:4 * (y0 + cs), 4 * x0:4 * (x0 + cs)] for t in ts[self.hr_from:]])
        bh, bw = y0 // BLOCK, x0 // BLOCK
        if rep:
            mv = np.zeros((T, 2, cs // BLOCK, cs // BLOCK), np.int64)
        else:
            mv = np.stack([c.mv[t, :, bh:bh + cs // BLOCK, bw:bw + cs // BLOCK] for t in ts]).astype(np.int64)
        lr = torch.from_numpy(lr).permute(0, 3, 1, 2).float() / 255
        hr = torch.from_numpy(hr).permute(0, 3, 1, 2).float() / 255
        mv = torch.from_numpy(mv)
        if self.teacher:   # teacher HR crop for the same frames (unused on repeated windows: no distillation there)
            tcm = np.load(os.path.join(c.d, f'teacher_c{self.teacher}.npy'), mmap_mode='r')
            tc = np.stack([tcm[t, 4 * y0:4 * (y0 + cs), 4 * x0:4 * (x0 + cs)] for t in ts[self.hr_from:]])
            tc = torch.from_numpy(tc).permute(0, 3, 1, 2).float() / 255
        else:
            tc = torch.zeros(1)
        if self.hd:   # teacher residual and gain mask at window frame j for each teacher window W (no RNG draws)
            hs, ys, xs, ht = 4 * cs, 4 * y0, 4 * x0, 4 * cs // 16
            hdd, hdm = [], []
            for W_, j_ in self.hd['pairs']:
                dm_ = np.load(os.path.join(c.d, f"hd_{self.hd['tag']}_d{W_}_{self.hd['lo']}.npy"), mmap_mode='r')
                mm_ = np.load(os.path.join(c.d, f"hd_{self.hd['tag']}_m{W_}_{self.hd['lo']}.npy"), mmap_mode='r')
                hdd.append(np.asarray(dm_[ts[j_], ys:ys + hs, xs:xs + hs]))
                hdm.append(np.asarray(mm_[ts[j_], ys // 16:ys // 16 + ht, xs // 16:xs // 16 + ht]))
            hdd = torch.from_numpy(np.stack(hdd)).permute(0, 3, 1, 2).float() / 255
            hdm = torch.from_numpy(np.stack(hdm))[:, None].float()
        if self.codec:
            priors = torch.zeros(T, 3, cs, cs)
        if self.codec and c.codec is not None and not rep:
            dm, residual, valid, is_i = c.codec
            region = np.s_[ts, y0:y0+cs, x0:x0+cs]
            fl = torch.from_numpy(dm[region]).permute(0, 3, 1, 2).float() / 4
            priors[:, 0] = torch.from_numpy(residual[region]).float() / 255
            priors[:, 1] = torch.from_numpy(valid[region])
            priors[:, 2] = torch.from_numpy(is_i[ts])[:, None, None]
        elif self.flow_src and not rep:   # [T,2,cs,cs] (dx, dy), current-to-previous
            fl = torch.from_numpy(np.stack([c.flow(self.flow_src)[t, :, y0:y0 + cs, x0:x0 + cs] for t in ts]).astype(np.float32))
        else:
            fl = torch.zeros(T, 2, cs, cs)
        if rng.random() < 0.5:   # horizontal flip
            if self.codec:
                priors = priors.flip(-1)
            lr, hr, mv, fl = lr.flip(-1), hr.flip(-1), mv.flip(-1), fl.flip(-1)
            mv[:, 1] = -mv[:, 1]; fl[:, 0] = -fl[:, 0]
            tc = tc.flip(-1) if self.teacher else tc
            if self.hd:
                hdd, hdm = hdd.flip(-1), hdm.flip(-1)
        if rng.random() < 0.5:   # vertical flip
            if self.codec:
                priors = priors.flip(-2)
            lr, hr, mv, fl = lr.flip(-2), hr.flip(-2), mv.flip(-2), fl.flip(-2)
            mv[:, 0] = -mv[:, 0]; fl[:, 1] = -fl[:, 1]
            tc = tc.flip(-2) if self.teacher else tc
            if self.hd:
                hdd, hdm = hdd.flip(-2), hdm.flip(-2)
        if rng.random() < 0.5:   # transpose (mv is (dy,dx); flow is (dx,dy): both swap their two channels)
            if self.codec:
                priors = priors.transpose(-1, -2)
            lr, hr, mv, fl = lr.transpose(-1, -2), hr.transpose(-1, -2), mv.transpose(-1, -2).flip(1), fl.transpose(-1, -2).flip(1)
            tc = tc.transpose(-1, -2) if self.teacher else tc
            if self.hd:
                hdd, hdm = hdd.transpose(-1, -2), hdm.transpose(-1, -2)
        out = [lr.contiguous(), hr.contiguous(), mv.contiguous(), torch.tensor(rep)]
        if self.flow_src:
            out.append(fl.contiguous())
        if self.teacher:
            out.append(tc.contiguous())
        if self.hd:
            out += [hdd.contiguous(), hdm.contiguous()]
        if self.codec:
            out.append(priors.contiguous())
        return tuple(out)



class MixedWindows(Dataset):
    """Choose the dataset and codec from independent, absolute-index seeded streams."""
    def __init__(self, reds, mix='', vcd='', h264_frac=0, reds_h264='', *, codec_root='', **window):
        pairs = [item.split(':') for item in (mix or 'reds:1').split(',')]
        names, weights = zip(*((name, float(weight)) for name, weight in pairs))
        if (len(set(names)) != len(names) or set(names) - {'reds', 'vcd'}
                or not all(math.isfinite(w) and w > 0 for w in weights) or not math.isfinite(sum(weights))):
            raise ValueError('--mix expects unique reds/vcd names and positive finite weights')
        self.names, self.weights = names, weights
        self.windows, self.compressed = {}, {}
        self.ids = []
        self.manifest_sha256 = {}
        self.seed = window['seed']
        self.h264_frac = h264_frac
        self.codec = bool(codec_root)
        codec_manifest = self.read_manifest(codec_root, 'codec-crf23-train') if self.codec else None
        for name in names:
            root = reds if name == 'reds' else vcd
            ids = None
            if name == 'vcd':
                manifest = self.read_manifest(root, 'vcd-train')
                ids = vcd_training_ids(manifest)
                if self.codec and codec_manifest['vcd_manifest_sha256'] != self.manifest_sha256['vcd-train']:
                    raise ValueError('codec VCD was staged from another reviewed manifest')
            ds = REDSWindows(root, ids=ids, codec=self.codec, **window)
            if not ds.ids or len(set(ds.ids)) != len(ds.ids):
                raise ValueError(f'{name}: expected distinct training clips')
            self.windows[name] = ds
            self.ids.extend((name, cid) for cid in ds.ids)
            if self.codec:
                if [int(row['id']) for row in codec_manifest['datasets'][name]] != ds.ids:
                    raise ValueError(f'{name}: codec manifest must cover the same training split in the same order')
            elif name == 'reds' and h264_frac:
                manifest = self.read_manifest(reds_h264, 'reds-h264-train')
                if [int(row['id']) for row in manifest['clips']] != ds.ids:
                    raise ValueError('REDS H.264 manifest must cover the REDS training split')
            for cid in ds.ids:
                base = os.path.join(root, f'{cid:03d}')
                encoded = (os.path.join(reds_h264, f'{cid:03d}') if name == 'reds'
                           else os.path.join(base, 'h264'))
                if self.codec:
                    encoded = os.path.join(codec_root, name, f'{cid:03d}')
                hr = np.load(os.path.join(base, 'hr.npy'), mmap_mode='r')
                expected_shape = (hr.shape[0], hr.shape[1] // 4, hr.shape[2] // 4, 3)
                for directory, needed in ((base, 1 - h264_frac), (encoded, h264_frac)):
                    if not needed:
                        continue
                    files = ['lr.npy', 'mv.npy']
                    if self.codec and directory == encoded:
                        if not os.path.isfile(os.path.join(base, 'mv.npy')):
                            raise ValueError(f'{name}: missing {os.path.join(base, "mv.npy")}')
                        files = ['lr.npy', *(key + '.npy' for key in DECODER_PRIORS)]
                    elif ds.flow_src:
                        files.append('flow.npy' if ds.flow_src == 'lr' else 'flow_sharp.npy')
                    for file in files:
                        if not os.path.isfile(os.path.join(directory, file)):
                            raise ValueError(f'{name}: missing {os.path.join(directory, file)}')
                    lr = np.load(os.path.join(directory, 'lr.npy'), mmap_mode='r')
                    if lr.shape != expected_shape or lr.shape[0] < ds.T or min(lr.shape[1:3]) < ds.crop:
                        raise ValueError(f'{directory}: need matching LR/HR arrays with {ds.T} frames at crop {ds.crop}')
                    if self.codec and directory == encoded:
                        t, h, w, _ = lr.shape
                        shapes = ((t, h, w, 2), (t, h, w), (t, h, w), (t,))
                        types = (np.int16, np.uint8, np.uint8, np.uint8)
                        for key, shape, dtype in zip(DECODER_PRIORS, shapes, types, strict=True):
                            array = np.load(os.path.join(directory, key + '.npy'), mmap_mode='r')
                            if array.shape != shape or array.dtype != dtype:
                                raise ValueError(f'{directory}/{key}.npy: unexpected decoder array layout')
                if h264_frac:
                    self.compressed[(name, cid)] = (encoded, os.path.join(base, 'hr.npy'))
        self.cache = {}

    def read_manifest(self, root, kind):
        with open(os.path.join(root, 'manifest.json'), 'rb') as f:
            content = f.read()
        manifest = json.loads(content)
        if manifest.get('type') != kind:
            raise ValueError(f'{root}: expected {kind} manifest')
        self.manifest_sha256[kind] = hashlib.sha256(content).hexdigest()
        return manifest

    def __len__(self):
        return len(next(iter(self.windows.values())))

    def __getitem__(self, i):
        rng = random.Random(f'{self.seed}:{i}:mixture')
        name = rng.choices(self.names, self.weights)[0]
        use_h264 = rng.random() < self.h264_frac
        ds = self.windows[name]
        crop_rng = random.Random(hash((ds.seed, i)))
        cid = crop_rng.choice(ds.ids)
        if use_h264:
            key = (name, cid)
            if key not in self.cache:
                d, hr = self.compressed[key]
                self.cache[key] = Clip(ds.root, cid, d, hr, codec=self.codec)
            clip = self.cache[key]
        else:
            clip = ds.clip(cid)
        return ds.window(crop_rng, clip)

def load_full(root, cid, max_frames=None):
    c = Clip(root, cid)
    n = max_frames or c.lr.shape[0]
    lr = torch.from_numpy(np.ascontiguousarray(c.lr[:n])).permute(0, 3, 1, 2).float() / 255
    hr = torch.from_numpy(np.ascontiguousarray(c.hr[:n])).permute(0, 3, 1, 2).float() / 255
    mv = torch.from_numpy(np.ascontiguousarray(c.mv[:n])).long()
    return lr, hr, mv


def load_flow(root, cid, max_frames=None, src='lr'):
    c = Clip(root, cid)
    f = c.flow(src)
    n = max_frames or f.shape[0]
    return torch.from_numpy(np.ascontiguousarray(f[:n]).astype(np.float32))
