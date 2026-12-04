"""Quality vs event compute per scene type (clean x4 BI and H.264 CRF 23): v4 spiking operating points vs open live VSR rivals."""
import glob, json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = 'runs'
def load(path):
    d = json.load(open(path)); c = d['clips']
    return sum(x['y_psnr'] for x in c) / len(c), sum(x['event_macs'] for x in c) / len(c) / 1e9

def ours(scene):
    pts = []
    for tau in (1, 2, 3, 4):
        cands = [f'{R}/still-refresh2/refresh16-frac0.5/{scene}/v4-spk-tau1-refresh16-frac0.5.json'] if tau == 1 else \
                [f'{R}/still-refresh2/tau{tau}-r16f05/{scene}/v4-spk-tau{tau}-refresh16-frac0.5.json']
        if tau == 1:
            cands += [f'{R}/bench_scenes/{scene}/v4-spk-tau1.json', f'{R}/still-refresh2/period8/{scene}/v4-deployed-fp16-tau1.json']
        for f in cands:
            if os.path.exists(f):
                pts.append((tau,) + load(f)); break
    return pts

RIVALS = [('mobile-rrn', 'Mobile RRN'), ('frvsr', 'FRVSR'), ('tecogan', 'TecoGAN'), ('cda-vsr', 'CDA-VSR (codec-aware)'),
          ('edsr', 'EDSR-baseline (per frame)'), ('bicubic', 'Bicubic')]
COL = {'ours': '#D55E00', 'mobile-rrn': '#0072B2', 'frvsr': '#009E73', 'tecogan': '#CC79A7', 'cda-vsr': '#E69F00',
       'edsr': '#56B4E9', 'bicubic': '#777777'}
MK = {'mobile-rrn': 's', 'frvsr': '^', 'tecogan': 'v', 'cda-vsr': 'D', 'edsr': 'P', 'bicubic': 'x'}
SCENES = [('calls', 'Video calls'), ('webcams', 'Webcams'), ('doorbells', 'Doorbells'), ('reds-dev', 'REDS dev (busy-motion control)')]

fig, axes = plt.subplots(2, 4, figsize=(20, 10.5))
for row, crf in enumerate((None, 23)):
    for col, (scene, title) in enumerate(SCENES):
        ax = axes[row, col]; sd = scene if crf is None else f'{scene}-crf{crf}'
        ys = []
        for key, label in RIVALS:
            f = f'{R}/bench_scenes/{sd}/{key}.json'
            if not os.path.exists(f): continue
            y, g = load(f); ys.append(y)
            ax.scatter([g], [y], marker=MK[key], s=70, color=COL[key], label=label, zorder=3, linewidths=1.5)
            reuse = sorted(glob.glob(f'{R}/bench_scenes/{sd}/{key}-reuse-tau*-r30.json'))
            if reuse and crf is None:
                rp = sorted(load(r)[::-1] for r in reuse)
                ax.plot([p[0] for p in rp], [p[1] for p in rp], '--', color=COL[key], lw=1.2, alpha=0.8, zorder=2,
                        label=f'{label} + change-triggered reuse')
        if crf is None:
            pts = ours(scene)
        else:
            f = f'{R}/bench_scenes/{sd}/v4-spk-tau1.json'
            pts = [(1,) + load(f)] if os.path.exists(f) else []
            fd = f'{R}/bench_scenes/{sd}/v4-dense.json'
            if not pts and os.path.exists(fd):
                y, g = load(fd); ax.scatter([g], [y], marker='o', facecolors='none', edgecolors=COL['ours'], s=80, lw=1.8,
                                            label='Ours dense (spiking run pending)', zorder=4); ys.append(y)
        if pts:
            pts.sort(key=lambda p: p[2])
            ax.plot([p[2] for p in pts], [p[1] for p in pts], '-o', color=COL['ours'], lw=2.4, ms=7, zorder=5,
                    label='Ours: v4 spiking, τ = firing threshold (clean row: + still refresh)')
            for tau, y, g in pts:
                ax.annotate(f'τ{tau}', (g, y), textcoords='offset points', xytext=(5, -12), fontsize=8, color='#333')
            ys += [p[1] for p in pts]
        if ys:
            lo = min(y for y in ys); hi = max(ys)
            ax.set_ylim(lo - 0.15 * (hi - lo + 0.3), hi + 0.12 * (hi - lo + 0.3))
        ax.set_xlim(-3, 120)
        ax.set_title(f'{title} — ' + ('clean ×4' if crf is None else 'H.264 CRF 23 ×4'), fontsize=11)
        ax.grid(alpha=0.25); ax.set_xlabel('event GMAC / frame (lower = cheaper)')
        if col == 0: ax.set_ylabel('Y-PSNR (dB)')
fig.suptitle('Still-camera live ×4 upscaling: quality vs event compute (upper-left is better). '
             'COMISR / EGVSR omitted: released weights are BD-trained, scored 6-15 dB below bicubic on BI input.', fontsize=12)
handles = {}
for ax in axes.flat:
    for h, l in zip(*ax.get_legend_handles_labels()):
        handles.setdefault(l, h)
order = [l for l in handles if l.startswith('Ours')] + [l for l in handles if not l.startswith('Ours')]
fig.legend([handles[l] for l in order], order, loc='lower center', ncol=5, fontsize=10, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 0.96))
out = 'docs/figures/still_frontier.png'
fig.savefig(out, dpi=110); print(out)
