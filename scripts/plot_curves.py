"""Training curves from runs/*/log.jsonl -> runs/curves.png.
Left: dev PSNR on four REDS clips vs training step. Middle: training pixel loss.
Right: share of memory values that still change after the same input repeats ten times."""
import json, os, sys, glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
runs = sys.argv[1].split(',') if len(sys.argv) > 1 else sorted(os.path.basename(d) for d in glob.glob(os.path.join(R, 'runs', '*'))
                                                            if os.path.exists(os.path.join(d, 'log.jsonl')))
ink, ink2, grid, surf = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
LABEL = {'p1-set0': 'No memory-change penalty (0)',
         'p1-set0.002': 'Small memory-change penalty (0.002)',
         'p1-set0.01': 'Larger memory-change penalty (0.01)',
         'v2-dense': 'v2 dense twin', 'v2-spk': 'v2 spiking run', 'v2-subpel': 'v2 + sub-pixel alignment', 'v2-cs32': 'v2 + wider state'}
COL = ['#2a78d6', '#eb6834', '#1baf7a', '#8a5cd1', '#d1a03b', '#52514e']
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), dpi=140)
fig.patch.set_facecolor(surf)
ALL = []
for i, r in enumerate(runs):
    L = [json.loads(l) for l in open(os.path.join(R, 'runs', r, 'log.jsonl'))]
    E = [l for l in L if 'dev_psnr' in l]
    T = [l for l in L if 'l_pix' in l]
    c = COL[i % len(COL)]
    if E:
        axs[0].plot([e['it'] / 1000 for e in E], [e['dev_psnr'] for e in E], '-o', ms=3, color=c, lw=1.8, label=LABEL.get(r, r))
        memory_rows = [e for e in E if e.get('mem_changed_f10') is not None]
        if memory_rows:
            axs[2].plot([e['it'] / 1000 for e in memory_rows],
                        [max(e['mem_changed_f10'], 1e-5) for e in memory_rows], '-o', ms=3, color=c, lw=1.8)
    if T:
        w = 40   # rolling mean over 40 logged points (= 2,000 steps)
        xs = [t['it'] / 1000 for t in T][w - 1:]
        ys = [sum(t['l_pix'] for t in T[j - w + 1:j + 1]) / w for j in range(w - 1, len(T))]
        axs[1].plot(xs, ys, color=c, lw=1.4)
        ALL.extend(e['dev_psnr'] for e in E if e['it'] >= 5000)
axs[2].axhline(0.01, color='#9c9b96', ls='--', lw=1.2)
axs[2].text(0.02, 0.011, 'goal: < 1%', color=ink2, fontsize=9, transform=axs[2].get_yaxis_transform())
axs[2].set_yscale('log')
axs[2].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v * 100:g}%'))
axs[2].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
titles = ['Quality on held-out REDS clips (dB, higher is better)', 'Training loss (lower is better)',
          'Memory values still changing after 10 repeated frames']
for ax, t in zip(axs, titles):
    ax.set_facecolor(surf); ax.set_title(t, loc='left', fontsize=10.5, color=ink)
    ax.set_xlabel('training steps (thousands)', color=ink2)
    ax.grid(True, color=grid, lw=0.8); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(colors=ink2)
if ALL:
    axs[0].set_ylim(min(ALL) - 0.15, max(ALL) + 0.1)
axs[0].legend(frameon=False, fontsize=9, loc='lower right')
axs[1].set_title('Training loss, smoothed over 2,000 steps (lower is better)', loc='left', fontsize=10.5, color=ink)
fig.tight_layout()
out = os.path.join(R, 'runs', 'curves.png')
fig.savefig(out, facecolor=surf); print(out)
