"""Collect every headline benchmark number (mean Y-PSNR, RGB-PSNR, event GMAC/frame, clip count) into runs/paper/results.json + results.md."""
import glob, json, os
R = 'runs'
def load(f):
    if not os.path.exists(f): return None
    d = json.load(open(f)); c = d['clips']; n = len(c)
    return dict(y=round(sum(x['y_psnr'] for x in c) / n, 3), rgb=round(sum(x['rgb_psnr'] for x in c) / n, 3),
                g=round(sum(x['event_macs'] for x in c) / n / 1e9, 2), clips=n, file=f)
rows = []
def add(track, scene, model, setting, f):
    r = load(f)
    if r: rows.append(dict(track=track, scene=scene, model=model, setting=setting, **r))
RIV = ['bicubic', 'mobile-rrn', 'frvsr', 'tecogan', 'cda-vsr', 'edsr']
for sc in ['calls', 'webcams', 'doorbells', 'reds-dev', 'webcams-vcd2', 'cctv-meva']:
    for crf in (None, 23):
        d = sc if crf is None else f'{sc}-crf23'; tr = 'clean' if crf is None else 'h264-crf23'
        for m in RIV: add(tr, sc, m, 'released weights', f'{R}/bench_scenes/{d}/{m}.json')
        for f in sorted(glob.glob(f'{R}/bench_scenes/{d}/mobile-rrn-reuse-tau*-r30.json')):
            add(tr, sc, 'mobile-rrn+reuse', os.path.basename(f)[11:-5], f)
        if crf is None:
            for tau in (1, 2, 3, 4, 6, 8):
                f = (f'{R}/still-refresh2/refresh16-frac0.5/{sc}/v4-spk-tau1-refresh16-frac0.5.json' if tau == 1 else
                     f'{R}/still-refresh2/tau{tau}-r16f05/{sc}/v4-spk-tau{tau}-refresh16-frac0.5.json')
                add(tr, sc, 'v4 (base)', f'tau{tau} + still refresh', f)
            for st in ('132500', '135000', '137500', '140000'):
                add(tr, sc, f'v4-codec@{st}', 'tau2 + still refresh', f'{R}/ft-eval/codec-nc-{st}/{sc}/v4-spk-tau2-refresh16-frac0.5.json')
            add(tr, sc, 'v4 (base)', 'tau2 + still refresh', f'{R}/bigtest/parent/{sc}/v4-spk-tau2-refresh16-frac0.5.json')
            add(tr, sc, 'v4-codec@135000', 'tau2 + still refresh', f'{R}/bigtest/codec-135000/{sc}/v4-spk-tau2-refresh16-frac0.5.json')
        else:
            for f in sorted(glob.glob(f'{R}/ft-eval/codec-nc-1*-norefresh/{d}/v4-spk-tau*-codec.json')):
                st = f.split('codec-nc-')[1].split('-')[0]; tau = f.split('spk-')[1].split('-')[0]
                add(tr, sc, f'v4-codec@{st}', f'{tau}, codec flow, no still refresh', f)
            add(tr, sc, 'v4-codec@135000', 'tau2, codec flow, no still refresh', f'{R}/bigtest/codec-135000/{d}/v4-spk-tau2-codec.json')
            add(tr, sc, 'v4-codec@135000', 'tile-gated tau2, codec flow', f'{R}/bigtest/codec-135000/{d}/v4-tile-only-tau2-codec.json')
            add(tr, sc, 'v4 (base)', 'tau2 + still refresh', f'{R}/still-refresh2/crf23-tau2-r16f05/{d}/v4-spk-tau2-refresh16-frac0.5.json')
            if sc == 'reds-dev':
                add(tr, sc, 'v4-codec@132500', 'tau2, codec flow, still refresh',
                    f'{R}/ft-eval/codec-nc-132500/{d}/v4-spk-tau2-refresh16-frac0.5-codec.json')
for m in ['cda-vsr', 'mobile-rrn', 'frvsr', 'bicubic']:
    add('reds4-cdaproto', 'reds4', m, 'CDA-VSR protocol', f'{R}/bench_scenes/reds4-crf23-cdaproto/{m}.json')
for f in sorted(glob.glob(f'{R}/cdaproto/**/*.json', recursive=True)):
    add('reds4-cdaproto' if 'reds4' in f else 'vid4-comisr', 'reds4' if 'reds4' in f else 'vid4', 'v4-codec@132500' if 'codec' in f else 'v4 (base)', os.path.basename(f)[:-5], f)
os.makedirs('runs/paper', exist_ok=True)
json.dump(rows, open('runs/paper/results.json', 'w'), indent=1)
with open('runs/paper/results.md', 'w') as o:
    o.write('| track | scene | model | setting | clips | Y-PSNR | RGB-PSNR | event GMAC/frame |\n|---|---|---|---|---|---|---|---|\n')
    for r in rows: o.write(f"| {r['track']} | {r['scene']} | {r['model']} | {r['setting']} | {r['clips']} | {r['y']} | {r['rgb']} | {r['g']} |\n")
print(len(rows), 'rows')
