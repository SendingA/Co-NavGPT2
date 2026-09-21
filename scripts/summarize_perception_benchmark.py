#!/usr/bin/env python3
"""Summarize complete matched runs and export native-GT visual comparisons."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image, ImageDraw
from src.perception.benchmark import summarize_confusion
from scripts.benchmark_perception import COMBINATIONS

COLORS = np.array([[145,145,145],[70,180,255],[170,100,225],[50,185,90],
                   [245,200,70],[240,130,45],[80,210,195],[225,110,175]]+[[0,0,0]]*248, np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    dataset, results = args.dataset.resolve(), args.results.resolve()
    manifest = json.loads((dataset/'manifest.json').read_text())
    manifest_hash = hashlib.sha256((dataset/'manifest.json').read_bytes()).hexdigest()
    summaries, rows = {}, {}
    for name in COMBINATIONS:
        summaries[name] = json.loads((results/name/'summary.json').read_text())
        rows[name] = [json.loads(line) for line in (results/name/'frames.jsonl').read_text().splitlines()]
        assert summaries[name]['dataset_manifest_sha256'] == manifest_hash
        assert [r['id'] for r in rows[name]] == [r['id'] for r in manifest['frames']]
    # These comparisons must isolate the segmenter using identical detections.
    pair_checks = {}
    for left, right in [('A_world_mobile','B_world_sam21'),('C_yoloe_mobile','D_yoloe_native')]:
        for frame in manifest['frames']:
            a = np.load(results/left/'predictions'/f'{frame["id"]}.npz')
            b = np.load(results/right/'predictions'/f'{frame["id"]}.npz')
            for field in ('boxes','classes','scores'):
                np.testing.assert_allclose(a[field], b[field], atol=1e-5, rtol=1e-5)
        pair_checks[f'{left} vs {right}'] = 'identical boxes/classes/scores within 1e-5'
    names = list(COMBINATIONS)
    scenes = sorted({f['scene'] for f in manifest['frames']})
    matrices = {name: np.array([np.sum([r['confusion'] for r in rows[name] if r['scene']==scene],axis=0) for scene in scenes]) for name in names}
    rng = np.random.default_rng(1)
    bootstrap = {name: [] for name in names[1:]}
    for _ in range(1000):
        indices = rng.integers(0, len(scenes), len(scenes))
        base = summarize_confusion(matrices[names[0]][indices].sum(axis=0))['miou']
        for name in names[1:]:
            bootstrap[name].append(summarize_confusion(matrices[name][indices].sum(axis=0))['miou']-base)
    intervals = {name: np.percentile(values,[2.5,97.5]).tolist() for name,values in bootstrap.items()}
    comparison = dict(dataset_frames=len(manifest['frames']), scenes=len(scenes), summaries=summaries,
                      detector_pair_checks=pair_checks, paired_scene_bootstrap_95pct_miou_delta_vs_A=intervals)
    (results/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    with (results/'comparison.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['combination','mIoU','mask_P_at_05','mask_R_at_05','mask_F1_at_05','mean_ms','p95_ms','allocated_MiB'])
        for name,s in summaries.items():
            writer.writerow([name,s['miou'],s['instances']['precision'],s['instances']['recall'],s['instances']['f1'],s['latency_mean_ms'],s['latency_p95_ms'],s['peak_allocated_mib']])
    # Fixed-by-scene gallery plus explicitly labelled largest changes; no hidden cherry-picking.
    fixed = [next(i for i,f in enumerate(manifest['frames']) if f['view'].get('category')==category)
             for category in manifest['categories']]
    delta = [(i,(rows[names[3]][i]['miou'] or 0)-(rows[names[0]][i]['miou'] or 0)) for i in range(len(manifest['frames']))]
    extremes = [i for i,_ in sorted(delta,key=lambda x:x[1])[:3]] + [i for i,_ in sorted(delta,key=lambda x:x[1])[-3:]]
    for gallery, indices in [('fixed_scene_gallery',fixed),('largest_D_minus_A_changes',extremes)]:
        canvas = Image.new('RGB',(320*(len(names)+2),270*len(indices)+30),'white')
        draw = ImageDraw.Draw(canvas)
        for j,title in enumerate(['RGB','Native GT',*names]):
            draw.text((j*320+5,5),title,fill='black')
        for row,index in enumerate(indices):
            frame = manifest['frames'][index]
            panels = [Image.open(dataset/frame['rgb']).convert('RGB'), Image.fromarray(COLORS[np.array(Image.open(dataset/frame['gt']))])]
            for name in names:
                pred = np.load(results/name/'predictions'/f'{frame["id"]}.npz')['labels']
                panels.append(Image.fromarray(COLORS[pred]))
            for j,panel in enumerate(panels):
                canvas.paste(panel.resize((320,240),Image.Resampling.NEAREST),(j*320,30+270*row))
            draw.text((5,30+270*row+242),frame['id']+' '+frame['view']['kind'],fill='black')
        canvas.save(results/f'{gallery}.png')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    short = ['A: World+Mobile', 'B: World+SAM2.1', 'C: YOLOE-S+Mobile', 'D: YOLOE-S', 'E: YOLOE-M']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    x = np.arange(len(names))
    axes[0].bar(x-.18,[100*summaries[n]['miou'] for n in names],.36,label='All 144 views')
    axes[0].bar(x+.18,[100*summaries[n]['strata']['start']['miou'] for n in names],.36,label='72 start views')
    axes[0].set_ylabel('Six-class pixel mIoU (%)')
    axes[0].legend()
    axes[0].set_ylim(0,60)
    axes[1].bar(x,[summaries[n]['latency_mean_ms'] for n in names],color='#3b8a78')
    axes[1].set_ylabel('Mean perception inference latency (ms)')
    for ax in axes:
        ax.set_xticks(x,short,rotation=25,ha='right')
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('36 HM3D scenes, fixed inputs / RTX 4060 Ti / FP32 / batch 1')
    fig.savefig(results/'quality_latency.png',dpi=180)
    plt.close(fig)
    print(json.dumps({name: {k:s[k] for k in ('miou','latency_mean_ms','latency_p95_ms','peak_allocated_mib','instances')} for name,s in summaries.items()},indent=2))


if __name__ == '__main__':
    main()
