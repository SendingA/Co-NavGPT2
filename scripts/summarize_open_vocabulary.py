#!/usr/bin/env python3
"""Audit and summarize shared-vocabulary and prompt-free protocols separately."""
import argparse
import colorsys
import csv
import json
from pathlib import Path
import sys
import hashlib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image,ImageDraw
from scripts.benchmark_open_vocabulary import ARMS
from src.perception.open_vocabulary import summarize_pixels,summarize_matches


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--results',type=Path,required=True)
    args=parser.parse_args()
    dataset,results=args.dataset.resolve(),args.results.resolve()
    manifest=json.loads((dataset/'manifest.json').read_text())
    n=manifest['num_classes']
    names=list(ARMS)
    summaries,rows={},{}
    for name in names:
        summaries[name]=json.loads((results/name/'summary.json').read_text())
        rows[name]=[json.loads(line) for line in (results/name/'frames.jsonl').read_text().splitlines()]
        assert [r['id'] for r in rows[name]]==[f['id'] for f in manifest['frames']]
        assert summaries[name]['dataset_manifest_sha256']==hashlib.sha256((dataset/'manifest.json').read_bytes()).hexdigest()
    checks={}
    for left,right in [('A_world_mobile','B_world_sam21'),('C_yoloe_mobile','D_yoloe_native')]:
        for frame in manifest['frames']:
            a=np.load(results/left/'predictions'/f'{frame["id"]}.npz')
            b=np.load(results/right/'predictions'/f'{frame["id"]}.npz')
            for field in ('boxes','classes','scores'):np.testing.assert_allclose(a[field],b[field],atol=1e-5,rtol=1e-5)
        assert summaries[left]['matches']['box_aware']==summaries[right]['matches']['box_aware']
        checks[f'{left} vs {right}']='144 matched detector outputs; identical box metrics'
    stable=np.flatnonzero((np.array(manifest['class_gt_pixels'])>=1000)&(np.array(manifest['class_gt_frame_counts'])>=2)).tolist()
    for name in names:
        totals=np.sum([r['pixel_counts'] for r in rows[name]],axis=0)
        summaries[name]['supported_class_miou']=summarize_pixels(totals,n,stable)['miou']
        summaries[name]['supported_class_count']=len(stable)
    scenes=sorted({f['scene'] for f in manifest['frames']})
    scene_counts={name:np.array([np.sum([r['pixel_counts'] for r in rows[name] if r['scene']==scene],axis=0) for scene in scenes]) for name in names[:5]}
    rng=np.random.default_rng(1)
    samples={name:[] for name in names[1:5]}
    for _ in range(1000):
        indices=rng.integers(0,len(scenes),len(scenes))
        base=summarize_pixels(scene_counts[names[0]][indices].sum(axis=0),n)['miou']
        for name in names[1:5]:samples[name].append(summarize_pixels(scene_counts[name][indices].sum(axis=0),n)['miou']-base)
    coverage={}
    for name in names[5:]:
        vocab=json.loads((results/name/'model_vocabulary.json').read_text())
        matched=sorted(set(vocab['native_class_mapping'])-{n})
        present=np.asarray(manifest['class_gt_pixels'])>0
        coverage[name]=dict(native_vocabulary_exact_matches=len(matched),visible_native_class_matches=int(present[matched].sum()),
            exact_match_gt_pixel_fraction=float(np.asarray(manifest['class_gt_pixels'])[matched].sum()/sum(manifest['class_gt_pixels'])),
            caveat='Name coverage is not detection recall; synonym/part-level mismatches remain; inspect class-agnostic scores separately')
    report=dict(scenes=len(scenes),frames=len(manifest['frames']),vocabulary=n,observed_classes=manifest['observed_classes'],
                shared_vocabulary=summaries|{},detector_pair_checks=checks,promptfree_name_coverage=coverage,
                paired_scene_bootstrap_95pct_miou_delta_vs_A={k:np.percentile(v,[2.5,97.5]).tolist() for k,v in samples.items()})
    # Explicit split prevents prompt-free checkpoints from being mistaken for the same query protocol.
    report['shared_vocabulary']={k:summaries[k] for k in names[:5]}
    report['prompt_free']={k:summaries[k] for k in names[5:]}
    (results/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    for filename,group in [('shared_vocabulary.csv',names[:5]),('prompt_free.csv',names[5:])]:
        with (results/filename).open('w') as f:
            writer=csv.writer(f)
            writer.writerow(['combination','mIoU_GT_present','supported_class_mIoU','box_F1','mask_F1','agnostic_box_F1','agnostic_mask_F1','mean_ms','peak_allocated_MiB'])
            for name in group:
                s=summaries[name]
                writer.writerow([name,s['miou'],s['supported_class_miou'],s['matches']['box_aware']['f1'],s['matches']['mask_aware']['f1'],s['matches']['box_agnostic']['f1'],s['matches']['mask_agnostic']['f1'],s['latency_mean_ms'],s['peak_allocated_mib']])
    with (results/'per_class.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['class','gt_pixels','gt_frames',*names])
        for c,label in enumerate(manifest['categories']):
            writer.writerow([label,manifest['class_gt_pixels'][c],manifest['class_gt_frame_counts'][c],*[summaries[name]['class_iou'][c] for name in names]])
    # Constant samples: one start view from each sixth scene; no score-based selection.
    selected=[i for i,f in enumerate(manifest['frames']) if f['id'].endswith('_00')][::6]
    palette=np.zeros((65536,3),np.uint8)
    palette[0]=[135,135,135]
    for i in range(1,n+2):palette[i]=np.array(colorsys.hsv_to_rgb((i*.61803398875)%1,.65,.9))*255
    shown=['A_world_mobile','B_world_sam21','D_yoloe_native','F_yoloe_s_promptfree']
    canvas=Image.new('RGB',(320*(len(shown)+2),282*len(selected)+30),'white')
    draw=ImageDraw.Draw(canvas)
    for j,title in enumerate(['RGB','Native all-class GT',*shown]):draw.text((j*320+5,5),title,fill='black')
    for row,index in enumerate(selected):
        frame=manifest['frames'][index]
        rgb=Image.open(dataset/frame['rgb']).convert('RGB')
        labels=[np.array(Image.open(dataset/frame['gt']))]
        for name in shown:labels.append(np.load(results/name/'predictions'/f'{frame["id"]}.npz')['labels'])
        panels=[rgb]
        for labelmap in labels:
            panel=Image.fromarray(palette[labelmap]).resize((320,240),Image.Resampling.NEAREST)
            pd=ImageDraw.Draw(panel)
            ids,counts=np.unique(labelmap,return_counts=True)
            visible=sorted(zip(ids,counts),key=lambda x:-x[1])
            for cid,_ in [p for p in visible if 0<p[0]<=n][:7]:
                yy,xx=np.nonzero(labelmap==cid)
                x,y=int(np.median(xx)/2),int(np.median(yy)/2)
                text=manifest['categories'][cid-1][:22]
                pd.text((min(x,180),min(y,222)),text,fill='white',stroke_width=1,stroke_fill='black')
            panels.append(panel)
        for j,panel in enumerate(panels):canvas.paste(panel.resize((320,240)),(j*320,30+282*row))
        draw.text((5,30+282*row+244),frame['id'],fill='black')
    canvas.save(results/'open_vocabulary_gallery.png')
    # Show original discovered names, including labels outside native taxonomy.
    raw_canvas=Image.new('RGB',(320*3,282*len(selected)+30),'white')
    rd=ImageDraw.Draw(raw_canvas)
    for j,title in enumerate(['RGB','YOLOE-S prompt-free','YOLOE-M prompt-free']):rd.text((j*320+5,5),title,fill='black')
    for row,index in enumerate(selected):
        frame=manifest['frames'][index]
        raw_canvas.paste(Image.open(dataset/frame['rgb']).convert('RGB').resize((320,240)),(0,30+282*row))
        for column,name in enumerate(names[5:],1):
            pred=np.load(results/name/'predictions'/f'{frame["id"]}.npz')
            vocab=json.loads((results/name/'model_vocabulary.json').read_text())['names']
            raw_labels=np.zeros((480,640),np.uint16)
            for p in np.argsort(pred['scores'],kind='stable'):
                raw_labels[pred['masks'][p]]=pred['raw_classes'][p]+1
            raw_palette=np.zeros((len(vocab)+1,3),np.uint8)
            raw_palette[0]=135
            for j,label in enumerate(vocab,1):
                hue=int(hashlib.sha256(label.encode()).hexdigest()[:8],16)/2**32
                raw_palette[j]=np.array(colorsys.hsv_to_rgb(hue,.65,.9))*255
            panel=Image.fromarray(raw_palette[raw_labels]).resize((320,240),Image.Resampling.NEAREST)
            pd=ImageDraw.Draw(panel)
            ids,areas=np.unique(raw_labels,return_counts=True)
            for cid,_ in sorted([(i,a) for i,a in zip(ids,areas) if i],key=lambda x:-x[1])[:8]:
                yy,xx=np.nonzero(raw_labels==cid)
                pd.text((min(int(np.median(xx)/2),180),min(int(np.median(yy)/2),222)),vocab[cid-1][:22],
                        fill='white',stroke_width=1,stroke_fill='black')
            raw_canvas.paste(panel,(column*320,30+282*row))
        rd.text((5,30+282*row+244),frame['id'],fill='black')
    raw_canvas.save(results/'prompt_free_discovered_names.png')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.arange(5)
    fig,axes=plt.subplots(1,3,figsize=(14,4.3),constrained_layout=True)
    for j,(key,title) in enumerate([('miou','Pixel mIoU (%)'),('mask','Box and mask F1 (%)'),('latency_mean_ms','Mean inference latency (ms)')]):
        if key=='mask':
            axes[j].bar(x-.18,[100*summaries[k]['matches']['box_aware']['f1'] for k in names[:5]],.36,label='Box')
            axes[j].bar(x+.18,[100*summaries[k]['matches']['mask_aware']['f1'] for k in names[:5]],.36,label='Mask')
            axes[j].legend()
        else:axes[j].bar(x,[(100 if key=='miou' else 1)*summaries[k][key] for k in names[:5]])
        axes[j].set_ylabel(title)
        axes[j].set_xticks(x,['A World+Mobile','B World+SAM2.1','C YOLOE-S+Mobile','D YOLOE-S','E YOLOE-M'],rotation=30,ha='right')
        axes[j].grid(axis='y',alpha=.2)
    fig.suptitle('Same 820 queries / 294 visible native classes / 36 scenes / 144 images')
    fig.savefig(results/'quality_latency.png',dpi=180)
    plt.close(fig)
    print(json.dumps({name:{k:summaries[name][k] for k in ('miou','latency_mean_ms','matches')} for name in names},indent=2))


if __name__=='__main__':main()
