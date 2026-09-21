#!/usr/bin/env python3
"""Full shared-vocabulary benchmark plus separately labelled prompt-free arms."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from PIL import Image
from scripts.benchmark_perception import COMBINATIONS
from src.perception.open_vocabulary import compose_labels, pixel_counts, summarize_pixels, match_instances, summarize_matches

ARMS={**COMBINATIONS,'F_yoloe_s_promptfree':('yoloe_s_pf',None),'G_yoloe_m_promptfree':('yoloe_m_pf',None)}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--combination',choices=ARMS,required=True)
    parser.add_argument('--repeats',type=int,default=2)
    parser.add_argument('--limit',type=int,default=0,help='smoke only; 0 evaluates the entire frozen set')
    args=parser.parse_args()
    if args.repeats<1 or args.limit<0:parser.error('Invalid repeats/limit')
    dataset,out=args.dataset.resolve(),args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'predictions').mkdir()
    manifest=json.loads((dataset/'manifest.json').read_text())
    assert manifest['protocol']=='global_native_open_vocabulary'
    num_classes=manifest['num_classes']
    frames=manifest['frames'][:args.limit] if args.limit else manifest['frames']
    import torch
    import ultralytics
    from ultralytics import YOLO,YOLOE,SAM
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.manual_seed(1)
    np.random.seed(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    weights=ROOT/'weights/perception_benchmark'
    os.chdir(weights)
    det_name,seg_name=ARMS[args.combination]
    prompt_free=det_name.endswith('_pf')
    if det_name=='world':det_path=ROOT/'yolov8l-world.pt'
    else:
        scale='m' if det_name in ('yoloe_m','yoloe_m_pf') else 's'
        det_path=weights/f'yoloe-26{scale}-seg{"-pf" if prompt_free else ""}.pt'
    detector=(YOLO if det_name=='world' else YOLOE)(str(det_path)).to('cuda:0')
    if not prompt_free:detector.set_classes(manifest['prompts'])
    native_names=detector.names
    native_names=[native_names[i] for i in range(len(native_names))] if isinstance(native_names,dict) else list(native_names)
    normalize=lambda s:' '.join(s.lower().replace('_',' ').split())
    canonical={normalize(name):i for i,name in enumerate(manifest['categories'])}
    if len(canonical)!=num_classes:raise ValueError('Ambiguous normalized vocabulary')
    category_map=np.array([canonical.get(normalize(name),num_classes) for name in native_names],int)
    if not prompt_free:np.testing.assert_array_equal(category_map,np.arange(num_classes))
    (out/'model_vocabulary.json').write_text(json.dumps({'protocol':'prompt_free' if prompt_free else 'shared_820_native_names',
        'names':native_names,'native_class_mapping':category_map.tolist(),
        'mapping_rule':'case/whitespace/underscore-normalized exact name only; unmatched labels reserved, no GT-dependent synonym guesses'},indent=2)+'\n')
    seg_path=(ROOT/'mobile_sam.pt' if seg_name=='mobile' else weights/'sam2.1_t.pt') if seg_name else None
    segmenter=SAM(str(seg_path)).to('cuda:0') if seg_path else None
    hashes={p.name:sha(p) for p in (det_path,seg_path) if p}
    if det_name!='world' and not prompt_free:hashes['mobileclip2_b.ts']=sha(weights/'mobileclip2_b.ts')

    def predict(image):
        torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.inference_mode():
            result=detector.predict(image,conf=.1,iou=.7,imgsz=640,max_det=300,
                                    device=0,half=False,retina_masks=True,verbose=False)[0]
            if segmenter is not None and len(result.boxes):
                segmented=segmenter.predict(image,bboxes=result.boxes.xyxy.clone(),imgsz=1024,device=0,half=False,verbose=False)[0]
                masks=segmented.masks.data.cpu().numpy().astype(bool)
            elif segmenter is None and result.masks is not None:masks=result.masks.data.cpu().numpy().astype(bool)
            else:masks=np.zeros((0,*image.shape[:2]),bool)
            boxes=result.boxes.xyxy.cpu().numpy()
            classes=result.boxes.cls.cpu().numpy().astype(int)
            scores=result.boxes.conf.cpu().numpy()
        torch.cuda.synchronize()
        elapsed=(time.perf_counter()-start)*1000
        assert masks.shape==(len(boxes),*image.shape[:2])
        return masks,boxes,classes,scores,elapsed

    first=cv2.imread(str(dataset/frames[0]['rgb']))
    for _ in range(3):predict(first)
    torch.cuda.reset_peak_memory_stats()
    rows=[]
    for i,frame in enumerate(frames):
        for field in ('rgb','gt','instances'):assert sha(dataset/frame[field])==frame[field+'_sha256']
        image=cv2.imread(str(dataset/frame['rgb']))
        times=[]
        for _ in range(args.repeats):
            masks,boxes,raw_classes,scores,elapsed=predict(image)
            times.append(elapsed)
        classes=category_map[raw_classes]
        labels=compose_labels(masks,classes,scores,image.shape[:2],num_classes)
        gt=np.array(Image.open(dataset/frame['gt']))
        instances=np.load(dataset/frame['instances'])['instances']
        counts=pixel_counts(gt,labels,num_classes)
        matching=match_instances(gt,instances,masks,boxes,classes,scores,num_classes,manifest['surface_class_ids'])
        row=dict(id=frame['id'],scene=frame['scene'],kind=frame['view']['kind'],detections=len(boxes),
                 unmatched_label_detections=int((classes==num_classes).sum()),milliseconds=times,
                 pixel_counts=counts.tolist(),matches={k:v.tolist() for k,v in matching.items()},
                 miou=summarize_pixels(counts,num_classes)['miou'])
        rows.append(row)
        np.savez_compressed(out/'predictions'/f'{frame["id"]}.npz',labels=labels,masks=masks,
                            boxes=boxes,classes=classes,raw_classes=raw_classes,scores=scores)
        with (out/'frames.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if (i+1)%12==0:print(f'{args.combination}: {i+1}/{len(frames)}',flush=True)
    totals=np.sum([r['pixel_counts'] for r in rows],axis=0)
    times=np.array([t for r in rows for t in r['milliseconds']])
    summary=dict(combination=args.combination,protocol='prompt_free' if prompt_free else 'global_native_open_vocabulary',
        frames=len(rows),scenes=len(set(r['scene'] for r in rows)),dataset_manifest_sha256=sha(dataset/'manifest.json'),
        num_query_classes=len(native_names),gt_vocabulary_size=num_classes,weights_sha256=hashes,
        settings=dict(conf=.1,iou=.7,detector_imgsz=640,sam_imgsz=1024,half=False,max_det=300,batch=1,repeats=args.repeats,warmup=3),
        python=sys.version.split()[0],torch=torch.__version__,ultralytics=ultralytics.__version__,
        gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
        latency_mean_ms=float(times.mean()),latency_p50_ms=float(np.median(times)),latency_p95_ms=float(np.percentile(times,95)),
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        **summarize_pixels(totals,num_classes),
        surfaces=summarize_pixels(totals,num_classes,manifest['surface_class_ids']),
        objects=summarize_pixels(totals,num_classes,sorted(set(range(num_classes))-set(manifest['surface_class_ids']))),
        matches={k:summarize_matches(np.sum([r['matches'][k] for r in rows],axis=0)) for k in rows[0]['matches']},
        strata={kind:summarize_pixels(np.sum([r['pixel_counts'] for r in rows if r['kind']==kind],axis=0),num_classes)
                for kind in ('start','goal_view') if any(r['kind']==kind for r in rows)},
        detections=sum(r['detections'] for r in rows),unmatched_label_detections=sum(r['unmatched_label_detections'] for r in rows))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ('combination','protocol','frames','miou','latency_mean_ms','peak_allocated_mib','matches')},indent=2),flush=True)


if __name__=='__main__':main()
