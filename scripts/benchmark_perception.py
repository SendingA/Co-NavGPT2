#!/usr/bin/env python3
"""Run one isolated perception combination over a frozen native-semantic dataset."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from PIL import Image
from src.perception.benchmark import confusion, instance_counts, semantic_labels, summarize_confusion, summarize_instances

COMBINATIONS = {
    'A_world_mobile': ('world', 'mobile'),
    'B_world_sam21': ('world', 'sam21'),
    'C_yoloe_mobile': ('yoloe', 'mobile'),
    'D_yoloe_native': ('yoloe', None),
    'E_yoloe_m_native': ('yoloe_m', None),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--combination', choices=COMBINATIONS, required=True)
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    dataset, out = args.dataset.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'predictions').mkdir()
    manifest = json.loads((dataset/'manifest.json').read_text())
    import torch
    import ultralytics
    from ultralytics import YOLO, YOLOE, SAM
    assert torch.cuda.is_available(), 'GPU required for comparable runtime measurements'
    torch.set_num_threads(4)
    torch.manual_seed(1)
    np.random.seed(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    weights = ROOT/'weights/perception_benchmark'
    # Text encoder lookup is relative to cwd in Ultralytics; keep downloads under weights/.
    os.chdir(weights)
    detector_name, segmenter_name = COMBINATIONS[args.combination]
    detector_path = ROOT/'yolov8l-world.pt' if detector_name == 'world' else weights/('yoloe-26m-seg.pt' if detector_name == 'yoloe_m' else 'yoloe-26s-seg.pt')
    detector = (YOLO if detector_name == 'world' else YOLOE)(str(detector_path)).to('cuda:0')
    detector.set_classes(manifest['prompts'])
    segmenter_path = (ROOT/'mobile_sam.pt' if segmenter_name == 'mobile' else weights/'sam2.1_t.pt') if segmenter_name else None
    segmenter = SAM(str(segmenter_path)).to('cuda:0') if segmenter_path else None
    weight_hashes = {p.name: sha(p) for p in [detector_path, segmenter_path] if p}
    if detector_name != 'world':
        weight_hashes['mobileclip2_b.ts'] = sha(weights/'mobileclip2_b.ts')
    settings = dict(conf=.1, iou=.7, detector_imgsz=640, sam_imgsz=1024, half=False,
                    batch=1, max_det=300, retina_masks=True, warmup=3, repeats=args.repeats,
                    timing='GPU-synchronized wall time: detector + optional SAM + CPU mask/box conversion; excludes image IO, GT and scoring',
                    instance_metric='class-aware greedy mask IoU>=0.5; predictions/GT below 100 pixels excluded; not COCO AP')

    def predict(image):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            result = detector.predict(image, conf=.1, iou=.7, imgsz=640, max_det=300,
                                      device=0, half=False, retina_masks=True, verbose=False)[0]
            if segmenter is not None and len(result.boxes):
                # SAM scales prompt boxes in place; preserve original-image detector outputs.
                seg = segmenter.predict(image, bboxes=result.boxes.xyxy.clone(), imgsz=1024,
                                        device=0, half=False, verbose=False)[0]
                masks = seg.masks.data.cpu().numpy().astype(bool)
            elif segmenter is None and result.masks is not None:
                masks = result.masks.data.cpu().numpy().astype(bool)
            else:
                masks = np.zeros((0, *image.shape[:2]), dtype=bool)
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            scores = result.boxes.conf.cpu().numpy()
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-t0
        assert masks.shape == (len(boxes), *image.shape[:2]), (masks.shape, image.shape, len(boxes))
        return masks, boxes, classes, scores, elapsed

    first = cv2.imread(str(dataset/manifest['frames'][0]['rgb']))
    for _ in range(3):
        predict(first)
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for i, frame in enumerate(manifest['frames']):
        assert sha(dataset/frame['rgb']) == frame['rgb_sha256']
        assert sha(dataset/frame['gt']) == frame['gt_sha256']
        image = cv2.imread(str(dataset/frame['rgb']))
        times = []
        for _ in range(args.repeats):
            masks, boxes, classes, scores, elapsed = predict(image)
            times.append(elapsed*1000)
        labels = semantic_labels(masks, classes, scores, image.shape[:2])
        gt = np.array(Image.open(dataset/frame['gt']))
        instances = np.load(dataset/frame['instances'])['instances']
        matrix = confusion(gt, labels)
        counts = instance_counts(gt, instances, masks, classes, scores)
        row = dict(id=frame['id'], scene=frame['scene'], kind=frame['view']['kind'],
                   detections=len(boxes), milliseconds=times, confusion=matrix.tolist(),
                   instance_counts=counts.tolist(), **summarize_confusion(matrix))
        rows.append(row)
        np.savez_compressed(out/'predictions'/f'{frame["id"]}.npz', labels=labels,
                            masks=masks, boxes=boxes, classes=classes, scores=scores)
        with (out/'frames.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        if (i+1)%12 == 0:
            print(f'{args.combination}: {i+1}/{len(manifest["frames"])}', flush=True)
    matrix = np.sum([r['confusion'] for r in rows], axis=0)
    counts = np.sum([r['instance_counts'] for r in rows], axis=0)
    times = np.array([t for r in rows for t in r['milliseconds']])
    report = dict(combination=args.combination, frames=len(rows), scenes=len(set(r['scene'] for r in rows)),
        dataset_manifest_sha256=sha(dataset/'manifest.json'), settings=settings, weights_sha256=weight_hashes,
        python=sys.version.split()[0], torch=torch.__version__, ultralytics=ultralytics.__version__,
        gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
        latency_mean_ms=float(times.mean()), latency_p50_ms=float(np.median(times)),
        latency_p95_ms=float(np.percentile(times, 95)),
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        **summarize_confusion(matrix), instances=summarize_instances(counts),
        strata={kind:summarize_confusion(np.sum([r['confusion'] for r in rows if r['kind']==kind],axis=0)) for kind in ('start','goal_view')})
    (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
