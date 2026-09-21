# Matched YOLO/SAM perception benchmark

This local experiment is separate from live navigation and VLM calls.

| ID | Detector | Segmentation |
| --- | --- | --- |
| A | yolov8l-world.pt | mobile_sam.pt |
| B | yolov8l-world.pt | sam2.1_t.pt |
| C | yoloe-26s-seg.pt | mobile_sam.pt |
| D | yoloe-26s-seg.pt | Native YOLOE masks |
| E | yoloe-26m-seg.pt | Native YOLOE masks |

The production detector remains unchanged. Outputs are under
`outputs/perception_benchmark/`; downloaded candidate weights are under
`weights/perception_benchmark/`. Both directories are Git-ignored.

## Inputs and labels

Capture four views from each of the 36 HM3D validation scene shards: first and
midpoint episode starts, plus two category-rotated first-object best goal
viewpoints. Selection is deterministic and does not use detector outputs.
RGB and native semantic sensors share 640x480 resolution, 79-degree horizontal
field of view, and camera height 0.88 m. No fire, robots or people are inserted.

ObjectNav goal lists do not contain all visible class instances. The refinement
step derives a consistent exact-name taxonomy from native names of all benchmark
goal instances, then applies it to ALL native instances. The alias table is
recorded in the manifest. This follows dataset taxonomy, including unusual
assignments such as certain bed parts and flower containers; these are not newly
hand-labelled masks. Geometry holes and scan/annotation errors remain possible.

Six categories are scored: chair, bed, plant, toilet, tv_monitor and sofa.
All models use the unchanged seven project prompts, including `tv_screen` and
`person`. Person is not scored separately because no people are inserted.
Native semantic ID 0 is ignored; other non-target categories are background.

## Reproduce

Use the existing navigation Python environment and a working CUDA GPU. Run from
the repository root. Output directories must not already exist.

```bash
python scripts/capture_perception_benchmark.py --output outputs/perception_benchmark/capture_new
python scripts/refine_perception_ground_truth.py --source outputs/perception_benchmark/capture_new --output outputs/perception_benchmark/dataset_new
```

Place `sam2.1_t.pt`, `yoloe-26s-seg.pt`, `yoloe-26m-seg.pt` and `mobileclip2_b.ts` in
`weights/perception_benchmark/`. Keep existing `mobile_sam.pt` and
`yolov8l-world.pt` in their current root locations. Official model references:
[YOLOE](https://docs.ultralytics.com/models/yoloe/) and
[SAM 2](https://docs.ultralytics.com/models/sam-2/).

Run sequentially, with each combination in a fresh process:

```bash
for combination in A_world_mobile B_world_sam21 C_yoloe_mobile D_yoloe_native E_yoloe_m_native; do
  python scripts/benchmark_perception.py --dataset outputs/perception_benchmark/dataset_new --output "outputs/perception_benchmark/results_new/$combination" --combination "$combination" --repeats 2
done
python scripts/summarize_perception_benchmark.py --dataset outputs/perception_benchmark/dataset_new --results outputs/perception_benchmark/results_new
python -m unittest tests.test_perception_benchmark -v
```

## Measurements and controls

- Detector confidence 0.1, IoU parameter 0.7, input size 640, max_det 300,
  batch 1, FP32. SAM input size 1024. YOLOE uses full-resolution masks and its
  released default prediction head; detector changes include postprocessing.
  No threshold tuning is performed on this set.
- Three warmup calls are excluded. Each frame is timed twice with CUDA
  synchronization. Timing includes detector, optional SAM, and CPU output
  conversion; excludes image loading, semantic label compositing, metrics, disk
  writes, simulation, mapping and VLM calls. It is not navigation step latency.
- Peak allocated and reserved memory are measured by PyTorch after warmup in
  isolated processes, not whole-process NVIDIA-SMI memory.
- SAM scales box prompts in place. Pass a clone and preserve detector boxes.
  Summary generation verifies matched boxes, classes and scores for A/B and
  C/D with tolerance 1e-5.
- Pixel mIoU is the macro mean over six target classes from the aggregate
  confusion matrix. Background and person are excluded from the mean;
  target-class predictions on background still contribute false positives.
  Overlapping masks resolve by detector confidence.
- Instance P/R/F1 uses confidence-ordered one-to-one matching at mask IoU 0.5,
  excluding GT and prediction masks below 100 pixels. This is NOT COCO mAP.
- Start views and goal views are reported separately. A scene-paired bootstrap
  with 1,000 resamples estimates 95% intervals for mIoU changes against A.
  These intervals do not establish equivalence or non-inferiority.
- A fixed-scene gallery and explicitly labelled largest D-minus-A changes are
  exported. Input hashes, weight hashes, versions, poses, masks and per-frame
  measurements are retained.

The completed dataset is `hm3d_36_v3` and final runs are `results_v2`.
Earlier pilots, incomplete captures, and `results_v1` are excluded from the final
comparison. Success/SPL and VLM reasoning speed require a subsequent matched
closed-loop navigation experiment.
