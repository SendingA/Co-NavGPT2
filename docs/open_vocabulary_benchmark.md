# Open-vocabulary detection and segmentation comparison

This experiment reuses 144 RGB/native-instance renders from 36 HM3D scenes.
RGB hashes, poses and resolution remain unchanged. Live navigation is unchanged.

## Protocols

- Shared vocabulary: every model receives the same global list of 820 valid
  native category names across all 36 scenes. No per-image or per-scene GT
  filtering. Exclude only `unknown` and `unknown/remove`. Objects, parts and
  architectural surfaces are included. This is an evaluation taxonomy, not a
  claim that models were never trained on these categories.
- Prompt-free: YOLOE-26 S/M `*-seg-pf.pt` checkpoints use their own 4,585-name
  vocabulary without `set_classes`. Report separately from the 820-query runs.

Open vocabulary allows inference-time category queries; it does not mean
unlimited category discovery. Prompt-free YOLOE also has a finite vocabulary.
Official references: [YOLOE](https://docs.ultralytics.com/models/yoloe/) and
[YOLO-World](https://docs.ultralytics.com/models/yolo-world/).

## Labels and metrics

294 of the 820 query categories occur in these views. Labels use uint16 and
ignore index 65535, not the old uint8 six-class palette. Unknown/unannotated
native instances are void. Native names remain distinct: chair, armchair and
dining chair are separate labels.

- Pixel mIoU averages over fixed GT-present categories. Keep class IoU,
  frequency-weighted IoU, pixel accuracy and surface/object subsets. A second
  support subset requires 1,000 GT pixels and visibility in two frames, selected
  without predictions.
- Box/mask F1 use separate confidence-ordered one-to-one matching at IoU 0.5.
  Exclude GT instances below 100 pixels. Exclude predicted boxes with area below
  100 from box scoring and predicted valid masks below 100 from mask scoring.
  Box scoring never depends on SAM masks. These metrics are not COCO AP.
- Class-aware scores require exact category agreement. Class-agnostic scores
  measure geometry regardless of names; they are not semantic accuracy.
- Prompt-free semantic mapping uses case/whitespace/underscore-normalized exact
  names only. Unmapped predictions remain separate; no GT-aware synonym guessing.
  Report name coverage and raw discovered labels. Class-agnostic scores help
  distinguish geometry errors from this deliberately strict taxonomy mapping.
- Native walls may be split into multiple instances. A whole-wall mask may fail
  instance matching despite reasonable semantic coverage. Inspect pixel scores
  and qualitative examples too.

Confidence 0.1, IoU parameter 0.7, detector input 640, FP32, batch 1, max_det 300;
SAM input 1024. Three warmups excluded, each frame timed twice. Each arm runs in
an isolated sequential GPU process. Timings include inference and CPU output
conversion, excluding metrics, IO, simulation, mapping and VLM calls. Clone box
prompts before SAM to prevent in-place coordinate changes.

## Reproduce

Use the navigation Python environment with CUDA, from repository root. Choose
unused output directories. The five shared-query arms use the prior checkpoints;
extra weights `yoloe-26s-seg-pf.pt` and `yoloe-26m-seg-pf.pt` reside under
`weights/perception_benchmark/`. All candidate weights come from official
Ultralytics releases; hashes and versions are saved.

```bash
python scripts/build_open_vocabulary_benchmark.py --source outputs/perception_benchmark/hm3d_36_v3 --output outputs/perception_benchmark/open_vocab_dataset_new
for combination in A_world_mobile B_world_sam21 C_yoloe_mobile D_yoloe_native E_yoloe_m_native F_yoloe_s_promptfree G_yoloe_m_promptfree; do
  python scripts/benchmark_open_vocabulary.py --dataset outputs/perception_benchmark/open_vocab_dataset_new --output "outputs/perception_benchmark/open_vocab_results_new/$combination" --combination "$combination" --repeats 2
done
python scripts/summarize_open_vocabulary.py --dataset outputs/perception_benchmark/open_vocab_dataset_new --results outputs/perception_benchmark/open_vocab_results_new
python -m unittest tests.test_open_vocabulary_benchmark tests.test_perception_benchmark -v
```

The completed run uses `open_vocab_dataset_v1` and `open_vocab_results_v1`.
The original six-goal viewpoint selection is unchanged for control; it is not
balanced over all 820 classes. Rare labels and native taxonomy noise limit
conclusions. No threshold tuning, fine-tuning, held-out novel-category test,
dynamic-people test, or closed-loop Success/SPL is included.
