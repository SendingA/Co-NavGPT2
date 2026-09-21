# Staged semantic navigation experiment

This protocol starts with conversation-assisted, offline visual review. It
requires no OpenAI API calls. The conversation assistant can inspect map images
and record frontier assignments, but its responses are not independent, blinded
API samples. Chat response time is not a VLM inference benchmark.

## Sequence

| Stage | Change | Fixed controls | Evidence |
| --- | --- | --- | --- |
| 1 (completed pilot) | Retain or remove texture | One observation trace, detector outputs, geometry, class outlines, legend, frontiers, prompt, image size/count | Paired artifact invariants and qualitative assistant decisions |
| 2a (current) | Add explicit class text only | Stage-1 semantic representation and the same frozen observations | Category-reference ambiguity |
| 2b | Add stable instance IDs only | The selected class-label setting, frozen observations and fixed instance associations | Object-reference ambiguity |
| 3 | Replace repeated maps with one map marking all frontiers | Semantics, candidate set and prompt task | Encoded bytes, image count; actual tokens/latency only with a measured backend |
| 4 | Change update/call frequency | A selected representation and fixed navigation tasks | Calls, bandwidth, full-episode navigation metrics |
| 5 | Evaluate privacy and robustness | Matched task conditions and declared threat model | Authorized identity/OCR/linkage attacks; segmentation failures |

Do not combine these changes in one treatment. A representation that loses
navigation-critical information should be diagnosed before testing compression
or call-frequency policies. Increasing sample size is separate from introducing
a new algorithmic variable.

## Stage 1

The capture script runs ordinary two-agent `co_ut + FMM` navigation with seed 1,
one explicitly selected HM3D ObjectNav episode, the existing seven-class
YOLO-World vocabulary and MobileSAM weights, and the normal 640x480 cameras.
The stage-one run stops after 31 steps and captures at steps 0, 10, 20 and 30
when non-empty frontier candidates exist. Early task termination may produce
fewer pairs. These are installation/pilot observations, not a full benchmark.

Both variants are built from the SAME retained point clouds. Detection runs
once per agent observation. The capture observer copies and recolors those
points, without another detector call or geometry sampling. Point positions,
obstacles, explored cells and z-buffer winners must match exactly at every
step. Predicted mask IDs are sampled by projecting retained voxel points back
into the current frame; this is an approximation at mask boundaries, not
perfect 3-D object fusion.

The texture treatment retains the RGB map. The semantic treatment uses a fixed
class palette; all unlabeled observed geometry becomes neutral gray and
unobserved space stays black. BOTH views have identical semantic category
outlines, legend, obstacle outlines, robot markers and frontier labels, so
explicit class information is not introduced only in the texture-free arm.
The intervention is the map fill. No per-object text labels or instance IDs are
added in this stage. The seven-class vocabulary is intentionally not expanded.

The same geometry-derived crop and 720x540 canvas are used within each pair.
One image per candidate is retained in both conditions. `review_sheet.png`
assembles those files for convenient conversation review; it is not an API
payload or evidence of token reduction. The prompt and candidate information
are identical. Diagnostic first-person RGB images, ground-truth goal positions
and future frames are excluded from reviewer inputs.

```bash
python scripts/capture_semantic_ablation.py \
  --source-shard data/datasets/objectnav_hm3d_v2/val/content/svBbv1Pavdk.json.gz \
  --episode-id 4 --category chair --steps 31 --capture-every 10 \
  --output outputs/semantic_ablation/stage1_new
```

The output path must not already exist. Outputs include the frozen dataset,
source/weight hashes, the collection trace, paired arrays, candidate images,
shared prompts and invariant checks. `manifest.json` identifies actual snapshots
and `collector_metrics`; those metrics belong to the co_ut collector, not to
the assistant's suggested decisions. No API chat module is loaded.

## Stage 2a

Reuse the semantic candidate PNGs and prompt from `stage1_v2` byte-for-byte as
the no-text baseline. Add spatial class words to copies for the text condition.
The existing legend, frontier/robot IDs, crop, dimensions and image count remain
fixed. This measures the addition of spatial text to a color map that already
has a text legend; it does not compare with an entirely text-free input.

Text anchors come from current-frame predicted category components with at
least 25 map cells. These components are rendering regions, not object instances.
Use 13-pixel text with a white stroke, identical placement across all candidates
at a snapshot, and avoid robot markers, frontier IDs and other labels. Small or
crowded components keep their original pixels and may lack spatial text. Record
all eligible skipped regions. No new detections, vocabulary expansion, instance
association, navigation rollout or API calls occur.

```bash
python scripts/build_semantic_text_ablation.py \
  --source outputs/semantic_ablation/stage1_v2 \
  --output outputs/semantic_ablation/stage2a_new
python scripts/validate_semantic_text_ablation.py \
  --output outputs/semantic_ablation/stage2a_new
python -m unittest tests.test_semantic_text_ablation tests.test_semantic_ablation -v
```

The output path must be new. Saved text-support masks let validation prove
that pixels outside the text overlays did not change. The no-text decisions
are reused from the previous semantic review, with their original provenance;
they are not new independent samples. Review the new text maps in the same
conversation and record any changed choices and remaining ambiguity. Display
labels do not repair incorrect detector predictions or establish object counts.

## Review records and limits

For each input set record its snapshot, treatment, input file hashes, robot to
frontier assignment, brief observable evidence, and uncertainty. Validate that
the assignment references actual candidate IDs. Mark the reviewer as the
conversation assistant and the comparison as qualitative/non-blinded; exposure
to another treatment or earlier conversation context can influence a decision.
The completed `stage1_v2` review had prior collector diagnostics and multiple
timepoints in conversation context. It is not a ground-truth-blind or causal
comparison of decision quality, even though those diagnostics are excluded from
the exported reviewer input files.

Do not claim improvement in Success/SPL, privacy attack resistance, token usage,
model latency or reasoning accuracy from the first-stage review. Choices are
not executed and no optimal-frontier label is supplied. Encoded file sizes can
be compared directly but are not model token counts. A live file-based planner
bridge and replayed/closed-loop trials are a separate later experiment.

The raw capture and frozen evaluation dataset are local research artifacts.
They may contain appearance data and scene/goal metadata, and are not a
privacy-preserving release. Only the semantic reviewer input is texture-free;
layout and object-category information still remain.
