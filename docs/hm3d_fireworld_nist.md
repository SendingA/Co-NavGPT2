# FireWorld-NIST v1: transfer to HM3D

The optional `fireworld_nist` backend is a project model, **not NIST FDS**.
It transfers the previously selected **joint NRC 02/03 v4 heat** model and
**v3 smoke** model (FAA B707 two-layer calibration and plume-turnover rule).
It preserves the original FireWorld flame array and clock. The original
`fireworld` is still the default; `fds` still uses the official solver.
The historical NIST exporter, its heptane restriction, coefficients and
comparisons were not changed.

## What changed in HM3D

* Frozen: the four fitted heat parameters, smoke transport/exchange rule and
  the original physical kernels; [versioned release hashes](../configs/fire_world/nist_transfer_release_v1.json)
  are verified before baking. No HM3D FDS prediction, point measurement or
  realized HRR is a model input.
* Supplied by the common case instead of the calibration fires: the nominal
  40 kW source program (800 kJ total), 0.25 m² face (effective radius 0.282 m),
  radiative fraction 0.35, heat of combustion 46.4 MJ/kg and soot yield 0.015.
  The smoke model uses 8700 m²/kg as a soot optical assumption, not a measured
  HM3D material property. Native FireWorld instead uses its original medium
  source temperature and normalized ramp: improvements cannot be attributed
  solely to the fitted coefficients.
* Geometry: use the air component connected to the burner. For heat the
  unmodified equations see a bounding box (126 m³ in each crop); for smoke the
  free gas volumes are 83.84 and 91.53 m³, respectively. Connected openings on
  vertical crop faces are represented by one equivalent passive doorway. The
  top/bottom openings, path around furniture and CFD boundaries are not resolved.
  Disconnected gas is treated as ambient and clear. This is extrapolation to
  irregular open propane scenes, not an in-domain use of the NRC heptane model.
* Playback has the same physical temperature and normalized smoke interface as
  before. The extra physical archive retains uncapped optical extinction in m⁻¹.
  All material is inert apart from the prescribed fixture: unchanged native
  flames are not an independent fire-spread prediction.

## Held-fixed HM3D comparison

Same two 30 s HM3D crops, 31 snapshots per solver, identical registered probes
and 2.5 m gas-only beams; use actual FDS timestamps, not frame numbers.
Here FDS means the 0.25 m pilot. MAE is against that simulation, not ground truth.

| Scene | Peak plume °C (FDS / native / NIST-transfer) | Mean temperature MAE at 3 probes °C (native → transfer) | Minimum beam transmission % (FDS / native / transfer) | Beam curve MAE in pp (native → transfer) |
|---|---:|---:|---:|---:|
| 4ok3usBNeis | 57.41 / 166.04 / 76.05 | 31.44 → 12.64 | 71.87 / 43.90 / 99.63 | 22.12 → 17.31 |
| 5cdEh9F2hJL | 57.44 / 153.11 / 76.37 | 21.78 → 5.10 | 84.25 / 43.88 / 99.51 | 28.73 → 10.36 |

Across all gas cells the thermal MAE changed from 4.13 to 2.70 °C and 2.89 to
1.79 °C. Both optical time-series MAEs decreased, but the old **too-opaque**
signal became **too clear**. In the first crop the absolute minimum-transmission
error barely changed: 27.97 → 27.77 pp; its sign reversed. The two beams lie
1.19 and 1.17 m **below** the v3 smoke interface: they sample the lower layer
after the model's ceiling-transport delay. This identifies which part of the
model drives the beam readout, not which coefficient should be refitted.
The maximum raw extinction anywhere in either new run is below 0.08 m⁻¹
(display cap 4 m⁻¹), so clipping is not the cause of the nearly clear beams.

In the first scene the 0.125 m FDS plume device peaks at 102.62 °C rather than
57.41 °C. Native and transfer peak errors on its clock are 63.42 and 26.56 °C:
the improvement persists, but the transfer switches from overestimating the
coarse peak to underestimating the fine one. Fine-grid FDS peak extinction
at that device is 0.338 m⁻¹; the transfer predicts only 0.002 m⁻¹. These are
the same physical device coordinates, with a possible half-fine-cell sampling
offset on each axis. There is no mesh-convergence or real-world accuracy claim.

## Reproduce or select the version

Work from the repository root in the Habitat/firenav environment. The new
timeline can be used with an existing navigation command by adding
`--fire_world 1 --fire_sim_backend fireworld_nist --fire_backend_scene 4ok3usBNeis --fire_world_plan_id reference_burner_v1`.
The default NIST-transfer catalog points to the two baked scenes. To change it
use `--fire_backend_root`, pointed at the version-specific folder, not its
parent.

```bash
REF=outputs/validation/hm3d_fds_backend_v2
# Use a new directory: baking will not overwrite a completed version.
RUN=outputs/validation/my_hm3d_nist_transfer
for SCENE in 4ok3usBNeis 5cdEh9F2hJL; do
    python scripts/bake_hm3d_fireworld_nist.py \
        --manifest "$REF/cases/${SCENE}_room/case.json" \
        --native-root "$REF/timelines/fireworld" --out-root "$RUN/timelines/fireworld_nist" || break
done
python scripts/audit_hm3d_nist_release.py --reference "$REF" --target "$RUN" --replay
python scripts/compare_hm3d_fireworld_nist.py --reference-base "$REF" --transfer-base "$RUN"
```

The audit reproduced every physical and playback field with no FDS results
in the replay fixture, and verified that the native flames were byte-identical.
For actual outputs: [curves (PDF)](../outputs/validation/hm3d_fireworld_nist_v1/comparison/three_way_curves.pdf),
[all metrics](../outputs/validation/hm3d_fireworld_nist_v1/comparison/scene_metrics.csv),
[fine devices](../outputs/validation/hm3d_fireworld_nist_v1/comparison/fine_device_check.csv),
[release audit](../outputs/validation/hm3d_fireworld_nist_v1/release_audit.json),
[navigation smoke test](../outputs/validation/hm3d_fireworld_nist_v1/nav_check/completion.json).
The navigation check is a four-step, same-person-episode integration check;
it does not estimate navigation success or safety.
The [paired GPU camera check](../outputs/validation/hm3d_fireworld_nist_v1/sensor_qa.json)
also sees the weak smoke: at 15 s the transfer's image-mean transmission is about
99.98% for both fixed views, versus 90.43% and 92.18% for FDS. No claim of
real-camera accuracy follows from these synthetic views.

## Comparison movies

Open the [local video index](../outputs/validation/fire_comparison_videos_v1/index.html)
or extract the [offline video gallery ZIP with the kitchen replay](../paper_figures/fire_comparison_videos_v2.zip)
and open its `index.html`. The HM3D movies use the same real scan and virtual camera
for all three backends, plus common-scale temperature and extinction slices.
Both controlled cases' stored native flame arrays are zero; the transfer
preserves those arrays. No visible flames were painted into those views.

The NIST/NRC Test 03 and Test 01 movies compare **instrument observations** with the
archived FDS and selected FireWorld fields; neither is original NRC camera footage.
Separate NIST laboratory camera materials are identified by their own test and
source, not used as a substitute for a camera recording of either NRC case.

### July 2018 NIST kitchen: a same-experiment replay

The [kitchen comparison MP4](../outputs/validation/fire_comparison_videos_v1/nist_footage/nist_fcd_kitchen_2018_real_vs_fireworld.mp4)
preserves the 504 camera frames of the [original timelapse](../outputs/validation/fire_comparison_videos_v1/nist_footage/nist_fcd_kitchen_2018_real_timelapse.mp4).
Time matching uses the *printed experiment clock*: the movie speed is not
constant, particularly around the HRR peak. The right panel is a model section,
not a photograph, an RGB camera reconstruction or a matched flame outline.

The replay uses the frozen FireWorld-NIST thermal and smoke kernels, published
room/opening dimensions and **measured calorimeter HRR as input**, not as a
prediction target. Unknown mixed-fuel soot emission precludes an absolute
opacity claim, so the entire smoke field uses a single normalization. The
model does not resolve furniture combustion, the changing source position,
exterior burning, structural failure or suppression. The section stops at the
first recorded wall-panel collapse (63.32 min); the original footage continues.
Calibration-case/project name notwithstanding, this is a separate out-of-domain
kitchen experiment, not NRC Test 03. See the [NIST test record](https://www.nist.gov/el/fcd/kitchen-room-fire/kitchen-room-fire),
[NIST test report](https://doi.org/10.6028/NIST.TN.2038), [model inputs and assumptions](../outputs/validation/fire_comparison_videos_v1/kitchen_fireworld/physics_provenance.json),
and [physical-time and video checks](../outputs/validation/fire_comparison_videos_v1/kitchen_fireworld/physical_time_check.json).

The lower chart compares the mean of the top two thermocouples on each of two
trees with gas temperature sampled at the four corresponding model positions.
The clocks are matched by independent experimental events, **not** by aligning
the temperature peaks. In 3,800 one-second pairs (0–3,799 s), the mean absolute
difference is 91.7 °C. The measured peak is 1,152.3 °C at 2,097 s; the model's
is 1,299.5 °C at 2,072 s. The model therefore overshoots the peak even though
its signed average bias over this interval is negative. Camera-frame repeats
at the HRR peak do not increase that period's weight in the statistics.
