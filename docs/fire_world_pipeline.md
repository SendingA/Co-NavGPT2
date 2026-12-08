# FireWorld: A Benchmark for Multi-Robot Object-Goal Navigation under Dynamic Fire and Sensor Degradation

> This document is both an engineering reference for the `utils/fire_world`
> and `utils/fire_sensors` subsystems **and** a writing template for the
> benchmark paper. §0–§6 describe the implementation as it exists in the
> repository; §7 is a ready-to-adapt Methodology / Benchmark-Construction
> section; the appendices give a file map and a minimal reproduction recipe.
>
> All quantitative claims below were checked against the source. Where a
> value is a tunable default it is stated as such and the owning symbol is
> named, so the paper can cite the exact knob.
>
> The optional navigation-time risk layer (evaluator-only, privileged oracle,
> and sensed belief modes; hazard-aware frontier/FMM planning; CHE outputs) is
> documented separately in [`docs/risk_assessment.md`](risk_assessment.md).

---

## 0. Motivation and Contributions

Embodied navigation benchmarks (Habitat, HM3D, MP3D) assume a **static**
world observed through **clean** sensors. Real emergency-response and
search-and-rescue settings violate both assumptions simultaneously: the
environment changes over time (fire and smoke spread), and the sensor
stack degrades in a modality-dependent way (RGB is blinded by smoke,
depth/LiDAR lose returns, while thermal IR and mmWave radar remain
largely usable).

**FireWorld** augments Habitat–HM3D multi-robot ObjectGoal Navigation
with two additions:

1. a **deterministic, time-varying 3D fire/smoke/temperature field**
   grounded in HM3D semantic geometry (the *world model*), and
2. a **multi-modal sensor-degradation model** that renders how each
   robot perceives that field (the *observation model*).

The central design principle is that the world model and the observation
model are **fully decoupled and independently ablatable**:

| Layer | Responsibility | Code |
| --- | --- | --- |
| World model — `utils/fire_world` | 3D voxel fields (flame / smoke / temperature), propagation physics, fire-time clock, camera-pose conversion | `scene_scan.py`, `templates.py`, `planner.py`, `propagation.py`, `voxel_world.py`, `runtime.py`, `scene.py` |
| Observation model — `utils/fire_sensors` | volumetric camera, smoke-degraded depth, mmWave radar, 360° LiDAR, thermal IR, dashboard | `voxel_render.py`, `sensors/*`, `lidar_360.py`, `suite.py`, `config.py` |

**Claimed contributions (paper §1):**

- **C1 — A reproducible dynamic-hazard benchmark.** Every artefact is a
  deterministic function of its inputs and named by a semantic
  `scene_type_intensity_hash` `plan_id`; its final 12-hex hash is derived
  from the full planner inputs, so a run is bit-for-bit reproducible.
- **C2 — Semantically grounded fire.** Ignition sources, fuel loads, and
  smoke yields are derived from HM3D per-instance semantics, not painted
  by hand, so the hazard is spatially consistent with the scene.
- **C3 — A decoupled multi-modal degradation model.** RGB, depth, LiDAR,
  radar, and thermal are each degraded by a physically-motivated model
  keyed to the same underlying smoke field, enabling per-modality
  ablations (e.g. "does LWIR rescue detection in dense smoke?").
- **C4 — An explicit fire-to-agent time coupling.** The rate at which the
  fire evolves relative to agent actions is a first-class, reportable
  experimental axis.

### Pipeline at a glance

```
HM3D scene (semantic.glb + semantic.txt)
      │
      ▼
Stage 1  scene_scan ──────► scenes/<id>/inventory.json (schema v2)
      │                       + structural/{walls,floors,ceilings}.npy
      ▼
Stage 2  planner ─────────► scenes/<id>/plans/<plan_id>.json
      │
      ▼
Stage 3  propagation ─────► outputs/fire_world/<id>/<plan_id>/timeline.npz
      │                       + timeline_meta.json
      ▼
Stage 4  FireScene ───────► runtime world-model facade (timeline + clock + pose)
      │
      ▼
Stage 5  FireSensorSuite ─► per-step multi-modal observations
      │
      ▼
Stage 6  main.py / main_vec.py / scripts/keyboard_teleop_fire.py
         (navigation loop, obs integration, dashboard)
      │
      └── optional risk assessment (main.py only)
              ─► planner belief + independent GT metrics
```

Every stage writes a serialisable, cacheable, deterministic artefact.

---

## 1. Stage 1 — Scene scan: HM3D semantics → structured inventory

**Goal.** Parse a single HM3D scene's ~600 semantic instances (furniture,
walls, floors, doors, …) into a fire-simulation-ready description
(`inventory.json`, schema v2). Entry point: `utils/fire_world/scene_scan.py`.

**Technical points (all verified in code):**

1. **sRGB decoding of vertex colours.** HM3D `*.semantic.glb` encodes
   instance IDs in the per-vertex `COLOR_0` attribute (uint16, linear
   intensity). Recovering the 24-bit colour that matches `*.semantic.txt`
   requires passing the linear value through the IEC 61966-2-1 sRGB OETF;
   a naïve linear remap misses essentially every instance. Decoding lives
   in `utils/fire_world/hm3d_semantic.py`.
2. **Face-level instance aggregation.** HM3D mesh primitives are built for
   view-frustum culling, not per-instance grouping, so one primitive can
   contain many instance colours. We aggregate geometry at **face**
   granularity (`aggregate_instances`), not mesh granularity, and record
   each instance's AABB, centroid, vertex/face counts.
3. **Coordinate frame.** GLB is +Z-up, Habitat is +Y-up; AABBs are
   converted to the Habitat world frame during aggregation.
4. **Material assignment.** Each category is mapped to
   `(flammability, smoke_yield) ∈ [0,1]²` via `MATERIAL_TABLE` in
   `scene_scan.py` (e.g. `bed=(0.75,0.80)`, `curtain=(0.85,0.75)`,
   `stove=(0.85,0.70)`, `oven and stove=(0.85,0.70)`,
   `sink=(0.05,0.05)`). Every category named by a scenario template has
   an explicit table entry using the exact lowercase spelling from
   HM3D `semantic.txt`; detector-only aliases such as `tv_monitor` are
   not accepted. Categories in
   `STRUCTURAL_CATEGORIES` (wall/floor/ceiling/door/window/column/…) are
   forced to `(0,0)` and tagged `structural=True` so they can never be
   selected as ignition sources.
5. **Structural voxel rasterisation.** Wall / floor / ceiling AABBs are
   stamped into three `(Nx,Ny,Nz)` boolean masks at `voxel_m=0.10` (default)
   and saved as `.npy`. Because HM3D floor/ceiling instances have AABBs
   that span the full storey height, only the **bottom** `floor_slab_cells`
   (resp. top `ceiling_slab_cells`) voxels are stamped
   (`rasterise_structural_voxels`); stamping the raw AABB would fill the
   whole room volume and trap the fire. These masks act as zero-flux
   thermal boundaries and ceiling-jet surfaces in Stage 3.
6. **Floor clustering.** A 1-D chain-merge over instance y-extents
   (`cluster_floors`, gap threshold 1.5 m) groups instances into storeys,
   so the planner can restrict fire spread to a single floor.

**Output (`inventory.json`, schema v2):** `scene_id`, `world_aabb`,
`voxel_m`, `floors[]`, a full `instances[]` list (with `flammability`,
`smoke_yield`, `structural`, `is_goal`, `floor_id`), a legacy
`objects[]` alias (goal-flagged instances only, for backward compat), a
`semantic_summary` of per-region histograms, and `structural` voxel-path
pointers.

**Paper framing.** We recover **all** instance categories (not only the
ObjectGoal targets) and ground the world model in HM3D's semantic ground
truth, which is what makes the hazard spatially consistent (C2).

---

## 2. Stage 2 — Planner: (fire_type, intensity, seed) → reproducible plan

**Goal.** From the inventory, select only the objects ignited at `t=0`,
assign their source temperature and smoke yield, and emit the propagation
rule set. Later object ignition is an output of the solver. Code:
`utils/fire_world/templates.py` (scenario logic) and
`utils/fire_world/planner.py` (CLI + hashing).

**Deterministic identity.** A plan is named
`<scene_id>_<fire_type>_<intensity>_<12hex_hash>`. The final `plan_hash`
is a SHA1-truncated hash of the scene, fire type, intensity, seed, template
version, ignition-selection version, and optional explicit initial count.
The same inputs therefore always yield the same readable `plan_id`,
`plan_hash`, and ignitions (C1).

**Template-based source selection** (`TEMPLATES` in `templates.py`). Each
template samples multiple initial sources and ignites all of them at `t=0`.
The kitchen, bedroom and living-room templates use their declared
primary/fallback categories; `multi_origin` instead samples semantic areas
first and has no category whitelist. Template v12
does not choose secondary objects, future ignition times, parent-child links,
or routes. There is no arbitrary-object fallback: if a scene lacks the
required initial semantic objects, planning fails explicitly instead of
silently substituting an unrelated object.
`TEMPLATE_CATEGORY_GROUPS` is regression-checked against all 36 installed
HM3D `semantic.txt` files and `MATERIAL_TABLE`.

| Template | Initial semantic categories (fallback) | Initial placement policy |
| --- | --- | --- |
| `kitchen_grease_fire` | `stove`, `stovetop`, `oven and stove`, `oven`, `cooker` (→ exact kitchen appliances/hoods) | flammability-weighted exact count |
| `bedroom_textile` | `bed`, `bed small`, `bedframe`, `pillow`, `blanket`, `bed sheet` (→ exact bedroom textiles/furniture) | flammability-weighted exact count |
| `living_room_electric` | `tv`, `led tv`, `wall tv`, `monitor`, `computer`, tower/laptop variants (→ exact AV electronics) | flammability-weighted exact count |
| `multi_origin` | any non-structural inventory object with `flammability >= 0.4`; no category whitelist | randomly select 4–6 distinct `region_id` areas, then randomly select 1–2 distinct sources per area |

**Intensity presets** (`INTENSITIES`, three tiers):

| intensity | initial sources (min–max) | source_temp_c | fuel_kg | duration_s |
| --- | --- | --- | --- | --- |
| light | 2–2 | 550 | 2 | 300 |
| medium | 4–6 | 750 | 5 | 600 |
| severe | 7–10 | 950 | 10 | 900 |

Initial-only generation is the only planner mode. For the three
category-based templates, omitting `--num_ignitions` uses the intensity row
above. `multi_origin` instead produces 4–12 sources from its 4–6 area × 1–2
source policy; intensity still controls source temperature, fuel and duration.
Passing
`--num_ignitions N` overrides that range with an **exact initial-source
count**. The plan then contains exactly N distinct entries, all with
`ignite_time_s = 0` and `ignition_role = "initial"`. Which other furniture
objects ignite later is decided inside `FirePropagation.step` from fuel,
temperature, conduction and radiation.

An explicit request fails instead of silently reducing the scenario when
there are fewer than N initial candidates. For `multi_origin`, N must be
distributable over 4–6 eligible areas with 1–2 sources in each area (therefore
4–12 in principle).
All plans store the resolved count as `num_initial_ignitions` plus
`ignition_selection_mode` (`"initial_only"` or
`"area_stratified_initial_only"`) and
`ignition_selection_version`; an explicit override additionally stores
`num_initial_ignitions_requested` and participates in `plan_id`. Every plan
also records `default_initial_ignition_range`; multi-origin plans additionally
store `multi_origin_area_policy`, selected area IDs and per-area source counts.
`TEMPLATE_VERSION = 12` gives area-based plans new IDs, so their timelines
cannot be confused with category-pool plans. V12 keeps the bounded propagation
parameters and changes only initial-source selection and its metadata.

**Plan schema v5 (`plans/<plan_id>.json`).** Top level: semantic `plan_id`,
12-hex `plan_hash`, `scene_id`, `world_aabb`, `fire_type`, `intensity`,
`seed`, `template_version`,
`duration_s`, `num_initial_ignitions`, `default_initial_ignition_range`,
`ignition_selection_mode`, and
`ignition_selection_version`, plus
optional `num_initial_ignitions_requested`. Each `ignitions[i]`:
`object_id`, `category`, `position`,
`ignite_time_s`, `source_radius_m`, `source_temp_c`, `fuel_kg`,
`smoke_yield`, and `ignition_role = "initial"`. There are no secondary,
parent or delay fields. Plus a global
`propagation_rules` block
(`_default_propagation_rules`) whose defaults are:

- `flammable_threshold = 0.4`, `ignition_temp_c = 200` (lowered from the
  ~350 °C literature autoignition value so the discrete grid reaches it
  via radiative pre-heating; documented inline in `templates.py`),
- `spread_speed_m_per_s = 0.12` (light ×0.7, severe ×1.5),
  `spread_kernel = "laplacian"`,
- `ceiling_jet_speed_m_per_s = 0.30`, `buoyancy_v_m_per_s = 0.5`,
  `thermal_diffusivity = 0.05`, `ambient_temp_c = 25`,
- `radiative_gain_c = 200`, `radiative_radius_cells = 4` (severe gain 300;
  enough to bridge a short furniture gap without heating an entire room),
- `floor_thermal_attenuation = 0.20` (semi-transparent floors, NFPA 921
  §5.10 rationale), `flame_through_floors = 1`, floor-ignition and
  fuel-abundance knobs,
- floor flame uses `floor_fuel_value = 0.52`, a two-cell contact radius,
  heterogeneous seed intensity 0.10–0.58, and intensity-dependent bounded
  envelopes: light `0.0033 m/s minimum, 1.43 m`; medium
  `0.0044 m/s minimum, 2.20 m`; severe
  `0.0055 m/s minimum, 2.97 m`. `floor_spread_reach_fraction = 0.90`
  raises a source's constant effective speed only when the preset speed would
  fail to reach that radius within 90% of its remaining simulation duration.
- solver-driven object ignition uses a slightly wider dynamic local domain:
  light `0.00495 m/s, 1.188 m`; medium `0.0066 m/s, 1.35 m`; severe
  `0.00825 m/s, 1.512 m`. This domain masks reaction space but never names an
  object ID; actual ignition still requires the object's fuel voxel to cross
  `ignition_temp_c`.
- after that physical ignition, a deterministic six-connected front fills
  voxels carrying the same `object_id_field` value at light/medium/severe
  speeds `0.006/0.008/0.010 m/s`. The dynamic domain gates first ignition;
  after ignition the front may fill the lower part of that object's exact
  mask, but cannot cross into a neighbouring object's Bounding Box or ignite
  a new object outside the domain. To keep tall AABBs from carrying visible
  flame to their top, `object_bbox_max_vertical_spread_m` limits the fill
  above the object's lowest occupied voxel to `0.55/0.75/0.90 m` for
  light/medium/severe. Temperature and smoke transport remain unrestricted.
- `limit_flame_to_source_envelope = 1` clips synthetic floor and air flame
  to those growing XZ envelopes. Fuel-supported inventory object voxels are
  exempt, so furniture ignited by the solver remains visible outside an
  initial envelope. Temperature and smoke remain unconstrained.
- `max_flame_column_height_m = 0.20/0.30/0.35` for
  light/medium/severe is a metric hard cap on the visual plume. The actual
  number of layers is `min(flame_column_cells,
  floor(max_flame_column_height_m / voxel_m))`, so the cap cannot be exceeded
  at a different bake resolution. `object_flame_extra_height_cells = 0`
  removes the former resolution-dependent extra object layer.
- radial floor intensity follows
  `G_r(d,t)=exp(-d²/(2·(0.58·r(t))²))` inside the bounded source radius.
- `floor_min_visible_flame = 0.06` keeps the dim radial edge above the
  renderer threshold; no planner-authored directional link is added.

**Paper framing.** (a) deterministic hashing ⇒ full reproducibility;
(b) templates map onto recognisable real-world fire classes;
(c) `plan.json` is human-readable and hand-editable (a user can inject
an extra ignition), which supports controlled stress-test experiments.

---

## 3. Stage 3 — Propagation: 3D voxel reaction–diffusion–buoyancy solver

**Goal.** Integrate a plan forward for `duration_s` and emit a per-frame
`(flame, smoke, temperature)` voxel timeline. Code:
`utils/fire_world/propagation.py` (engine) and `voxel_world.py` (state).

**Scope statement (important for the paper).** This is a
**simulation-grade**, not research-grade CFD, solver. The goal is not to
predict a real fireground but to provide a *physically plausible,
smooth, deterministic, and cheap* space–time hazard that navigation
algorithms must contend with. The docstring in `propagation.py` states
this explicitly.

**Per-voxel state.** `fuel ∈ [0,1]` (dimensionless fuel-mass fraction,
rasterised from inventory flammability), `temp` (°C), `flame ∈ [0,1]`,
`smoke ∈ [0,1]`.

**Single step** (`FirePropagation.step`, default `dt = 0.5 s`). The
update is richer than a textbook reaction–diffusion; the actual ordered
stages are:

1. **Heat diffusion** — CFL-substepped 6-point Laplacian,
   `T ← T + α·Δt·∇²T`. Walls/ceilings are zero-flux; floors are
   *semi-transparent* (the Laplacian is attenuated by
   `floor_thermal_attenuation` across floor voxels rather than zeroed),
   giving slow inter-storey heat transfer.
2. **Smoke self-diffusion** — an independent smoke Laplacian with its own
   coefficient `smoke_diffusivity` and CFL factor `smoke_cfl`, so the
   plume actually fills the room instead of staying pinned to the hot mask.
3. **Vertical buoyancy** — the supra-ambient temperature field and the
   smoke field are advected upward by `frac = clip(v_buoy·dt/v, 0, 0.95)`;
   smoke uses a reduced fraction `smoke_buoy_fraction` (denser-than-air
   once cooled). Mass is reflected at the ceiling.
4. **Ceiling jet** — a 3×3 XZ box blur applied to the top voxel layers
   (`_ceiling_jet`), approximating horizontal advection under the ceiling.
5. **Reaction** — where `fuel > flammable_threshold` and `T > T_ignite`,
   fuel is consumed and flame/heat/smoke are produced. The local burn
   rate and flame cap are modulated by a **fuel-abundance** term (a
   box-blurred fuel neighbourhood), so a cushion-dense corner burns
   brighter than an isolated chair. Surface flame spread is a
   Laplacian (or Gaussian) operator masked by `𝟙(fuel>0 ∨ T>T_ignite)`.
6. **Continuous bounded floor ignition** — floor voxels can ignite by **direct flame
   contact** (a flame voxel within `floor_ignite_radius_cells`) or by
   **sustained heating** (`T > floor_ignite_temp_c`) only inside the union
   of source-centred envelopes. For source `i`, let
   `R_i = floor_max_spread_radius_m × floor_spread_scale_i` and
   `v_i = max(v_preset,
   (R_i-source_radius_i)/(floor_spread_reach_fraction ×
   (duration_s-ignite_time_i)))`. The front is then
   `r_i(t) = min(R_i, source_radius_i + v_i × source_age_i)`.
   On ignition floor voxels receive
   synthetic fuel `floor_fuel_value` and a per-voxel randomised seed
   flame. The larger light/medium/severe caps are 1.43/2.20/2.97 m; a
   constant per-source speed reaches each cap before the source's remaining
   duration expires. The hard radius still prevents recursive room-wide
   spread. With `limit_flame_to_source_envelope = 1`, synthetic floor/air flame
   outside the envelope is cleared after surface spread and flame-column
   projection. Fuel-supported object voxels inside the wider dynamic object
   domain are exempt, so a real object heated above the ignition threshold
   remains visibly burning. Smoke and temperature transport are intentionally
   not radius-limited.
   Within the radius, flame magnitude follows the radial Gaussian above, so
   the centre stays bright while the moving edge fades smoothly. No object or
   route is preselected as the destination of spread.
7. **Radiative pre-heating** — flame voxels heat fuel within
   `radiative_radius_cells` by `radiative_gain_c·dt·(blurred flame)`,
   bridging short air gaps while keeping pre-heating local.
8. **Decay + cooling** — flame relaxes once fuel is exhausted; smoke
   decays first-order at `smoke_decay_per_s` (default ≈ 860 s half-life);
   temperature relaxes exponentially toward ambient.
9. **Sustained sources** — each unexpired ignition pins its spherical
   neighbourhood to `≥ ambient + (T_src − ambient)·falloff` and injects
   smoke at a rate proportional to its `smoke_yield`. With
   `inextinguishable_sources = 1` (default) sources never expire. The visible
   fire stays local because of the source envelope, while the resulting smoke
   and temperature field may still affect the wider room.

A visualization-oriented **flame-column** cue has both a legacy cell-count
upper bound (two cells for light, three for medium/severe) and the v10 metric
caps `0.20/0.30/0.35 m`, with geometric decay of 0.45–0.55. At the default
0.15 m resolution this yields one/two/two vertical layers
(`0.15/0.30/0.30 m`). Unsupported column voxels are cleared before the next
physical solver step, so columns cannot stack toward the ceiling or amplify
radiation; they are regenerated from the current burning surface for each
saved frame. After projection, buoyancy-transported visible flame above the
same effective limit is clipped as well; heat and smoke are not
height-clipped.

**Output.** `timeline.npz` holds `flame / smoke / temp` as compressed
fp16 volumes plus `times` (fp32 seconds) and a `meta_json` unicode array;
a sibling `timeline_meta.json` sidecar carries the same metadata so the
loader can bypass numpy's pickle path across version boundaries. Default
propagation grid is `voxel_m = 0.15` (coarser than the 0.10 m inventory
grid, for speed). Metadata records both configured and effective flame-column
height as well as the object-BBox vertical limit, so baked assets remain
auditable.

**Paper framing.** Cite NIST FDS / OpenFOAM as the full-physics
reference and position this solver as the deliberately-simplified
reaction–diffusion + buoyancy + ceiling-jet approximation that produces
occupant-plausible plume evolution at a few tens of seconds of wall-clock
per 900 s scene. A log-time × room spread curve makes a good figure: it
shows the hazard reaches different rooms with a genuine time gradient.

---

### Optional: smoke calibrated for a single no-fan compartment

The default FireWorld model and existing timelines are unchanged. The optional
[fixed-smoke profile](../configs/fire_world/fixed_smoke_v1.json) replaces the
*smoke field only* inside an explicitly declared single room. Its source is a
prescribed time series in Test-03-equivalent MW. The field accumulates optical
burden per room volume, with passive loss and distance-dependent arrival; it
does not solve mechanical ventilation or recompute heat or flame. The vertical
profile is assumed, not validated at multiple heights. Do not treat a house
bounding box containing internal walls as a single unobstructed room.

To try it on a separate copy of one plan:

```bash
python scripts/export_fixed_room_timeline.py \
  --native <native-root>/<scene>/<plan>/timeline.npz \
  --room <room-definition.json> --out <new-root>/<scene>/<plan>
```

The room definition requires `mechanical_ventilation: "off"`, Y-up bounds
`[xmin,ymin,zmin,xmax,ymax,zmax]`, one `source_xyz_m`, a `source_schedule`
of `[seconds, equivalent_MW]`, and passive `door_area_m2`; field names are
documented in the [exporter](../scripts/export_fixed_room_timeline.py).
Pass `--air-mask` with a native-grid boolean array to exclude solid cells.
Select the new tree with `--fire_world_out_root` and the corresponding plan.
Keep the original root for baseline comparisons. Only the explicitly exported
plans exist under the new root.

**What was validated:** only NIST/NRC Test 03 was used to fit the three
coefficients. Four predictions (09 repeat, 14/15 source offsets, 02 closed
door/early cutoff) were frozen before accessing their measurements. These
experiments share a chamber and near-ceiling beam; none uses a fan. With cases
weighted equally, the first-300-s transmission MAE fell from 19.93 to 3.33
percentage points and the absolute onset error from 152.5 to 15 s. For
the closed-door case, whole-record MAE barely changed (16.33 to 15.95 pp).
A further FAA B707 cargo-hold experiment with different geometry, source
scale and fuel **did not transfer**: the calibrated field had 50.80–54.96 pp
MAE on three real beams. Do not generalize this profile to arbitrary fuels,
enclosures, multizone flows, sensor calibration or robot safety.

See the [NRC case metrics](../outputs/validation/fixed_smoke_v1/metrics.csv),
[full traces and scoring protocol](../outputs/validation/fixed_smoke_v1),
and [cargo-hold check](../outputs/validation/fixed_smoke_v1/deployment/faa_b707).
`python scripts/evaluate_fixed_room_smoke.py score` verifies the seal and
recomputes the NRC tables and figures. `predict` and `seal` are intentionally
separate and refuse to replace a sealed run.

#### Optional material source: FAA mixed-plastic fuel

Add `--fuel-profile configs/fire_world/fuel_faa_standard_resin_v1.json` to
the single-compartment exporter above to use this particular material;
omit the flag for the frozen generic model. Supply the physical heat release
rate (MW) or replace the room's `source_schedule` with
`mass_loss_schedule_kg_per_s` (pairs of seconds and kg/s). In the latter
case `P = mass_loss_rate × H` uses the same effective heat of combustion
as the optical source calculation. Only optical generation changes, not
heat, flame, smoke transport, passive exchange, or the sensor. This is an
explicit smoke overlay, not a change to all default navigation scenes.

The energy-normalized mode assumes the same visible extinction per kg of soot
and scales production per MW by `(Y/H)_fuel / (Y/H)_reference`. The heptane
reference is 0.0149 kg/kg and 45 MJ/kg ([NIST Table 3-3](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication1013-1.pdf#page=33)).
The FAA standard mixed-plastic fuel uses the [FDS validation authors' cone-derived
inputs](https://github.com/firemodels/fds/commit/72b2205068d989350eb95743070c583232fa6654):
0.126 kg/kg and 18.5 MJ/kg. These independent inputs give a **20.57×
generation factor**, not a multiplier on transmission. The predeclared
`--fuel-mode yield_only` sensitivity uses only the mass-yield ratio (8.46×).
The original [cargo experiments](https://doi.org/10.1016/j.firesaf.2008.01.003)
used different source positions in the same aircraft hold. The archived
CSV channels report percent transmission **per metre**, not total transmission
along the 3.16 m beam.

Paired validation on FAA Boeing 707 cargo Tests 2 and 3: all FireWorld arms
used the same prescribed mass-loss curve, peak 4.293 kW (18.5 MJ/kg), near-ceiling
beams and frozen NRC Test-03 transport. Three beams per experiment were scored
over 0–180 s on 181 one-second readings each. The scoring code, input decks,
predictions and material parameters were [sealed before outcome access](../outputs/validation/faa_fuel_ablation_v1/predictions_seal.json).
Previously examined Test 1 is diagnostic only. Archived FDS used its historical
0.125 kg/kg and 21 MJ/kg deck; compare it as context, not as a paired model
with identical heat input.

| Mean absolute error of transmission (percentage points) | Generic | Yield only | Material (Y/H) | Archived FDS |
|---|---:|---:|---:|---:|
| Test 2, corner | 46.66 | 35.37 | 21.50 | 9.11 |
| Test 3, attached | 51.05 | 39.50 | 25.29 | 7.61 |
| Mean, equal weight per held-out fire | 48.86 | 37.43 | 23.40 | 8.36 |

The primary error dropped by 52.1% relative to generic. The material model
still overestimated transmission by 23.28 pp on average. The generic model
never reached the sustained 90%/m obscuration threshold on any holdout beam;
material reached it on all six, but on average 23.5 s late. The observed
front-to-aft crossing gaps were 23 s and 21 s; the material model gave 5 s
and 4 s. Strengthening the source improves attenuation but does not reproduce
the spatial timing of the smoke. These measurements do not validate other
fuels, geometries, thermal fields, camera degradation or safe navigation.

See the [two-fire figure (PDF)](../outputs/validation/faa_fuel_ablation_v1/holdouts.pdf),
[per-beam scores](../outputs/validation/faa_fuel_ablation_v1/metrics.csv), and
[time-aligned raw-scale curves](../outputs/validation/faa_fuel_ablation_v1/aligned.csv).
Run `python scripts/score_faa_fuel_ablation.py` to verify the seal and
recompute from the pinned public reference files; this step needs network
access to verify source bytes. Do not regenerate a sealed prediction.

#### Optional FAA cargo two-zone smoke field (v2)

Use [cargo_layer_faa_v2.json](../configs/fire_world/cargo_layer_faa_v2.json)
explicitly for a single no-fan compartment. The v1 model, historical
scores and default navigation runs are not replaced. The
[spatial field](../utils/fire_world/cargo_layer_smoke.py) makes three changes:

1. Use geometric gas volume: the 122 side-wall blocks in the [FAA FDS input](https://github.com/firemodels/fds/blob/c444053894debec107e7078c6c90c70ffaaf030c/Validation/FAA_Cargo_Compartments/FDS_Input_Files/FAA_B707_Test_1.fds)
   reduce the rectangular bounding volume from 29.32 to 24.75 m³ (ignoring
   the 0.0002 m³ fuel pan). The gas volume is an input, not a fitted gain.
2. Supply optical cross section from mass loss as
   `Km × soot_yield × mass_loss_rate`, with a resin-specific 7400 m²/kg from
   [the original FAA modelling study, §6.3](https://doi.org/10.1016/j.firesaf.2008.01.003).
   Primary v1 and v2 use identical mass loss, heat and yield (18.5 MJ/kg and
   0.126 kg/kg). At peak the common thermal input is 4.293 kW.
3. Deposit the source into an upper reservoir, exchange with the lower
   reservoir, then sample after a plume-rise and horizontal travel delay.
   Fit **only** the Test 1 ceiling observations (three paths, 0–180 s):
   horizontal effective speed 0.131 m/s, exchange time 14.0 s, upper volume
   fraction 0.08. The latter hit its preset lower bound; it implies a fixed
   slab about 0.093 m thick, **not** a measured interface. Plume rise speed
   is an assumed 1 m/s; old background/passive loss and renderer settings are
   held fixed. The two reservoirs conserve optical burden apart from loss;
   the spatial delay reconstruction is not a conservative CFD flow solution.

| Tests 2/3, 0–180 s (equal weight per beam, then case) | v1 material | v2 | Archived FDS |
|---|---:|---:|---:|
| Ceiling transmission MAE vs experiment (pp) | 23.40 | 8.40 | 8.36 |
| Ceiling sustained 90%/m timing MAE (s; all 6 pairs) | 23.50 | 7.50 | 4.83 |
| Other heights, transmission MAE vs experiment (pp) | 13.01 | 13.95 | 4.24 |

The two ceiling sets were known from previous work, **not new blind fires**;
the other heights were not scored before the v2 prediction seal. Front-to-aft
ceiling delays are now 25/21 s versus the measured 23/21 s, although all six
absolute crossings are still 6–10 s late. Similar ceiling MAE against physical
measurements does not mean identical FDS/FireWorld traces (direct v2–FDS MAE
8.91 pp). A no-refit sensitivity using the historical FDS source inputs
(21 MJ/kg, yield 0.125, default 8700 m²/kg) gives ceiling MAE 9.74 pp vs
experiment, 7.87 pp vs FDS. Matching the reference numerically is not the
same objective as agreeing with physical data.

**Negative spatial transfer:** the other three paths are at 1.02/0.74/0.33 m,
below the fitted interface and at the same longitudinal station. On Test 2
the lowest path never met the measured threshold but v2 crossed at 103 s;
on Test 3 it crossed at 92 s instead of 174 s. Mean timing error for hits
(balanced by case) is 26.58 s for v2, with 5 hits and one false crossing;
FDS has 4 hits, one miss, and one correct non-crossing. A two-zone model with a
fixed interface does not resolve within-layer vertical gradients. The current
evidence supports a ceiling smoke benchmark, not full-height robot visibility,
temperature, multizone transport, safe navigation, or equivalence to FDS.

Two **no-refit** follow-ups separate physics from rendering:

- [Component ablation](../outputs/validation/faa_cargo_layer_v2/mechanisms.json):
  with the old transport, correcting only gas volume gives ceiling MAE 19.95 pp,
  correcting only mass extinction gives 10.19 pp, both together give 8.82 pp
  but still only 5/4 s front-to-aft lag. Switching to v2 gives 8.40 pp **and**
  25/21 s lag. This comparison identifies a joint transport effect, not the
  separate contribution of every fitted parameter.
- [Native voxel probe](../outputs/validation/faa_cargo_layer_v2/voxel_probe.json):
  on the same six ceiling paths with the grid anchored at the lower corner of
  the hold, native cell-centred float16 + trilinear sampling gives 8.15,
  12.46 and **35.22 pp** MAE at 2.5, 5 and 15 cm respectively (sustained
  timing errors 7.67, 16.67, 55.67 s). At 15 cm neither neighbour at a 1.30 m
  beam height samples the upper reservoir: 1.275 m is below the 1.278 m
  interface, 1.425 m is outside the 1.37 m ceiling. Grid origin and masks
  affect this result. Do not cite the continuous-field 8.40 pp for a coarse
  navigation run; fine grids here are a local-cargo diagnostic, not a
  recommendation to allocate a 2.5 cm grid for a whole house.

**Use on a matching native timeline.** The [Test 2 room JSON](../outputs/validation/faa_cargo_layer_v2/test2_room.json)
illustrates the **room** schema; do not reuse the B707 geometry or material
for an unrelated building. Supply an aligned bool air mask on a nonrectangular
native domain to protect solids. The output is a separate plan directory:

```bash
# Preflight geometry first; exits 2 with diagnostics for unresolved layers.
python scripts/check_cargo_layer_grid.py --room /path/to/room.json \
  --timeline-meta /path/to/native/timeline_meta.json --beam-y 1.30
# Replace 1.30 by the actual probe height in your world, or omit --beam-y.
python scripts/export_fixed_room_timeline.py --native /path/to/native/timeline.npz \
  --room /path/to/room.json --air-mask /path/to/aligned_air.npy \
  --profile configs/fire_world/cargo_layer_faa_v2.json --out /path/to/new/scene/plan
```

Replay without refitting to new measurements: `python scripts/fit_cargo_layer.py`
checks the Test 1 calibration, `python scripts/predict_cargo_layer.py verify`
regenerates and checks all sealed traces in memory, and
`python scripts/score_cargo_layer.py` re-scores against the local pinned
reference CSVs. See the [case/beam metrics](../outputs/validation/faa_cargo_layer_v2/metrics.csv),
[ceiling plots](../outputs/validation/faa_cargo_layer_v2/ceiling.pdf) and
[height plots](../outputs/validation/faa_cargo_layer_v2/heights.pdf).

#### Fourteen-case comparison against physical measurements

The [combined curve book](../outputs/validation/fireworld_multicase_v1/all_14_cases.pdf)
has a case summary followed by one page per physical test: six paths per
FAA B707 case and one path per NIST/NRC case. [Numerical case table](../outputs/validation/fireworld_multicase_v1/case_comparison.csv).
The reference is the **physical** optical measurement (NRC: an archived optical
transmission channel calculated from experimental smoke concentration). FDS is a
second predictor; all FDS curves here are **archived validation runs**, not
new solver runs. Metrics are absolute differences in percentage points of
transmission per metre. The atmospheric field, heat, robot-mounted RGB-D and
navigation safety are not measured by this comparison.

All fourteen cases were evaluated with the same FAA-trained v2 transport
parameters. In the NRC transfer, only enclosure, nozzle program, measured
material properties and optical path were changed. Fuel flow from the input
deck, *not observed HRR or smoke*, drives the predictions. Each NRC case has a
native 15 cm FP16 probe check alongside the primary continuous smoke field.
Closed-door FDS decks have pressure-driven leakage; v2 has no pressure solver
and uses zero gross doorway area. For NRC 17 the source report is inconsistent
about exact fuel composition: use the nominal toluene surrogate only as a
separate sensitivity. See [NIST SP 1013-1](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication1013-1.pdf).

| Evaluation subset (weight equally across tests) | FireWorld v2 full MAE | Archived FDS full MAE | Interpretation |
|---|---:|---:|---|
| FAA 2/3, all six paths | 11.17 | 6.30 | Retrospective; ceiling alone 8.40 / 8.36, other heights 13.95 / 4.24 |
| NRC 01/07/08/13/18, heptane | 33.31 | 29.62 | Five new physical trajectories, no refitting; 0–300 s MAE 16.15 / 20.28 |
| NRC 02/03/09/14/15, heptane | 24.94 | 20.72 | Previously evaluated in the older NRC-v1 study |
| NRC 17, nominal toluene surrogate | 11.83 | 17.37 | Separate, not evidence of general cross-fuel superiority |

On the five new heptane cases, full-window signed bias (model minus physical
measurement) is −32.66 pp for v2 and −29.58 pp for FDS: both tend to predict
too much attenuation. At the sustained 90%/m threshold, both detect five of
five observed crossings; mean absolute timing error is 88 s for v2 and
132 s for FDS. The five ranges are 0–900 or 0–1800 s, including the decay
phase, not necessarily the full duration of the experiment. The optical
acceptance rule is two consecutive 10 s readings; do not mix these times
with FAA's 5 s duration rule. One Test 01 example at t=1800 s:
experiment 73.9, v2 22.2, FDS 12.5%/m. The 15 cm and continuous group MAEs
round to the same value here, which does **not** undo the adverse coarse-grid
result in the much shallower B707.

The older, heptane-chamber-specific single-compartment v1 (trained on NRC 03)
is deliberately *not* substituted into that table. A [separate retrospective
comparison](../outputs/validation/fireworld_multicase_v1/nrc/heptane_v1_all.csv)
uses the original equivalent-MW source convention and native 15 cm beam:
on the same five cases its full MAE is 20.45 pp, early MAE 6.68 pp, and
sustained-90%/m timing MAE 80 s. This distinguishes domain calibration from
cross-compartment transfer; it does not isolate a physical mechanism or
justify selecting a model after seeing each test.

The new v2 traces and scoring code were [sealed](../outputs/validation/fireworld_multicase_v1/transfer/predictions_seal.json)
before downloading numeric outcomes for the six new NRC tests.
All eleven NRC experimental optical columns passed an [independent audit](../outputs/validation/fireworld_multicase_v1/transfer/measurement_qa.json)
for the NIST missing-channel sentinel, nontrivial clock/variation, consistency
with raw smoke concentration and score replication. To replay:

```bash
python scripts/report_fireworld_multicase.py
python scripts/report_nrc_multicase.py
python scripts/predict_nrc_v2_multicase.py verify
python scripts/score_nrc_v2_multicase.py
python scripts/audit_nrc_multicase_measurements.py
python scripts/report_nrc_v1_transfer_supplement.py
python scripts/assemble_fireworld_multicase.py
```

#### Optional plume-dependent exchange time (smoke refinement v3)

The [turnover rule](../configs/fire_world/plume_turnover_v1.json) changes
**one** v2 input: the time for the difference between the upper and lower
smoke concentrations to relax. In NRC 03, the original field was already too
opaque while the fire was burning (1,200 s: v2 11.3%/m, measured 36.5%/m),
yet was close at the last reading (1,800 s: both about 44.6%/m). This did
not support simply removing more smoke after the fire went out.

With source-to-ceiling height `H` and prescribed peak heat release rate
`Q`, the optional exchange time is
`tau_v2 × clip((H/H_ref)^(4/3) × (Q/Q_ref)^(-1/3), 0.25, 4)`.
The reference is the existing 4.293 kW FAA source with 1.35 m of clearance.
There is **no newly fitted coefficient**. The power and height exponents are
motivated by the plume velocity scaling in the [NIST CFAST technical
reference, §3.4](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.1889v1.pdf).
Treating the plume turnover time as an inter-zone smoke exchange time,
neglecting the virtual origin and using nominal total rather than convective
power are FireWorld approximations, **not the FDS solver**. The ratio bounds
are extrapolation guards, not measurements. This uses the full **prescribed**
fire program; it does not infer a future peak online. No change is made to
soot/optical generation, the room-average precursor, the camera observer,
heat/flame fields or the native defaults.

Retrospective paired comparison on the nine no-fan NRC heptane cases
**excluding 03**, equal weight per case:

| Metric | Frozen v2 | Turnover model | Archived FDS |
|---|---:|---:|---:|
| Full MAE vs physical transmission (pp) | 29.89 | 25.04 | 25.77 |
| Full MAE directly vs archived FDS (pp) | 9.00 | 6.57 | — |
| First 300 s MAE vs physical transmission (pp) | 15.62 | 9.58 | 19.94 |
| First 300 s MAE directly vs FDS (pp) | 10.82 | 14.09 | — |
| Full sustained 90%/m timing MAE (s, 9/9 observed crossings) | 60.00 | 62.22 | 93.33 |

The full MAEs against **both** targets fall on each of the nine cases; the
model nevertheless still predicts excessive attenuation (full mean signed
bias −24.03 pp). On tests 02, 09, 14 and 18 the threshold time error worsens
by 10 s. The separately reported NRC 17 nominal-toluene surrogate improves
against the physical measurement (11.83 to 11.46 pp) but moves farther from
FDS (11.85 to 12.46 pp). All 3,258 FAA continuous path/time values are
identical to v2 by construction, including the previously documented
weaknesses away from the ceiling. NRC 15 cm native sampling gives the same
nine-case new MAE (25.04 pp, rounded); this does not fix coarse B707 grids.
NRC-specific v1 remains better against the physical reference on these nine
heptane cases (14.81 pp), with a different source convention and an in-domain
calibration. Do not select a model after inspecting the target case or
describe these known cases as new blind experiments.

**To use it**, prepare an explicit profile for *your* single no-fan room,
material and prescribed source; then use that profile with the same room
and a new output path. Use a material-appropriate file with heat, soot yield
and visible mass extinction; without `--material` the existing FAA mixed
plastic is assumed. The [NRC 03 room example](../outputs/validation/plume_exchange_v3/example_nrc03_room.json)
plus [heptane material file](../configs/fire_world/material_nrc_heptane_v1.json)
give [this example profile](../outputs/validation/plume_exchange_v3/example_nrc03_profile.json)
with an exchange time of 6.79 s; it is not a universal profile.

```bash
python scripts/prepare_plume_exchange_profile.py --room room.json \
  --material configs/fire_world/material_nrc_heptane_v1.json --out new_profile.json
python scripts/export_fixed_room_timeline.py --native /path/to/native/timeline.npz \
  --room room.json --profile new_profile.json --out /path/to/new/scene/plan
```

For a nonrectangular room also pass its aligned `--air-mask` as for v2.
See the [curves](../outputs/validation/plume_exchange_v3/comparison.pdf),
[per-case/beam scores](../outputs/validation/plume_exchange_v3/metrics.csv),
[applied exchange times](../outputs/validation/plume_exchange_v3/applied_rules.json)
and [registered protocol](../outputs/validation/plume_exchange_v3/protocol.json).
Re-run `python scripts/predict_plume_exchange.py verify` to reproduce both
forward traces and verify the release seal; then
`python scripts/score_plume_exchange.py` rescoring requires no new simulation
or network download.

#### Three physical dimensions: matched NIST measurements, FireWorld and archived FDS

The [comparison PDF](../outputs/validation/fireworld_three_physics_v1/comparison.pdf)
and [metric table, including denominators](../outputs/validation/fireworld_three_physics_v1/overview.csv)
separate physical measurements from FDS predictions. [Observed and predicted levels](../outputs/validation/fireworld_three_physics_v1/physical_levels.csv)
are given in their original units. There is no combined physical-validity score, and
these retrospective tests do not establish validity in untested geometries or fires.

* **Smoke transport/obscuration, not camera validation.** Nine non-design, no-fan
  NIST/NRC heptane tests, one near-ceiling optical path per fire, 1,359 aligned
  observations. Transmission MAE vs experiment: opt-in FireWorld v3 25.04 pp and
  archived FDS 25.77 pp. Arrival MAE at sustained transmission at or below 90% per
  metre: 62.22 vs 93.33 s. Both tend to predict more smoke than observed. Distinguish
  false-clear time (1.65% vs 0% of 12,120 obscured beam-seconds) from false-obscured
  time (31.16% vs 65.94% of 1,380 clear beam-seconds). These cutoffs diagnose the
  signal; they are not human tenability limits. See [individual beams](../outputs/validation/fireworld_three_physics_v1/smoke/beam_metrics.csv).
* **Thermal transport.** The original native temperature field was replayed for
  NRC 02/03/14, separate from the v3 optics. The primary evaluation excludes
  mismatched coordinates and inoperative/intermittent instruments in
  [NIST SP 1013-1, Appendices D/E](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication1013-1.pdf).
  Across 176 probe-cases the case-weighted temperature-rise MAE was 109.02 vs
  19.52 °C. The models detected sustained +20 °C on 95 vs 176 of 176 observed
  positives. On the same 95 hits arrival MAE was 449.98 vs 23.63 s. For 18 matched
  top/bottom tree pairs, measured/FireWorld/FDS mean vertical temperature-rise
  difference was 134.03/8.74/147.70 °C. Native gas temperature is a proxy for a
  thermocouple, not a bead-response model or a heat-flux gauge. See
  [case scores](../outputs/validation/fireworld_three_physics_v1/heat/case_scores.csv)
  and [instrument audit](../outputs/validation/fireworld_three_physics_v1/heat/coverage.csv).
* **Material flame spread and secondary ignition.** For spread use front-position
  MAE in metres or arrival-time MAE at fixed positions; for ignition of a new
  target use hit/miss/false alarm/non-event counts and arrival MAE in common hits.
  Do not count a forced ignition or a gas-phase flame over a non-burning surface.
  [NIST TN 2235, Table 14 and §5.3](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2235.pdf#page=126)
  supports [six physical eave-rafter labels](../outputs/validation/fireworld_three_physics_v1/spread_event/nist_tn2235_observations.csv).
  The public structure-separation archive observes heat flux from prescribed gas
  burners, not those targets. FireWorld has no matched frozen target runs. The
  NIST PMMA R1 right panel has an approximate observed ignition time, but no matching
  pair of receiver forecasts; R4/R5/R6 have no tabulated material-front clock in the
  inspected CSVs. [PMMA evidence and archive details](../outputs/validation/fireworld_three_physics_v1/spread/pmma_summary.json).
  Zero triply matched cases means **not estimable**, not zero error. Use annotated
  time-stamped material-front positions and like-for-like predictive target cases
  before reporting error or accuracy for these endpoints.

To reproduce from the cached inputs (the temperature predictor verifies its
existing prediction seals by default), run:

```bash
python scripts/validate_multiphysics_heat.py
python scripts/score_multiphysics_heat.py
python scripts/validate_multiphysics_smoke.py
python scripts/validate_multiphysics_spread.py --offline
python scripts/summarize_three_physics.py
```

#### Opt-in v4 single-room heat and material surfaces

The [new comparison](../outputs/validation/fireworld_physics_v4/comparison.pdf)
separates measurements from FDS-conditioned tests and old HM3D render diagnostics.
This is a reduced-order, prescribed-source option, **not FDS LES**, not a
two-way combustion/flow solution and not a replacement of the default HM3D
pipeline. Keep old timelines and make v4 plans under a separate output root.

* The [heat model](../utils/fire_world/compartment_heat.py) balances sensible
  energy between two gas layers and lining masses, with plume transport and
  passive doorway exchange. The first NRC03-only profile lowered native MAE
  on open tests, but four additional [closed tests](../outputs/validation/fireworld_physics_v4/heat_transfer/case_scores.csv)
  confirmed it overpredicted heat. The opt-in export now uses one
  [joint profile](../configs/fire_world/compartment_heat_joint_v4.json) fitted
  to the physical NRC03 and NRC02 measurements only. Across seven non-fit
  tests (399 probe-case records), NRC03-only / joint / archived FDS
  temperature-rise MAE was **50.03 / 26.20 / 24.60 °C**. The joint profile
  trades some open-room accuracy (25.25 → 30.13 °C; original native 117.88,
  FDS 26.39) for better closed-room accuracy (68.62 → 23.25 °C; FDS
  23.26). This is retrospective, and some conditions are repeats. The
  [adoption rule](../outputs/validation/fireworld_physics_v4/heat_joint/decision.json)
  compares candidates; it is not a test of statistical equivalence with FDS.
* Keep the v3 smoke option in the recommended export: the candidate
  `--smoke door-v4` preserves soot balance but worsened the nine-fire
  transmission MAE from 25.04 to 25.68 pp (FDS 25.77). These are single-beam
  tests, not validation of camera images, toxicity or safe visibility.
* The [material model](../utils/fire_world/material_front.py) consumes a
  local thermal exposure history, transmits only through eligible neighboring
  material and exhausts a finite reservoir. Its separate surface channel never
  turns a hot-air voxel or a prescribed ignition into measured burned material.
  The supplied parameters are illustrative; the surface does **not** feed its
  heat back into the gas or change the renderer's native flame. The
  [50-point transect](../outputs/validation/fireworld_physics_v4/spread/conditional_summary.json)
  uses **FDS wall temperatures** (not independent gas predictions) and a
  thresholded FDS mass flux. The whole-line speed agrees much more closely than
  either half-line speed. It provides no measured area or 3-D volume.

**Deployable example.** From the repository root, use the existing
[120 s NRC03 native-grid example](../outputs/validation/fireworld_physics_v4/nrc03_joint_runtime/integration.json),
or build it in a *new* directory:

```bash
python scripts/demo_physics_v4_nrc03.py --out outputs/validation/my_nrc03_replay
# For another measured, rectangular no-fan room, specify your registered inputs.
python scripts/export_physics_v4_timeline.py --native PATH/TO/native/timeline.npz \
  --room room.json --air-mask room_air.npy --fuel configs/fire_world/material_nrc_heptane_v1.json \
  --out NEW_ROOT/SCENE/PLAN
```

The [example room JSON](../outputs/validation/fireworld_physics_v4/nrc03_joint_runtime/room.json)
uses world XYZ metres (Y vertical), ambient °C, physical HRR in MW, and the
floor-level opening's absolute vertical endpoints if it is open. An aligned
Boolean air mask selects this compartment. Do not substitute normalized
native flame strength for MW. The shipped NRC heat profile is for a heptane
spray fire; different fuels/geometries need independent inputs and validation.
The exporter writes native-schema `temp` and `smoke` in air cells, preserving
everything outside. Load with `FireWorld.load(scene, plan, NEW_ROOT)`.

To track an actual explicitly modelled **planar surface** add
`--material-faces faces.npy` and either `--forced-mask schedule.npy` or
`--no-forced-material`. Faces are signed integer native XYZ arrays: zero means
absent; every nonzero entry uses the same signed axis (+/-1 = X, 2 = Y, 3 = Z),
from a coplanar solid cell to its adjacent in-room air cell. The optional forcing
array is Boolean with the same time/XYZ grid as the native timeline. All
ever-prescribed cells are excluded from endogenous area and speed attribution
over the whole record. `SurfaceTimeline(plan_dir).areas_m2(t)` from
[surface_runtime](../utils/fire_world/surface_runtime.py) gives **active** and
**ever-active** area at the last stored frame; these two are not interchangeable.
If several fuels, normals, material thicknesses or complex surface meshes
matter, they are outside this planar implementation. Without --material-faces
there is no inferred solid ignition channel.

**Can extent/speed be measured directly?** Yes. Choose one physical observable
and a common frame/clock: for a material front use first crossing at defined
locations, directional segment length / elapsed time, and active or cumulative
area on the same surface. A video silhouette is projected area from one camera,
not a 3-D burned volume; compare renderings in that view under the same visibility
mask instead. Occupied gas volume requires a common 3-D observation operator.
Use `python scripts/compare_registered_front_masks.py reference.npz prediction.npz`
to score registered masks (format in [the tool](../scripts/compare_registered_front_masks.py)):
it reports IoU and physical area/volume error only on jointly known cells,
does not equate occlusion to a negative, and rejects incompatible registrations.
[Historical HM3D gas-envelope statistics](../outputs/validation/fireworld_physics_v4/gas_extent/sampled_gas_peaks.csv)
demonstrate threshold sensitivity; they contain no FDS or physical ground truth.
[Orloff's physical front speeds as reproduced in Fig. 29](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=916695#page=123)
are a concrete counterexample to the idea that spread speed is unmeasurable;
they are not measurements of the NRC room or the later parallel-panel experiment.

## 4. Stage 4 — FireScene: the runtime world-model facade

**Goal.** Wrap `timeline + clock + camera-pose conversion` into one
per-episode object so downstream sensors only need `query(t_sim)` and
`camera_pose(agent_state)`. Code: `utils/fire_world/scene.py`
(`FireScene`, `FireClock`) over `utils/fire_world/runtime.py`
(`FireWorld` data layer).

**Fire-time clock (`FireClock`).** Two modes are supported; the default
is **wallclock** (this changed from the older step-only design):

- **`mode="wallclock"` (default).** Fire time advances with real time,
  scaled by `speedup` (fire-seconds per real-second):
  `t_sim = base_t0 + (now − origin)·speedup`. The fire evolves
  continuously regardless of how fast the agent acts or how long an LLM
  call blocks; `pause()`/`resume()` bracket evaluation stalls, and
  `start()` (called once per episode reset in `main.py`) fixes the
  origin. Default `speedup = 1.0`.
- **`mode="step"` (legacy, for step-count-reproducible benchmarking).**
  `t_sim = ⌊N_step / s⌋·τ + base_t0`, with `s = steps_per_unit` (default
  5) and `τ = seconds_per_unit` (default 2.0). Independent of wall clock.

Beyond the last frame the timeline clamps to its burnt-out state
(`FireWorld.frame_index` clips into range).

**Pose conversion.** `habitat_agent_state_to_cam` turns the Habitat depth
sensor's `(position, quaternion)` into `(cam_pos_world, R_cam2world)`,
with `R` columns = camera right / up / −forward, exactly what the voxel
ray-marcher expects.

**Stale-cache guard.** `FireWorld.load` warns loudly if `plan.json` is
newer than `timeline.npz`, so hand-edited plans are not silently rendered
from an outdated field.

**Paper framing.** Decoupling *when the world evolves* from *when the
robot observes* makes the **fire-to-robot clock ratio** an explicit,
reportable ablation axis (C4). In wallclock mode the ratio is `speedup`;
in step mode it is `τ / s` seconds of fire per action.

---

## 5. Stage 5 — FireSensorSuite: the multi-modal observation model

`FireSensorSuite` (`utils/fire_sensors/suite.py`) observes a bound
`FireScene` from the agent's viewpoint and produces every modality. In
the primary runtime path (`main.py`), **RGB and Thermal are produced
exclusively by the voxel renderer** when a scene is bound; when no scene
is bound the suite returns a clean-RGB / ambient-thermal passthrough so
depth / radar / LiDAR remain usable. Depth, radar, and LiDAR model their
own smoke degradation from the shared `cfg.smoke` parameters.

### 5.1 Volumetric RGB — `VoxelSmokeSensor` / `voxel_render.py`

Per-pixel front-to-back emission–absorption ray-march. Each ray carries
**two** transmittance accumulators so flame radiance survives dense smoke,
plus separate smoke-scatter and flame-radiance buffers:

- **Scene channel** `T_scene = ∏ exp(−(σ_smoke,visible + σ_flame)·ds)`,
  used for the clean scene RGB and smoke scatter, with
  `σ_smoke = k_ext · smoke_voxel` (`smoke_k_ext`, default 4.0 /m).
- **Flame-local smoke displacement.** A strong flame removes up to `0.52`
  of the co-located smoke extinction and grey scatter. This models hot
  combustion gas displacing cooler soot and prevents orange flame structure
  from being flattened into one grey-white fog bank.
- **Flame channel** `T_flame = ∏ exp(−((1−p)·σ_smoke + σ_flame)·ds)`,
  where `p = flame_smoke_passthrough` (default 0.95) is the fraction of
  smoke extinction that flame self-emission ignores — consistent with
  the visible-band flame-through-smoke imagery in
  [Starr & Lattimer, 2014, Fig. 7].

Flame emission is coloured by a multi-stop LUT (deep red → orange →
yellow → chromatic yellow-white core) indexed by voxel flame intensity;
`flame_threshold = 0.04` lets trilinearly-interpolated edge voxels
participate. The default `flame_emission_gain = 3.2`,
`flame_k_ext = 0.50`, and peak-preserving highlight compression keep long
rays through a burning furniture Bounding Box below display-white without
discarding their red/orange colour ratios. A bounded `0.13` clean-surface
reveal then retains upholstery, wood grain and object edges behind the
translucent emissive volume.

High-quality mode combines 3-D turbulence with a surface-anchored noise
sample. The latter is shared along each ray, so flame bands and broken
edges survive integration instead of averaging back into a smooth blob.
The defaults are `flame_noise_strength = 0.75`,
`flame_edge_break = 1.05`, `flame_color_jitter = 0.32`, and a reduced
`flame_glow_gain = 0.18`. This detail is visualisation-only and does not
change flame voxels, temperature, thermal masks or risk maps. It remains
disabled under `--fire_fast 1`; use `--fire_fast 0` for teleoperation and
qualitative figures.

### 5.2 Smoke-degraded depth — `SmokeDepthSensor`

Following [Starr & Lattimer, 2014, Fig. 5], the clean metric depth is
degraded by: (i) range- and density-dependent Gaussian noise
`σ = σ_base + σ_range·d + σ_smoke·density·d`; (ii) cm-level quantisation;
(iii) density-proportional dropout (`p_drop ≤ dropout_max`); and (iv) a
visibility cutoff at Jin's law `V = 2.3 / k`, `k = density·k_max`, beyond
which pixels are clipped to the smoke layer. Parameters live in
`DepthDegradeConfig` / `SmokeConfig`.

### 5.3 mmWave radar — `RadarSensor`

A `range_bins × az_bins = 256 × 64` range–azimuth heatmap with
sinc-shaped azimuth sidelobes, thresholded (`threshold = 0.18`) to a
point cloud. In `mode="learned"` (default) it bypasses the raw heatmap
and emits a LiDAR-like 3D cloud with `learned_noise_m = 0.10` Gaussian
noise and 4× stride subsampling, tuned to roughly match RadarHD's
reported post-training median Hausdorff error. mmWave is treated as
nearly smoke-invariant. All shared navigation/teleoperation previews
carry physical axes: the BEV uses lateral `Y [m]` horizontally and
forward `X [m]` vertically, while the range–azimuth and range–elevation
plots use angle `[deg]` horizontally and range `[m]` vertically. These
axes decorate only the preview images; the raw heatmap and point-cloud
arrays consumed by navigation are unchanged.

### 5.4 360° LiDAR — `LidarSensor` / `lidar_360.py`

A true 360° cloud is stitched from **four yaw-rotated 90°-HFOV depth
sensors** (`lidar_depth_{front,left,back,right}`) injected into the
Habitat agent config at startup (`install_lidar_depth_sensors`). Pinhole
depth is chosen over an equirectangular sensor because its intrinsics
give a clean back-projection and it is supported by every habitat-sim
build. Smoke-aware noise and dropout mirror the depth sensor.

### 5.5 Thermal IR — voxel temperature channel

Thermal sensing is **surface-dominant**. The final 28% of each clean-depth
ray estimates the visible surface temperature; mean hot air along the
whole ray contributes only `thermal_air_coupling = 0.025`. The old
per-ray maximum was incorrect: one hot plume voxel could assign hundreds
of degrees to an otherwise ambient wall and turn a near-fire frame
uniformly yellow.

The physical `thermal_temperature` map is ambient plus this localized
surface/hot-air estimate, with visible flame raised toward 600 °C. RGB
luminance is never added to the Celsius values. For display only, cold
scene RGB is darkened to retain doors/furniture/room structure, while a
fixed logarithmic heat response progressively blends warm surfaces and
flames toward INFERNO (`thermal_color_blend`, default `0.85`). Fixed
temperature anchors replace frame-percentile auto-stretch, so a fire
cannot repaint the exposure of every ambient pixel. Projected humanoids
then receive a physical warm-body contribution and an explicit
high-contrast silhouette overlay. LWIR (7.5–14 µm) remains treated as
smoke-invariant.

### 5.6 Dashboard

`render_dashboard` composites eight panels (clean RGB, clean depth,
thermal, LiDAR BEV, smoky RGB, smoky depth, radar BEV, radar
range–azimuth) plus a radar range–elevation panel into one image, with
`step` and `t_sim` printed in the title for figure annotation.

---

## 6. Stage 6 — Robot integration and visualisation

`utils/fire_pipeline.step_fire_observation()` glues the suite into the
nav loop each frame:

1. read `obs['rgb'/'depth']` and convert to metric depth;
2. call `suite.process(rgb, depth, agent_state, robot_step)` to get the
   synthesised sensor dict;
3. `apply_clean_depth_and_thermal` writes the results back into `obs`:
   voxel/smoky RGB → `obs['rgb']`; clean or noisy depth → `obs['depth']`
   (governed by `--depth_use_clean`); thermal image + flame mask →
   `obs['thermal*']`.

| Entry point | Purpose |
| --- | --- |
| `main.py` / `main_vec.py` | FireWorld automated evaluation; complete dynamic risk assessment is currently wired only in `main.py` and `main_vec.py` rejects `--risk_enabled=1` |
| `scripts/keyboard_teleop_fire.py` | manual WASD driving with a first-person view + suite dashboard, for qualitative inspection |

---

## 7. Paper-ready method description (adapt directly)

> Drop this into §3 (Methodology) or §4 (Benchmark Construction). Align
> variable names and figure numbers to your paper.

### 7.1 Overview

We introduce **FireWorld**, a benchmark that augments Habitat–HM3D
ObjectGoal Navigation with a deterministic, time-varying 3D fire and
smoke field, paired with a multi-modal sensor-degradation model. The
benchmark is produced by a six-stage pipeline (Fig. X) that decouples a
*world model* of fire propagation from an *observation model* of sensor
degradation, so that each can be ablated independently. Every
intermediate artefact uses a semantic `scene_type_intensity_hash`
`plan_id`; the stable hash suffix makes complete experimental runs
bit-for-bit reproducible from the full planner inputs.

### 7.2 Scene parsing and material assignment

Given an HM3D scene we recover a *full* instance-level inventory by
walking each `*.semantic.glb` primitive, decoding its per-vertex linear
`COLOR_0` (uint16) through the IEC 61966-2-1 sRGB OETF, and matching the
resulting 24-bit colour to `*.semantic.txt` instance IDs. Because HM3D
primitives are grouped for view-frustum culling rather than by instance,
a single primitive routinely contains many instance colours; we therefore
aggregate at face granularity. Each instance is annotated with an
axis-aligned bounding box in Habitat world coordinates, a floor index
from 1-D clustering of instance y-extents (1.5 m gap threshold), and two
material parameters — *flammability* and *smoke yield* — from a
category-indexed table. Structural categories (walls, floors, ceilings,
doors, windows, columns) are tagged separately and rasterised into a
0.10 m voxel mask used as zero-flux boundaries by the solver; floor and
ceiling instances are stamped as thin slabs rather than full-height AABBs.

### 7.3 Plan generation

A *plan* selects ignitions and propagation rules from the inventory under
a `(fire_type, intensity, seed)` triple. We expose four template
generators (kitchen-grease, bedroom-textile, living-room-electric,
multi-origin) that select only the initial ignition objects at `t=0`.
Single-type templates use flammability-weighted sampling within their
declared categories; multi-origin randomly selects 4–6 semantic regions and
then 1–2 flammable non-structural objects in each selected region, without a
category whitelist. Three intensity presets (light / medium / severe) set the source
temperature (550 / 750 / 950 °C), the per-ignition fuel mass
(2 / 5 / 10 kg), and the simulated duration (300 / 600 / 900 s). The
output `plan.json` records each initial object's world position, source
radius, source temperature and smoke yield together with the global
propagation rule set. Later object ignition is an emergent solver result, not
a plan entry. Each plan is content-addressed by a SHA1-truncated hash.

### 7.4 Voxel propagation

Each plan is integrated forward by a custom 3D voxel solver whose per-voxel
state is `(fuel, temperature, flame, smoke)`. One `dt = 0.5 s` step
applies, in order: CFL-substepped Laplacian heat diffusion with
semi-transparent floors and zero-flux walls/ceilings; independent smoke
self-diffusion; buoyancy-driven vertical advection of supra-ambient
temperature and smoke; a ceiling-jet box blur under the ceiling; a
reaction step in which voxels above the fuel and ignition-temperature
thresholds consume fuel and emit flame, heat, and smoke, with the burn
rate modulated by local fuel abundance and surface spread modelled as a
masked Laplacian; floor ignition by flame contact or sustained heating;
radiative pre-heating that couples nearby fuel across air gaps; flame and
smoke decay with exponential cooling toward ambient; and a sustained-source
term that pins each active ignition's neighbourhood and injects smoke at a
rate set by its yield. The solver runs at `voxel = 0.15 m` and writes a
compressed `timeline.npz` of fp16 `(flame, smoke, temperature)` volumes
with fire-time stamps; a 900 s scene bakes in a few tens of seconds.

### 7.5 World–observation decoupling at runtime

At evaluation time we do *not* re-run the solver. A `FireScene` object
loads the cached timeline and exposes two operators:
`query(t_sim) → (flame, smoke, temperature)` and
`camera_pose(state) → (position, rotation)`. Fire time is advanced by a
`FireClock`. In the default *wallclock* mode fire time flows with real
time scaled by a `speedup` factor (fire-seconds per real-second), so the
hazard evolves continuously irrespective of agent or planner latency; a
*step* mode maps `t_sim = ⌊N_step / s⌋·τ` for step-count-reproducible
runs. This makes the fire-to-agent time coupling a first-class,
reportable experimental axis.

### 7.6 Sensor model

Every modality is produced by a `FireSensorSuite` that observes the
FireScene from the agent's viewpoint:

* **Volumetric RGB.** A ray-march compositor overlays the flame / smoke
  field on the clean scene RGB. To preserve flame radiance through dense
  smoke it maintains two transmittance accumulators — a scene channel
  `T_scene = ∏ exp(−(σ_smoke + σ_flame)·ds)` and a flame channel
  `T_flame = ∏ exp(−((1−p)·σ_smoke + σ_flame)·ds)` with `p = 0.95` — the
  passthrough coefficient being consistent with visible-band imagery in
  [Starr & Lattimer, 2014, Fig. 7]. Flame is coloured by a multi-stop LUT.
* **Smoke-degraded depth.** Following [Starr & Lattimer, 2014, Fig. 5],
  depth is degraded by range- and density-dependent Gaussian noise,
  cm-level quantisation, density-proportional dropout, and a visibility
  cutoff at Jin's law `V = 2.3 / k`.
* **Thermal IR.** Visible/near-surface voxel temperature dominates each
  clean-depth ray; line-of-sight hot air has weak coupling, preventing a
  single plume voxel from saturating a background wall. Cold structure is
  dark RGB context and localized heat uses a fixed logarithmic
  grayscale/INFERNO response. LWIR (7.5–14 µm) is treated as
  smoke-invariant.
* **mmWave radar / LiDAR.** A 256×64 range–azimuth heatmap with
  sinc-shaped sidelobes, optionally converted to a 3D point cloud
  matching RadarHD's reported error; LiDAR stitches four yaw-rotated
  depth sensors into a 360° cloud with smoke-aware noise and dropout.

An eight-panel dashboard composites all modalities for offline
inspection.

### 7.7 Determinism, reproducibility, and configurability

Every artefact is deterministic given its inputs: `inventory.json` is a
function of HM3D content; `plan.json` of `(fire_type, intensity, seed)`;
`timeline.npz` of `(plan, voxel_m, dt)`; and per-step observations of
`(timeline, agent_state, step_index)` in step mode. Hand-edited plans are
supported, and a stale-cache detector warns when the propagation step must
be re-run. The pipeline is configured through CLI flags in
`arguments.py`, grouped into fire-world selection (`--fire_world`,
`--fire_world_plan_id`), fire-time coupling (`--fire_clock_mode`,
`--fire_speedup`, `--fire_steps_per_unit`, `--fire_seconds_per_unit`),
volumetric rendering (`--fire_world_n_steps`, `--fire_world_render_scale`,
`--fire_world_smoke_k_ext`, `--fire_fast`, `--fire_flame_noise`), and
perception (`--depth_use_clean`, `--use_thermal_perception`,
`--smoke_density`).

### 7.8 Suggested ablations (paper §5)

| Axis | Lever | Measures |
| --- | --- | --- |
| Fire-to-agent time coupling | `--fire_speedup` (wallclock) or `--fire_steps_per_unit`/`--fire_seconds_per_unit` (step) | how aggressively the fire grows relative to the agent's action rate |
| Depth path | `--depth_use_clean` 0/1 | navigation cost added by smoke-degraded depth |
| Thermal perception | `--use_thermal_perception` 0/1 | whether LWIR rescues fire detection in dense smoke |
| Smoke density | `--smoke_density` | sensitivity of each modality to optical thickness |
| Flame radiance model | `flame_smoke_passthrough` (0–1, `VoxelSmokeConfig`) | detection sensitivity to the physically-grounded flame-through-smoke model |
| Render fidelity | `--fire_fast` 0/1, `--fire_world_n_steps` | whether ray-march fidelity affects the agent (vs. render cost only) |

---

## Appendix A — File map

| Path | Role |
| --- | --- |
| `utils/fire_world/scene_scan.py` | Stage 1: build `inventory.json` + structural voxels |
| `utils/fire_world/hm3d_semantic.py` | Stage 1: sRGB OETF + GLB parsing helpers |
| `utils/fire_world/templates.py` | Stage 2: ignition templates + intensity presets + default rules |
| `utils/fire_world/planner.py` | Stage 2: CLI + semantic `plan_id` generation |
| `utils/fire_world/plan_ids.py` | Canonical `scene_type_intensity_hash` naming |
| `scripts/migrate_fire_plan_ids.py` | Dry-run/apply migration for legacy 12-hex IDs |
| `utils/fire_world/propagation.py` | Stage 3: voxel solver |
| `utils/fire_world/voxel_world.py` | Stage 3: `VoxelWorld` state container |
| `utils/fire_world/runtime.py` | Stage 4: `FireWorld` timeline loader (+ stale-cache warning) |
| `utils/fire_world/scene.py` | Stage 4: `FireScene` + `FireClock` |
| `utils/fire_sensors/voxel_render.py` | Stage 5: ray-march + flame LUT + dual-transmittance |
| `utils/fire_sensors/sensors/voxel_smoke.py` | Stage 5: voxel RGB/Thermal sensor |
| `utils/fire_sensors/sensors/{depth_smoke,radar,lidar}.py` | Stage 5: per-modality degradation |
| `utils/fire_sensors/lidar_360.py` | Stage 5: 4-sensor 360° LiDAR injection |
| `utils/fire_sensors/config.py` | Stage 5: all sensor knobs (`FireSensorConfig` + nested) |
| `utils/fire_sensors/suite.py` | Stage 5: `FireSensorSuite` orchestration |
| `utils/fire_pipeline.py` | Stage 6: `step_fire_observation` glue |
| `main.py` / `main_vec.py` | Stage 6 FireWorld evaluation; risk runtime only in `main.py` |
| `scripts/keyboard_teleop_fire.py` | Stage 6: manual driving + dashboard |
| `arguments.py` | all CLI flags |
| `docs/main_usage.md` | flag + keyboard reference |

## Appendix B — Minimal reproduction of a new plan

```bash
# 1) Build the inventory (once per scene)
python -m utils.fire_world.scene_scan --scene Nfvxx8J5NCo

# 2) Auto-generate a plan (or hand-write plans/<id>.json)
python -m utils.fire_world.planner \
    --scene Nfvxx8J5NCo \
    --fire_type multi_origin --intensity medium --seed 42

# This selects 4-6 areas and 1-2 initial sources per area. The planner does
# not select later objects; propagation decides those from heat/fuel fields.
# The planner prints the plan_id. Inspect without writing:
python -m utils.fire_world.planner \
    --scene Nfvxx8J5NCo \
    --fire_type multi_origin --intensity medium --seed 42 --print_only

# 3) Run propagation with the plan_id printed by step 2
# (the current template-v12 seed-42 ID is shown below)
python -m utils.fire_world.propagation \
    --scene Nfvxx8J5NCo --plan_id Nfvxx8J5NCo_multi_origin_medium_24e63421b9fa \
    --voxel_m 0.15

# 4) Automated evaluation (wallclock clock, real-time fire)
python main.py --num_agents 2 --nav_mode co_ut \
    --fire_world 1 --fire_world_plan_id Nfvxx8J5NCo_multi_origin_medium_24e63421b9fa \
    --fire_clock_mode wallclock --fire_speedup 1.0 \
    --depth_use_clean 1

# 4') Or drive manually to inspect the field (step clock for reproducibility)
python scripts/keyboard_teleop_fire.py \
    --task-config configs/multi_objectnav_hm3d.yaml \
    --scene-id Nfvxx8J5NCo --plan-id Nfvxx8J5NCo_multi_origin_medium_24e63421b9fa \
    --clock-mode step --steps-per-unit 1 --seconds-per-unit 5.0 \
    --depth_use_clean 1 --show-dashboard 1
```

## Appendix C — Preparing complete FireWorld asset matrices

To regenerate only the lightweight plan JSON matrix from existing inventories,
without starting propagation, run:

```bash
python scripts/regenerate_fire_plans.py \
    --scenes-root scenes \
    --fire-types all --intensities all --seeds 42
```

Plans remain under `scenes/<scene>/plans/`. The reproducibility manifest and
source-count histogram are written under
`outputs/fire_plan_regeneration/runs/<run_id>/`. Semantic shortages are
recorded as `skipped_infeasible`; unrelated objects are never substituted.
These plans require a separate propagation bake before runtime use.

To reduce historical duplicates to one active plan per existing
`(scene, template, intensity)` group, first inspect the read-only dry run and
then apply the recoverable move:

```bash
python scripts/prune_fire_plans.py --run-id unique_templates_v12
python scripts/prune_fire_plans.py --run-id unique_templates_v12 --apply
```

Non-standard plans such as `route_contrast` are protected. Superseded plan
JSONs, matching timelines, original asset indexes and a restore manifest are
stored under `outputs/fire_plan_pruning_backup/<run_id>/`; nothing is
permanently deleted by this command.

`scripts/prepare_fire_world_scene.py` runs scene scan, deterministic planning,
propagation, timeline validation and checksumming as one resumable command.
By default it prepares all four templates at all three intensities:

```bash
python scripts/prepare_fire_world_scene.py \
    --scene Nfvxx8J5NCo \
    --fire-types all --intensities all --seeds 42
```

Use comma-separated selectors to prepare a subset. `--dry-run` performs
semantic planning and size estimation without writing; the default resume
mode validates an existing timeline header, times and metadata before
skipping it. `--force` explicitly rebakes valid assets.

The dataset coordinator uses the same runner and canonical runtime paths:

```bash
# Read-only task and storage preflight
python scripts/prepare_fire_world_dataset.py \
    --dataset-root data/scene_datasets/hm3d_v0.2 --splits val \
    --fire-types all --intensities all --seeds 42 \
    --jobs 1 --dry-run

# Production run; automatically resumes validated assets
python scripts/prepare_fire_world_dataset.py \
    --dataset-root data/scene_datasets/hm3d_v0.2 --splits val \
    --fire-types all --intensities all --seeds 42 \
    --jobs 2
```

Only folders containing matching `basis.glb`, `semantic.glb` and
`semantic.txt` files are executable. Incomplete dataset folders and
template/category shortages are recorded as explicit skip statuses rather
than silently substituted. Before propagation, the coordinator computes an
uncompressed upper bound for every missing timeline, checks free disk, and
caps requested workers using the largest estimated process memory.

Canonical assets remain:

```text
scenes/<scene>/inventory.json
scenes/<scene>/structural/{walls,floors,ceilings}.npy
scenes/<scene>/plans/<plan_id>.json
outputs/fire_world/<scene>/<plan_id>/timeline.npz
outputs/fire_world/<scene>/<plan_id>/timeline_meta.json
```

Operational records are stored separately:

```text
outputs/fire_world/<scene>/asset_index.json
outputs/fire_world/runs/<run_id>/run_config.json
outputs/fire_world/runs/<run_id>/preflight.json
outputs/fire_world/runs/<run_id>/resource_plan.json
outputs/fire_world/runs/<run_id>/manifest.jsonl
outputs/fire_world/runs/<run_id>/summary.json
outputs/fire_world/runs/<run_id>/logs/<scene>/<scenario>.log
```

New timelines are baked under `outputs/fire_world/.staging/`, validated, and
then atomically installed. A replaced directory is retained under
`.replaced/`; lock files under `.locks/` prevent duplicate concurrent work.
