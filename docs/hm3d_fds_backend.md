# Official FDS and native FireWorld in HM3D

For the newer opt-in transfer from the laboratory-calibrated FireWorld models,
see [FireWorld-NIST v1: three-way comparison and replay](hm3d_fireworld_nist.md).

The navigation code can now replay a gas field computed by the **official NIST FDS
6.11.2 Linux solver**, or by the project's native FireWorld propagation model.
Both use the same world coordinates, clock and downstream voxel sensors. This
is offline, one-way coupling: Habitat does not launch CFD every step, and moving
robots/doors do not alter the precomputed fire. Neither HM3D nor this comparison
provides measurements of a real fire in either building.

## Replay an existing scene

From the repository root, activate the project's Habitat/firenav environment.
This uses a traditional planner and does not call a VLM:

```bash
R=outputs/validation/hm3d_fds_backend_v2
python main.py --task_config person_objectnav_hm3d.yaml --nav_mode nearest --local_planner fmm \
    --fire_world 1 --fire_sim_backend fds --fire_backend_root "$R/timelines/fds" \
    --fire_backend_scene 4ok3usBNeis --fire_world_plan_id reference_burner_v1 \
    --fire_clock_mode step --fire_apply_to_obs 1 --use_thermal_perception 1 \
    --max_episodes 1 --save_intermediate_results 0
```

For the paired FireWorld run change **both** `--fire_sim_backend fireworld` and
`--fire_backend_root "$R/timelines/fireworld"`. To use historical native plans,
omit both options. Backend selection verifies scene/plan, backend tag and the
sensor's extinction scale before playback. Omitting the scene allows all
compatible baked scenes in the active episode dataset. A catalogue is separate
from the four historical fire-type/intensity templates: the reference burner is
not a kitchen/bedroom fire, and those plans are not automatically converted.
The pilot ends at 30 s; a longer episode reuses the last frame. Outside the crop
there is no simulated field: do not interpret that as evidence an area is safe.

## Bake a new matched experiment

Use a fresh output root. The solver and importer refuse to overwrite an existing
run/plan. The geometry builder needs local HM3D semantic geometry and a
`scenes/<id>/inventory.json`; for a new scan use the repository README §9.1
first. The default crop is centered on a real scanned floor; select another
with `--floor-instance`, check the recorded bounds, then use a separate output
root for that crop. This does not rewrite or redistribute HM3D.

```bash
python scripts/run_hm3d_fds_solver.py install
R=outputs/validation/my_hm3d_fire_run
for S in 4ok3usBNeis 5cdEh9F2hJL; do
    C="$R/cases/${S}_room"
    python scripts/prepare_hm3d_fds_case.py --scene "$S" --output-root "$R/cases" || break
    python scripts/run_hm3d_fds_solver.py run --deck "$C/case.fds" --out "$R/runs/${S}_room" --threads 2 || break
    python scripts/import_hm3d_fds_fields.py --manifest "$C/case.json" --run-dir "$R/runs/${S}_room" --out-root "$R/timelines/fds" || break
    python scripts/bake_hm3d_fireworld_reference.py --manifest "$C/case.json" --out-root "$R/timelines/fireworld" || break
done
python scripts/compare_hm3d_fire_backends.py --base "$R"
```

The install step verifies the official release SHA-256, installs inside the
project and does not require system installation. FDS solves on CPU/OpenMP;
Habitat and the existing Torch sensor can render on GPU. Provenance and FDS
termination status are in each `runs/<case>/run_manifest.json`. A completed run
is not evidence of adequate spatial resolution. See [NIST release downloads](https://pages.nist.gov/fds/downloads.html)
and [FDS technical documentation](https://pages.nist.gov/fds/manuals.html).

## What is and is not matched

| Input or output | Contract |
|---|---|
| Geometry | Same 6 × 6 × 3.5 m crop (6 × 3.5 × 6 in Habitat XYZ), 0.25 m gas grid, voxelized scan surfaces and burner pedestal in both solvers. All intersected scan surfaces are treated as inert. A scan shell is not a building-material survey. |
| Registration | FDS local (x,y,z) = (Habitat X − Xmin, Zmax − Z, Y − Ymin); cell-centred fields converted back to Habitat XYZ. Binary slice units, bounds, requested times, solid hash, deck hash, and independent FDS point devices are checked on import. |
| Source | Same four adjacent gas cells, face area 0.25 m², ambient 20 °C, shared *relative* prescribed source curve: up to full strength by 5 s, plateau to 20 s, off at 25 s. FDS: nominal 40 kW propane burner; native FireWorld: existing medium 750 °C source clamp, dimensionless smoke yield 0.4. Not identical heat release or soot mass. Neither reads the other solver's fields. |
| Transport | FDS: open outer faces except where covered by scanned solids, CFD boundary and wall treatment, no HVAC. Native FireWorld: existing voxel transport, cooling and smoke rules, **not** the same open-pressure boundary or wall heat-transfer law. No compartment calibration or coefficient fitting from these tests. |
| Stored fields | FDS physically dimensioned data are in `fds_physical.npz` (gas °C, soot extinction m⁻¹, HRRPUV kW/m³). The compact sensor timeline maps smoke to clip(K / 4, 0, 1) and flame to clip(HRRPUV / 1000, 0, 1). The flame channel is a display proxy, not a measured flame surface. FireWorld extinction is its sensor-equivalent K = 4 × native smoke, not a soot measurement. |
| Timing | Both start at t=0 and cover 30 s. FDS writes at the first solver time corresponding to each output; FireWorld is linearly interpolated to the actual 31 FDS times for scoring. Navigation uses its existing nearest-snapshot playback. |

## Pilot results

Source: [scene metrics](../outputs/validation/hm3d_fds_backend_v2/comparison/scene_metrics.csv),
[time series](../outputs/validation/hm3d_fds_backend_v2/comparison/probe_and_beam_timeseries.csv)
and [comparison figure](../outputs/validation/hm3d_fds_backend_v2/comparison/hm3d_backend_comparison.pdf).
Each line of sight is 2.5 m and entirely in gas. Beam transmission is
100 exp(−∫K dl); the path integral uses the trapezoidal rule between voxel
centres. Volume MAE weights each sampled gas cell and frame equally; it can
hide local plume errors. Report both the local and volume metrics.

| HM3D crop | Gas cells | Peak at fixed plume probe, FDS / FW (°C) | Minimum beam transmission, FDS / FW (%) | Gas temperature MAE (°C) | Beam transmission MAE (percentage points) |
|---|---:|---:|---:|---:|---:|
| 4ok3usBNeis | 5,621 | 57.41 / 166.04 | 71.87 / 43.90 | 4.13 | 22.12 |
| 5cdEh9F2hJL | 6,007 | 57.44 / 153.11 | 84.25 / 43.88 | 2.89 | 28.73 |

Both native runs gave greater peak temperature at this probe and stronger
maximum attenuation on this path than the base FDS runs. This is not an error
against experimental truth or evidence that one solver everywhere predicts
a hotter scene. Native duration was ~0.56 s per integration (excluding writes);
FDS took 22–23 s per case including executable startup, 2 threads per case
with the two FDS jobs run concurrently. These are pilot timings, not a controlled
speed benchmark.

The [real RGB-D camera check](../outputs/validation/hm3d_fds_backend_v2/sensor_qa.json)
uses the same fixed Habitat GPU view for both backends in each scene. At 0 s
both reproduce the clean image exactly. Of the clean depth endpoints inside the
two crops, all 12,288 and 10,335 land in occupied scan voxels. At 15 s mean
image transmittance (FDS / native) was 0.904 / 0.870 and 0.922 / 0.858. These
are rendered camera statistics, distinct from an integrated physical beam
or a gas-temperature probe; they are not real-camera validation.

We also ran the full `main.py` loop twice on the **same person episode** in
`4ok3usBNeis` (one robot, nearest/grid-FMM, oracle risk, fixed seed, four
actions, GPU voxel RGB/thermal). Both backends completed, emitted four risk
samples, kept a resume checkpoint and saved no images. See the [run record and
exact invocations](../outputs/validation/hm3d_fds_backend_v2/nav_check/completion.json).
The four-step check establishes wiring, not navigation success or safety.

### Mesh sensitivity matters

For the first scene we repeated FDS with only the mesh cell counts doubled
in each direction (same physical obstructions, source, device coordinates and
times). This is a resolution diagnostic, not a second FireWorld run:

| FDS, 4ok3usBNeis | 0.25 m | 0.125 m |
|---|---:|---:|
| Nominal characteristic fire diameter / cell width | 1.06 | 2.12 |
| Peak at plume device (°C) | 57.41 | 102.62 |
| Peak extinction at plume device (m⁻¹) | 0.170 | 0.338 |
| Realized total energy (kJ; 800 nominal) | 851.41 | 806.31 |

The original coarse cell centre falls on fine cell interfaces: the fine device
samples up to half a fine cell (0.0625 m) away along each axis. The strong
resolution dependence changes the interpretation of local peaks. Neither mesh
is demonstrated converged; **do not fit FireWorld to the coarse peak as if it
were a physical measurement**. See the [coarse/fine solver and device records](../outputs/validation/hm3d_fds_backend_v2/resolution_check/4ok3usBNeis_room/coarse_fine.csv).

```bash
# Use the fresh experiment root prepared above; run will not overwrite a solve.
python scripts/check_hm3d_fds_resolution.py run --experiment "$R" --case-id 4ok3usBNeis_room --threads 4
python scripts/check_hm3d_fds_resolution.py summarize --experiment "$R" --case-id 4ok3usBNeis_room
```

No combustible secondary target was specified. This experiment therefore
cannot evaluate secondary ignition, flame spread velocity, burned area or
which planner is safer. Use the separately measured NIST cases for experimental
validation. Before comparing navigation outcomes, extend the fire duration
and verify that matched robot trajectories actually intersect the simulated
region; before attributing a thermal discrepancy to FireWorld, investigate
grid sensitivity and independently match the absolute source terms.
