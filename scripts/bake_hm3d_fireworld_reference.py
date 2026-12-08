"""Bake the native HM3D FireWorld counterpart to a controlled FDS case."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.fire_world.propagation import FirePropagation
from utils.fire_world.templates import INTENSITIES, _default_propagation_rules
from utils.fire_world.voxel_world import VoxelWorld


def bake(manifest, out_root, dt=.1):
    case = json.loads(manifest.read_text())
    grid, src = case["grid"], case["source"]
    solid_path = manifest.with_name("solid.npy")
    if hashlib.sha256(solid_path.read_bytes()).hexdigest() != case["solid_sha256"]:
        raise ValueError("obstruction file differs from registered case")
    solid = np.load(solid_path, allow_pickle=False)
    shape = tuple(grid["shape_xyz"])
    if solid.shape != shape or solid.dtype != bool:
        raise ValueError("solid mask does not match declared XYZ grid")
    voxel = float(grid["voxel_m"])
    amb, stop, interval = (float(case[k]) for k in ("ambient_c", "duration_s", "output_interval_s"))
    if not (0 < dt <= interval and stop > 0 and voxel > 0):
        raise ValueError("invalid grid/time configuration")
    ramp = np.asarray(src["schedule_kw"], dtype=float)
    if (ramp.ndim != 2 or ramp.shape[1] != 2 or not np.isfinite(ramp).all() or
            not np.all(np.diff(ramp[:, 0]) > 0) or ramp[0, 0] != 0 or
            ramp[:, 1].min() < 0 or ramp[:, 1].max() <= 0):
        raise ValueError("expected increasing (seconds, nonnegative kW) pairs starting at t=0")
    src_idx = np.asarray(src["gas_indices_xyz"], dtype=int)
    if (src_idx.ndim != 2 or src_idx.shape[1] != 3 or (src_idx < 0).any()
            or (src_idx >= shape).any() or solid[tuple(src_idx.T)].any()):
        raise ValueError("source must occupy gas cells inside this case")
    zeros = lambda: np.zeros(shape, dtype=np.float32)
    w = VoxelWorld(np.array(grid["origin_world_m"], float), voxel, shape, zeros(),
                   np.full(shape, amb, np.float32), zeros(), zeros(), ambient_c=amb, walls=solid)
    rules = _default_propagation_rules("medium")
    rules.update(ambient_temp_c=amb, floor_fuel_value=0., inextinguishable_sources=0)
    sim = FirePropagation(w, rules, seed=0, duration_s=stop)
    lo, hi = src_idx.min(axis=0), src_idx.max(axis=0) + 1
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    footprint = np.zeros(tuple(hi-lo), np.float32)
    footprint[tuple((src_idx-lo).T)] = 1.
    profile = np.zeros_like(footprint)
    temp_c = float(INTENSITIES["medium"].source_temp_c)
    sim.add_source(sl, profile, temp_c, stop+dt, 0., smoke_yield=.4,
                   position=np.array(src["position_world_m"]), floor_spread_scale=0.)
    times = np.r_[np.arange(0, stop-1e-8, interval), stop]
    fields = {k: np.empty((len(times), *shape), np.float32) for k in ("temp","smoke","flame")}
    t = 0.
    begun = time.monotonic()
    for i, end in enumerate(times):
        while end-t > 1e-8:
            h = min(dt, end-t)
            t += h
            profile[:] = footprint * (np.interp(t, ramp[:,0], ramp[:,1]) / ramp[:,1].max())
            sim.step(h, t_now=t)
        for k, result in fields.items():
            result[i] = np.where(solid, amb if k == "temp" else 0., getattr(w, k))
    elapsed = time.monotonic()-begun
    meta = dict(backend="fireworld", plan_id=case["plan_id"], scene_id=case["scene_id"],
                shape=shape, origin=w.origin.tolist(), voxel_m=voxel, ambient_c=amb,
                solver="native FirePropagation.step", propagation_rules=rules, seed=0, dt_s=dt,
                wall_time_solver_s=elapsed, smoke_k_ext_per_m=4., source_temp_c=temp_c,
                source_yield_native=.4, case_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                solid_sha256=hashlib.sha256(solid_path.read_bytes()).hexdigest(),
                source_mapping="same face-adjacent cells and normalized prescribed HRR ramp; "
                "medium native temperature clamp and dimensionless smoke source, NOT energy/soot-mass matched")
    folder = out_root / case["scene_id"] / case["plan_id"]
    folder.mkdir(parents=True, exist_ok=True)
    if any((folder/file).exists() for file in ("fireworld_physical.npz","timeline_meta.json","timeline.npz")):
        raise FileExistsError(f"refusing to replace existing experiment at {folder}")
    np.savez_compressed(folder/"fireworld_physical.npz", temperature_c=fields["temp"],
                        extinction_per_m=4.*fields["smoke"], times=times, solid=solid)
    (folder/"timeline_meta.json").write_text(json.dumps(meta, indent=2)+"\n")
    np.savez_compressed(folder/"timeline.npz", times=times.astype("f4"),
                        **{k:v.astype("f2") for k,v in fields.items()})
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--dt", type=float, default=.1)
    a = p.parse_args()
    print(bake(a.manifest, a.out_root, a.dt))
