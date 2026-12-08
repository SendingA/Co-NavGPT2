"""Import cell-centred, full-domain FDS 6.x structured slices from one uniform mesh.

FDS Source/read.f90 (READ_SLCF) prepends a lower cell index on every
non-degenerate axis. Source/dump.f90 writes 4-byte Fortran records and
X-fastest fields. For a complete mesh, interior cell indices are 1..N.
This reader intentionally rejects node-centred, planar and multi-mesh data.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


# VoxelSmokeConfig.smoke_k_ext, the default camera suite multiplier, in 1/m.
# Kept independent from the graphics stack; a unit test guards the correspondence.
DEFAULT_K_EXT = 4.0
DEFAULT_HRR_CAP = 1000.0  # kW/m³; rendering choice, not an ignition threshold
FIELDS = {
    "TEMPERATURE": ("temperature_c", "C", "temp"),
    # FDS resolves QUANTITY='EXTINCTION COEFFICIENT' to the soot species
    # and emits this species-qualified label in both .smv and .sf.
    "SOOT EXTINCTION COEFFICIENT": ("extinction_per_m", "1/m", "smoke"),
    "HRRPUV": ("hrrpuv_kw_m3", "kW/m3", "flame"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[\w.-]+", value) or value in {".", ".."}:
        raise ValueError(f"Expected local filename or identifier: {value!r}")
    return value


def to_world(fds_cells):
    """FDS x=+Habitat x, y=-Habitat z, z=+Habitat y; indices refer to centres."""
    if fds_cells.ndim != 3:
        raise ValueError("Expected a 3-D cell array")
    return fds_cells[:, ::-1, :].transpose(0, 2, 1)


def read_smv(path, ijk, bounds):
    lines = [s.strip() for s in path.read_text().splitlines()]

    def unique(token):
        matches = [i for i, line in enumerate(lines) if line.split()[:1] == [token]]
        if len(matches) != 1:
            raise ValueError(f"Expected single {token} in {path}")
        return matches[0] + 1

    grid = tuple(map(int, lines[unique("GRID")].split()[:3]))
    if grid != tuple(ijk):
        raise ValueError(f"SMV mesh {grid} != registered FDS mesh {ijk}")
    pdim = np.array(lines[unique("PDIM")].split()[:6], dtype=float)
    if not np.allclose(pdim, bounds, atol=7e-6, rtol=0):
        raise ValueError("SMV physical bounds disagree with registration")
    for i, token in enumerate(("TRNX", "TRNY", "TRNZ")):
        j = unique(token)
        if int(lines[j]) != 0:
            raise ValueError("Grid transforms/stretching not supported")
        pairs = np.array([s.split() for s in lines[j+1:j+2+ijk[i]]], dtype=float)
        expected = np.linspace(bounds[2*i], bounds[2*i+1], ijk[i]+1)
        if (pairs.shape != (ijk[i]+1, 2) or not np.array_equal(pairs[:, 0], np.arange(ijk[i]+1))
                or not np.allclose(pairs[:, 1], expected, rtol=0, atol=7e-6)):
            raise ValueError(f"Nonuniform or unregistered {token} coordinates")

    slices = {}
    for i, line in enumerate(lines):
        parts = line.split()
        if not parts or parts[0] not in {"SLCC", "SLCF", "SLCT"}:
            continue
        name, quantity, short, units = lines[i+1:i+5]
        if quantity not in FIELDS:
            continue
        if parts[:2] != ["SLCC", "1"] or quantity in slices or units != FIELDS[quantity][1]:
            raise ValueError(f"Expected one cell-centred {quantity} with units {FIELDS[quantity][1]}")
        slices[quantity] = (path.parent / _name(name), short)
    if slices.keys() != FIELDS.keys():
        raise ValueError(f"Missing full-domain SLCC quantities; found {list(slices)}")
    return slices


def _record(f, endian, n):
    expected = struct.pack(endian + "i", n)
    if f.read(4) != expected:
        raise ValueError(f"Invalid or truncated Fortran record in {f.name}; expected {n} bytes")
    data = f.read(n)
    if len(data) != n or f.read(4) != expected:
        raise ValueError(f"Truncated or corrupt Fortran record in {f.name}")
    return data


def _npy_member(archive, name, array):
    with archive.open(name + ".npy", "w", force_zip64=True) as f:
        np.lib.format.write_array(f, np.asarray(array), allow_pickle=False)


def _start_frames(stream, shape):
    np.lib.format.write_array_header_2_0(stream, {
        "descr": "<f4", "fortran_order": False, "shape": tuple(shape),
    })


def _write_slice(path, quantity, short, ijk, solid, physical, timeline, ambient, k_cap, q_cap, probes):
    key, units, vis = FIELDS[quantity]
    fds_shape = tuple(i + 1 for i in ijk)
    field_bytes = math.prod(fds_shape) * 4
    clipped = 0
    with path.open("rb") as f:
        head = f.read(4)
        if head not in {struct.pack("<i", 30), struct.pack(">i", 30)}:
            raise ValueError(f"Not a supported uncompressed FDS .sf file: {path}")
        endian = "<" if head == struct.pack("<i", 30) else ">"
        f.seek(0)
        labels = tuple(_record(f, endian, 30).decode("ascii").strip() for _ in range(3))
        if labels != (quantity, short, units):
            raise ValueError(f"Slice header labels/units {labels} disagree with SMV: {path}")
        extents = struct.unpack(endian+"6i", _record(f, endian, 24))
        if extents != (0, ijk[0], 0, ijk[1], 0, ijk[2]):
            raise ValueError(f"Expected full mesh including lower ghost bands; found {extents}")
        frame_size = 12 + 8 + field_bytes
        n, rem = divmod(path.stat().st_size - f.tell(), frame_size)
        if rem or n < 2:
            raise ValueError(f"Truncated, empty or single-frame slice: {path}")
        times = np.empty(n, "f4")
        sampled = {ident: np.empty(n, "f4") for ident in probes}
        with physical.open(key+".npy", "w", force_zip64=True) as raw, timeline.open(vis+".npy", "w", force_zip64=True) as rendered:
            for out in (raw, rendered):
                _start_frames(out, (n, *solid.shape))
            for i in range(n):
                times[i], = struct.unpack(endian+"f", _record(f, endian, 4))
                data = np.frombuffer(_record(f, endian, field_bytes), dtype=endian+"f4").reshape(fds_shape, order="F")
                cells = to_world(data[1:, 1:, 1:])
                if not np.isfinite(cells).all():
                    raise ValueError(f"Non-finite {quantity} at frame {i}")
                for ident, cell in probes.items():
                    sampled[ident][i] = cells[cell]
                raw.write(np.ascontiguousarray(cells, dtype="<f4").tobytes())
                if vis == "temp":
                    image = np.where(solid, ambient, cells)
                else:
                    cap = k_cap if vis == "smoke" else q_cap
                    clipped += np.count_nonzero((cells > cap) & ~solid)
                    image = np.where(solid, 0., np.clip(cells / cap, 0., 1.))
                rendered.write(np.ascontiguousarray(image, dtype="<f4").tobytes())
            if not np.isfinite(times).all() or times[0] != 0 or np.any(np.diff(times) <= 0):
                raise ValueError(f"Non-finite, non-zero-start or non-increasing slice clock: {path}")
    return times, int(clipped), sampled


def _check_probes(path, times, measurements):
    """Independent point devices use instantaneous values at registered cell centres."""
    with path.open(newline="") as f:
        records = csv.reader(f)
        units = [s.strip() for s in next(records)]
        names = [s.strip() for s in next(records)]
        data = np.array(list(records), dtype=np.float64)
    if (units[0] != "s" or names[0] != "Time" or len(set(names)) != len(names)
            or data.ndim != 2 or data.shape[1] != len(names) or len(units) != len(names)
            or not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0)):
        raise ValueError("Invalid independent FDS point-device CSV")
    dt = data[:, 0]
    right = np.clip(np.searchsorted(dt, times), 0, len(dt)-1)
    left = np.maximum(right-1, 0)
    nearest = np.where(abs(times-dt[left]) < abs(times-dt[right]), left, right)
    if not np.allclose(times, dt[nearest], atol=2e-6, rtol=2e-7):
        raise ValueError("Independent devices and volumetric fields did not sample the same times")
    result = {}
    for name, (unit, values) in measurements.items():
        if name not in names or units[names.index(name)] != unit:
            raise ValueError(f"Missing device or incompatible units: {name}")
        ref = data[nearest, names.index(name)]
        if not np.allclose(ref, values, rtol=1e-6, atol=1e-9):
            raise ValueError(f"Independent device {name} disagrees with registered volume; check axes/centres and TIME_AVERAGED=F")
        peak = int(np.argmax(ref))
        result[name] = {"units": unit, "max_abs_diff": float(abs(values-ref).max()),
                        "device_peak": float(ref[peak]), "slice_at_device_peak": float(values[peak]),
                        "device_peak_time_s": float(times[peak])}
    return result


def import_case(manifest, run_dir, out_root, k_cap=DEFAULT_K_EXT, q_cap=DEFAULT_HRR_CAP):
    """Bind registration to an actual successful run. Publish into a NEW plan directory."""
    manifest, run, out_root = (Path(p).resolve() for p in (manifest, run_dir, out_root))
    case = json.loads(manifest.read_text())
    scene, plan, chid = map(_name, (case["scene_id"], case["plan_id"], case["chid"]))
    dest = out_root / scene / plan
    if dest.exists():
        raise FileExistsError(f"Will not overwrite an existing timeline directory: {dest}")
    solver = json.loads((run/"run_manifest.json").read_text())
    deck = manifest.parent / _name(case["deck_file"])
    if (solver["status"] != "completed" or solver["chid"] != chid
            or sha256(run/(chid+".fds")) != solver["deck_sha256"]
            or sha256(deck) != solver["deck_sha256"] or case["deck_sha256"] != solver["deck_sha256"]):
        raise ValueError("Expected completed FDS run with matching CHID and immutable input deck")
    if not re.search(r"(?m)^\s*STOP: FDS completed successfully\s*\(CHID:\s*"+re.escape(chid)+r"\s*\)\s*$",
                     (run/(chid+".out")).read_text(errors="replace")):
        raise ValueError("No FDS successful completion marker for requested CHID")
    grid = case["grid"]
    if (grid["fds_local_from_world"] != "(X-Xmin, Zmax-Z, Y-Ymin)"
            or grid["solid_axes"] != "world_xyz_y_up"):
        raise ValueError("Unsupported coordinate registration (expected right-handed world X,-Z,Y to FDS)")
    shape, ijk = tuple(grid["shape_xyz"]), tuple(grid["fds_ijk"])
    pitch, origin, bounds = float(grid["voxel_m"]), np.asarray(grid["origin_world_m"], float), np.asarray(grid["fds_bounds_m"], float)
    ambient, t_end, interval = map(float, (case["ambient_c"], case["t_end_s"], case["output_interval_s"]))
    if (len(shape) != 3 or any(type(n) is not int or n < 2 for n in shape)
            or ijk != (shape[0], shape[2], shape[1]) or origin.shape != (3,) or not np.isfinite(origin).all()
            or not all(math.isfinite(x) and x > 0 for x in [pitch, t_end, interval, k_cap, q_cap])
            or not math.isfinite(ambient) or bounds.shape != (6,)
            or not np.allclose(bounds, [0, ijk[0]*pitch, 0, ijk[1]*pitch, 0, ijk[2]*pitch], rtol=0, atol=1e-6)):
        raise ValueError("Invalid registered uniform grid, times, ambient or render scales")
    solid_path = manifest.parent / _name(case["solid_file"])
    if sha256(solid_path) != case["solid_sha256"]:
        raise ValueError("Geometry mask hash does not match the registered case")
    solid = np.load(solid_path, allow_pickle=False)
    if solid.dtype != np.bool_ or solid.shape != shape or solid.all():
        raise ValueError("Expected native world XYZ boolean solid mask with gas cells")
    probes = {}
    for p in case.get("probes", []):
        name, idx = _name(p["id"]), tuple(p["index_xyz"])
        if (len(idx) != 3 or any(type(i) is not int or not 0 <= i < n for i,n in zip(idx, shape))
                or solid[idx] or name in probes
                or not np.allclose(p["world_xyz_m"], origin+(np.array(idx)+.5)*pitch, atol=1e-6, rtol=0)):
            raise ValueError(f"Invalid registered gas-cell device: {name}")
        probes[name] = idx

    smv = run/(chid+".smv")
    slices = read_smv(smv, ijk, bounds)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fds-import-", dir=dest.parent) as scratch:
        stage = Path(scratch) / "new"
        stage.mkdir()
        with ZipFile(stage/"fds_physical.npz", "w", compression=ZIP_DEFLATED, compresslevel=3) as phys, \
                ZipFile(stage/"timeline.npz", "w", compression=ZIP_DEFLATED, compresslevel=3) as timeline:
            times = None
            clipped, slice_hash, point_series = {}, {}, {}
            for quantity, (path, short) in slices.items():
                clock, clipped[quantity], sampled = _write_slice(
                    path, quantity, short, ijk, solid, phys, timeline, ambient, k_cap, q_cap, probes)
                _, unit, vis = FIELDS[quantity]
                suffix = {"temp":"T", "smoke":"K", "flame":"Q"}[vis]
                point_series.update({f"{name}_{suffix}": (unit, vals) for name, vals in sampled.items()})
                if times is not None and not np.array_equal(clock, times):
                    raise ValueError("FDS channels have different clocks")
                times = clock
                slice_hash[path.name] = sha256(path)
            if not np.isclose(times[-1], t_end, rtol=1e-6, atol=1e-5):
                raise ValueError(f"Final FDS field at {times[-1]} s, requested {t_end} s")
            expected = np.minimum(np.arange(math.ceil(t_end/interval - 1e-9) + 1)*interval, t_end)
            if len(times) != len(expected) or np.any(abs(times-expected) >= interval/2):
                raise ValueError("Volumetric frame cadence differs from registration; set FDS DT_SL3D (not just DT_SLCF)")
            device_check = _check_probes(run/(chid+"_devc.csv"), times, point_series) if probes else {}
            for key, value in dict(solid=solid, times=times, origin=origin, voxel_m=pitch, shape=shape).items():
                _npy_member(phys, key, value)
            meta = {
                "backend": "nist_fds", "scene_id": scene, "plan_id": plan, "shape": list(shape),
                "origin": origin.tolist(), "voxel_m": pitch, "ambient_c": ambient,
                "fds": {
                    "solver_version": solver["fds_version"], "executable_sha256": solver["executable_sha256"],
                    "release_url": solver["release_url"], "release_sha256": solver["release_sha256"],
                    "deck_sha256": solver["deck_sha256"], "case_sha256": sha256(manifest),
                    "solid_sha256": case["solid_sha256"], "smv_sha256": sha256(smv), "slice_sha256": slice_hash,
                    "physical_file": "fds_physical.npz", "physical_units": {v[0]: v[1] for v in FIELDS.values()},
                    "layout": "T,Habitat X,Y(up),Z; origin=lower corner; exclude solid=True from gas metrics",
                    "axis_registration": "FDS (x,y,z) = (world_x-xmin, world_zmax-world_z, world_y-ymin)",
                    "nominal_output_interval_s": interval, "actual_timestamps_s": times.tolist(),
                    "independent_device_crosscheck": device_check,
                    "smoke_k_ext_per_m": k_cap, "hrrpuv_display_cap_kw_m3": q_cap,
                    "render_mapping": "temp=gas C; smoke=clip(K/k_ext,0,1); flame=clip(HRRPUV/display_cap,0,1). "
                                      "Solid render cells reset to ambient/0. HRRPUV is gas heat release, "
                                      "not optical flame intensity, fuel burning area or a secondary-ignition label.",
                    "render_upper_clipped_gas_cell_frames": clipped,
                },
            }
            encoded = json.dumps(meta, indent=2, allow_nan=False)
            _npy_member(timeline, "times", times)
            _npy_member(timeline, "meta_json", encoded)
            (stage/"timeline_meta.json").write_text(encoded + "\n")
        stage.rename(dest)
    return dest
