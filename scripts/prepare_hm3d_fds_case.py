"""Prepare a registered reference-burner case from a local HM3D semantic scan."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.fire_world.fds_geometry import (
    box_xb, fixture_and_probes, obstruction_boxes, voxelize_scan, world_to_fds,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(values):
    return ",".join(f"{float(v):.9g}" for v in values)


def prepare(scene, out, floor_instance=None, dx=0.25, shape=(24,14,24), duration=30., interval=1.,
            scene_root=None):
    shape = tuple(shape)
    if not scene or Path(scene).name != scene or scene in (".", ".."):
        raise ValueError("Expected a single HM3D scene identifier")
    if not np.isfinite([dx,duration,interval]).all() or len(shape) != 3 or min(shape) < 8 or dx <= 0 or duration <= 0 or not 0 < interval <= duration:
        raise ValueError("Invalid positive grid/time configuration")
    if np.prod(shape, dtype=float) > 500000:
        raise ValueError("Single-crop exporter is limited to 500,000 cells")
    invpath = (scene_root or ROOT/"scenes")/scene/"inventory.json"
    inventory = json.loads(invpath.read_text())
    if inventory["scene_id"] != scene:
        raise ValueError("Inventory scene mismatch")
    glb = ROOT / inventory["semantic_glb"]
    floors = [f for f in inventory["instances"] if f["category"] == "floor"
              and (floor_instance is None or f["instance_id"] == floor_instance)]
    if not floors:
        raise ValueError("No matching scanned floor instance")
    floor = max(floors, key=lambda f: f["n_faces"])
    center = np.array(floor["centroid"])
    # Center on a real room floor instance and put its centroid within the lower two grid cells.
    origin = center - dx*np.array([shape[0]*.5, 1.5, shape[2]*.5])
    shell, info = voxelize_scan(glb, origin, shape, dx)
    (x,y,z), start, end = fixture_and_probes(shell, dx)
    solid = shell.copy()
    solid[x:x+2, y, z:z+2] = True
    def center_xyz(idx):
        return (origin + (np.array(idx)+.5)*dx).tolist()
    gas = [[i,y+1,k] for i in (x,x+1) for k in (z,z+1)]
    mid = ((np.array(start) + np.array(end)) // 2).tolist()
    samples = [("plume",start),("middle",mid),("distal",end)]
    probes = [{"id":p, "index_xyz":list(idx), "index_world":list(idx), "world_xyz_m":center_xyz(idx)}
              for p,idx in samples]
    fixture = box_xb([x,y,z], [x+2,y+1,z+2], shape, dx)
    bounds = box_xb([0,0,0], shape, shape, dx)
    boxes = list(obstruction_boxes(shell))
    peak, hoc, soot, rad = 40., 46400., .015, .35
    schedule = [[0.,0.], [duration/6,peak], [duration*2/3,peak], [duration*5/6,0.], [duration,0.]]
    lines = ["&HEAD CHID='case', TITLE='Registered HM3D inert scan - standard burner' /",
             f"&MESH IJK={shape[0]},{shape[2]},{shape[1]}, XB={fmt(bounds)} /",
             f"&TIME T_END={duration:g} /",
             "&MISC TMPA=20. /",
             f"&DUMP DT_SLCF={interval:g}, DT_SL3D={interval:g}, DT_DEVC={interval:g}, DT_HRR={interval:g} /",
             f"&REAC FUEL='PROPANE', HEAT_OF_COMBUSTION={hoc:g}, SOOT_YIELD={soot:g}, RADIATIVE_FRACTION={rad:g} /",
             f"&SURF ID='BURNER', HRRPUA={peak/(4*dx*dx):.9g}, RAMP_Q='SOURCE' /"]
    lines.extend(f"&RAMP ID='SOURCE', T={t:.9g}, F={q/peak:.9g} /" for t,q in schedule)
    lines.extend(f"&OBST XB={fmt(box_xb(lo, hi, shape, dx))}, SURF_ID='INERT' /" for lo,hi in boxes)
    lines.append(f"&OBST XB={fmt(fixture)}, SURF_IDS='BURNER','INERT','INERT' /")
    for face in ("XMIN","XMAX","YMIN","YMAX","ZMIN","ZMAX"):
        lines.append(f"&VENT MB='{face}', SURF_ID='OPEN' /")
    for q in ("TEMPERATURE", "EXTINCTION COEFFICIENT", "HRRPUV"):
        lines.append(f"&SLCF XB={fmt(bounds)}, CELL_CENTERED=T, QUANTITY='{q}' /")
    for p in probes:
        loc = world_to_fds(p["world_xyz_m"], origin, shape, dx)
        for q, tag in (("TEMPERATURE","T"),("EXTINCTION COEFFICIENT","K"),("HRRPUV","Q")):
            lines.append(f"&DEVC ID='{p['id']}_{tag}', XYZ={fmt(loc)}, QUANTITY='{q}', TIME_AVERAGED=F /")
    lines.append("&TAIL /")
    deck = "\n".join(lines)+"\n"
    out = Path(out)/f"{scene}_room"
    solid_bytes = io.BytesIO()
    np.save(solid_bytes,solid, allow_pickle=False)
    geometry = dict(info, source_glb_path=str(inventory["semantic_glb"]),
                    source_glb_sha256=sha(glb), inventory_sha256=sha(invpath),
                    floor_instance_id=floor["instance_id"], floor_centroid_world_m=center.tolist(),
                    method="All HM3D semantic triangles intersecting each voxel (triangle-box SAT); inert scan shell; no interior filling.",
                    scan_solid_cells=int(shell.sum()), fixture_solid_cells=4,
                    scan_obstructions=len(boxes), solid_cells=int(solid.sum()))
    manifest = {"schema_version":1, "scene_id":scene, "case_id":out.name, "plan_id":"reference_burner_v1",
                "chid":"case", "deck_file":"case.fds","deck_sha256":hashlib.sha256(deck.encode()).hexdigest(),
                "solid_file":"solid.npy","solid_sha256":hashlib.sha256(solid_bytes.getvalue()).hexdigest(), "geometry":geometry,
                "ambient_c":20., "duration_s":duration,"t_end_s":duration,"output_interval_s":interval,
                "grid":{"origin_world_m":origin.tolist(),"shape_xyz":list(shape),"voxel_m":dx,
                        "fds_ijk":[shape[0],shape[2],shape[1]],"fds_bounds_m":bounds.tolist(),
                        "fds_local_from_world":"(X-Xmin, Zmax-Z, Y-Ymin)",
                        "solid_axes":"world_xyz_y_up", "fds_slice_to_world":"f.transpose(0,2,1)[:,:,::-1]"},
                "boundaries":{"solids":"INERT scan and burner pedestal, not measured material properties",
                              "crop_faces":"All six external faces OPEN except where scan solids cover them; no HVAC."},
                "source":{"type":"prescribed non-spreading propane reference burner",
                          "fuel":"PROPANE","heat_of_combustion_kj_kg":hoc,"soot_yield":soot,
                          "radiative_fraction":rad,"peak_kw":peak,"schedule_kw":schedule,
                          "position_world_m":(origin+dx*np.array([x+1,y+1,z+1])).tolist(),
                          "area_m2":4*dx**2,"gas_indices_xyz":gas,
                          "pedestal_box_xyz":[[x,y,z],[x+2,y+1,z+2]],
                          "fds_top_face_xb_m":list(fixture[:4])+[fixture[5],fixture[5]]},
                "probes":probes,
                "beam":{"start_index_xyz":list(start),"end_index_xyz":list(end),
                        "start_world_m":center_xyz(start),"end_world_m":center_xyz(end),
                        "length_m":float(np.linalg.norm(np.subtract(start,end))*dx),
                        "note":"Between cell centres; use half path length in the two end cells."},
                "physics_scope":"No room fuel ignition/spread or measured material/ventilation inputs; no HM3D fire ground truth."}
    payloads = {"case.fds":deck.encode(), "solid.npy":solid_bytes.getvalue(),
                "case.json":(json.dumps(manifest,indent=2,allow_nan=False)+"\n").encode()}
    if out.exists():
        if any(not (out/name).is_file() or (out/name).read_bytes() != payload for name,payload in payloads.items()):
            raise FileExistsError(f"Incomplete/changed case must use a new --output-root: {out}")
        return out
    out.mkdir(parents=True, exist_ok=False)
    for name,payload in payloads.items():
        (out/name).write_bytes(payload)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True)
    p.add_argument("--floor-instance", type=int, help="Anchor the crop to this floor instance (default largest by triangle count)")
    p.add_argument("--output-root", type=Path, default=ROOT/"outputs/validation/hm3d_fds_backend_v2/cases")
    p.add_argument("--voxel-m", type=float, default=.25)
    p.add_argument("--shape-xyz", type=int, nargs=3, default=(24,14,24))
    p.add_argument("--duration-s",type=float,default=30.)
    p.add_argument("--output-interval-s",type=float,default=1.)
    a = p.parse_args()
    print(prepare(a.scene,a.output_root,a.floor_instance,a.voxel_m,a.shape_xyz,a.duration_s,a.output_interval_s))
