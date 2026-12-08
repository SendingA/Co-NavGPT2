"""Read-only vertical grid preflight for exporting cargo_layer_faa_v2.

Checks only sampling geometry: passing is not evidence of model or sensor
accuracy. Supply the real native sidecar, or a prospective grid layout.
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inspect_grid(room, profile, origin_y, cell, ny=None, beam_y=None):
    x0, y0, z0, x1, roof, z1 = room["bounds_xyz_m"]
    if profile["model"] != "cargo_layer_smoke_v2" or room.get("mechanical_ventilation") != "off":
        raise ValueError("Expected the optional cargo layer profile and an explicitly no-fan room")
    if not all(math.isfinite(x) for x in (x0,y0,z0,x1,roof,z1,cell,origin_y)) or min(x1-x0,roof-y0,z1-z0,cell)<=0:
        raise ValueError("Invalid grid/room geometry")
    volume = room["free_volume_m3"]
    if not 0 < volume <= (x1-x0)*(roof-y0)*(z1-z0)*(1+1e-10):
        raise ValueError("Invalid gas volume")
    thickness = profile["parameters"]["upper_volume_fraction"]*volume/((x1-x0)*(z1-z0))
    interface = roof-thickness
    if origin_y>y0+1e-8 or (ny is not None and (ny<1 or origin_y+cell*ny<roof-1e-8)):
        raise ValueError("Native grid does not vertically cover the room")
    lo = max(0,math.ceil((interface-origin_y)/cell-.5))
    hi = math.floor((roof-origin_y)/cell-.5)
    if ny is not None:
        hi=min(hi,ny-1)
    count=max(0,hi-lo+1)
    report={"upper_thickness_m":thickness,"interface_height_m":interface,"upper_cell_centres":count}
    warnings=[]
    if count<2:
        warnings.append("Fewer than two cell centres represent the upper layer; ceiling interpolation can lose smoke.")
    if beam_y is not None:
        if not interface<=beam_y<=roof:
            raise ValueError("Optional ceiling beam height must be inside the upper layer, in world coordinates")
        q=(beam_y-origin_y)/cell-.5
        # Zero-weight neighbours at an exact centre need not lie in the layer.
        indices={math.floor(q),math.ceil(q)}
        if ny is not None:
            indices={min(ny-1,max(0,i)) for i in indices}
        neighbours=[origin_y+(i+.5)*cell for i in sorted(indices)]
        report["ceiling_beam_neighbour_heights_m"]=neighbours
        if not all(interface<=h<=roof for h in neighbours):
            warnings.append("The ceiling probe interpolates a lower-layer or exterior centre.")
    report["warnings"]=warnings
    return report


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--room",type=Path,required=True)
    ap.add_argument("--profile",type=Path,default=ROOT/"configs/fire_world/cargo_layer_faa_v2.json")
    source=ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--timeline-meta",type=Path)
    source.add_argument("--voxel-m",type=float,help="Prospective vertical grid; also give --origin-y")
    ap.add_argument("--origin-y",type=float)
    ap.add_argument("--beam-y",type=float,help="Optional upper-layer probe height in world metres")
    args=ap.parse_args()
    if args.timeline_meta:
        if args.origin_y is not None:
            ap.error("--timeline-meta already specifies the origin")
        meta=json.loads(args.timeline_meta.read_text())
        origin,cell,ny=meta["origin"][1],meta["voxel_m"],meta["shape"][1]
    else:
        if args.origin_y is None:
            ap.error("--voxel-m needs --origin-y")
        origin,cell,ny=args.origin_y,args.voxel_m,None
    report=inspect_grid(json.loads(args.room.read_text()),json.loads(args.profile.read_text()),
                        origin,cell,ny,args.beam_y)
    print(json.dumps(report,indent=2))
    raise SystemExit(2 if report["warnings"] else 0)
