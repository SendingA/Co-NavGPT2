"""Score two registered NPZ mask series; no interpolation, alignment fitting, or default output files.

Required keys: mask (time first, bool or 0/1 integers), times_s, scalar frame_id
(shared world/camera and clock registration ID), axes (ordered strings), observable
(surface_material, camera_rectified_surface, camera_pixels, or gas_occupancy), temporal_kind
(instantaneous/cumulative). Supply origin_m and spacing_m per axis (cell-edge origin) or
origin_px and spacing_px for unrectified camera_pixels. Optional valid_mask (shape like
mask or time-invariant spatial shape) and frame_known (one bool per timestamp).
Rectified surfaces must be a uniformly metric plane; do not use an unrectified photograph
to infer burning surface area. Ground truth and prediction must apply the same event definition
(required scalar definition_id). Cumulative masks must encode known cumulative status, not just
visibility in the current frame: mark a cell unknown if past occlusion makes its status unknown.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def binary(v, name):
    v=np.asarray(v)
    if v.dtype.kind not in "biu" or not np.all((v==0)|(v==1)):
        raise ValueError(f"{name} must be boolean or binary integers (no NaN/unknown sentinels)")
    return v.astype(bool,copy=False)


def parse(x):
    mask=binary(x["mask"],"mask")
    ts=np.asarray(x["times_s"],float)
    if ts.ndim!=1 or not len(ts) or mask.shape[0]!=len(ts) or not np.isfinite(ts).all() or (np.diff(ts)<=0).any():
        raise ValueError("invalid time stamps")
    def scalar(k):
        v=np.asarray(x[k])
        if v.shape!=() or v.dtype.kind!="U" or not str(v.item()).strip():
            raise ValueError(f"{k} must be a nonempty Unicode scalar")
        return str(v.item())
    obs,kind,ref,definition=(scalar(k) for k in ("observable","temporal_kind","frame_id","definition_id"))
    expected={"surface_material":2,"camera_rectified_surface":2,"camera_pixels":2,"gas_occupancy":3}
    n=mask.ndim-1
    if obs not in expected or n!=expected[obs] or min(mask.shape[1:])==0:
        raise ValueError("unknown observable or wrong grid dimensions")
    if kind not in ("instantaneous","cumulative"):
        raise ValueError("expected instantaneous or cumulative")
    axes=np.asarray(x["axes"])
    if axes.shape!=(n,) or axes.dtype.kind!="U" or len(set(axes.tolist()))!=n or not all(axes):
        raise ValueError("invalid ordered axes")
    unit="px" if obs=="camera_pixels" else "m"
    origin,spacing=(np.asarray(x[k+"_"+unit],float) for k in ("origin","spacing"))
    if origin.shape!=(n,) or spacing.shape!=(n,) or not np.isfinite([origin,spacing]).all() or (spacing<=0).any():
        raise ValueError("invalid cell-edge origin or spacing")
    valid=binary(x["valid_mask"],"valid_mask") if "valid_mask" in x else np.ones(mask.shape[1:],bool)
    if valid.shape not in (mask.shape,mask.shape[1:]): raise ValueError("invalid valid_mask shape")
    valid=np.broadcast_to(valid,mask.shape)
    known=binary(x["frame_known"],"frame_known") if "frame_known" in x else np.ones(len(ts),bool)
    if known.shape!=(len(ts),): raise ValueError("invalid frame_known")
    if kind=="cumulative":
        # Even following unknown intervals, a cell once known positive cannot later be known negative.
        seen=np.zeros(mask.shape[1:],bool)
        for j in range(len(ts)):
            if known[j]:
                if np.any(seen & valid[j] & ~mask[j]): raise ValueError("known cumulative mask regressed")
                seen |= valid[j]&mask[j]
    return mask,ts,valid,known,(obs,kind,ref,definition,tuple(axes),tuple(origin),tuple(spacing))


def compare(a,b):
    am,at,av,ak,ar=parse(a); bm,bt,bv,bk,br=parse(b)
    if ar!=br or am.shape[1:]!=bm.shape[1:]:
        raise ValueError("unregistered grids, event definitions, or observable semantics; no resampling")
    obs=ar[0]; size=float(np.prod(ar[-1])); unit={"gas_occupancy":"m3","camera_pixels":"px2"}.get(obs,"m2")
    ia,ib={v:i for i,v in enumerate(at)},{v:i for i,v in enumerate(bt)}
    rows=[]
    for t in sorted(set(ia)|set(ib)):
        i,j=ia.get(t),ib.get(t)
        r=dict(time_s=float(t),status=None,common_visible_cells=0,common_visible_fraction=0.,
               iou=None,reference_measure=None,prediction_measure=None,abs_measure_error=None)
        if i is None or j is None: r["status"]="unmatched_timestamp"
        elif not (ak[i] and bk[j]): r["status"]="frame_unknown"
        else:
            vis=av[i]&bv[j]; n=int(vis.sum()); r.update(common_visible_cells=n,common_visible_fraction=n/vis.size)
            if not n: r["status"]="no_common_visibility"
            else:
                ref,pred=am[i]&vis,bm[j]&vis
                union=int((ref|pred).sum())
                r.update(status="scored" if union else "empty_union",reference_measure=float(ref.sum()*size),
                         prediction_measure=float(pred.sum()*size),
                         abs_measure_error=float(abs(int(ref.sum())-int(pred.sum()))*size),
                         iou=float((ref&pred).sum()/union) if union else None)
        rows.append(r)
    def mean(field):
        vals=[r[field] for r in rows if r[field] is not None]
        return float(np.mean(vals)) if vals else None
    usable=sum(r["abs_measure_error"] is not None for r in rows)
    return dict(observable=obs,temporal_kind=ar[1],frame_id=ar[2],definition_id=ar[3],measure_unit=unit,
                n_reference_frames=len(at),n_prediction_frames=len(bt),n_union_frames=len(rows),
                n_exact_time_matches=len(set(ia)&set(ib)),n_common_visible_frames=usable,
                common_visible_frame_fraction_of_union=usable/len(rows),
                n_nonempty_iou_frames=sum(r["iou"] is not None for r in rows),
                mean_frame_iou_nonempty=mean("iou"),mean_frame_abs_measure_error=mean("abs_measure_error"),
                note="Equal frame weights; common visible subset only. Empty union: IoU undefined, measure error zero. "
                     "Raw camera px² is image extent, never physical surface area.",frames=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path);p.add_argument("prediction",type=Path)
    p.add_argument("--output",type=Path,help="optional JSON path; otherwise stdout")
    x=p.parse_args()
    with np.load(x.reference,allow_pickle=False) as a,np.load(x.prediction,allow_pickle=False) as b:
        s=json.dumps(compare(a,b),indent=2,allow_nan=False)+"\n"
    if x.output: x.output.write_text(s)
    else: print(s,end="")
