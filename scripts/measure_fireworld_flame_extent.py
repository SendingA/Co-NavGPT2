"""Direct spatial diagnostic on FireWorld's normalized gas-flame field, not solid damage.

Streams one 3-D frame at a time. The x-z footprint is its orthogonal horizontal
projection, not visible camera pixels. No inferred thresholds for real cameras/FDS.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from zipfile import ZipFile
import numpy as np


def measure(path, thresholds=(.1,.3), interval=10.0):
    if interval<=0 or not np.isfinite(interval) or not thresholds or any(not 0<x<=1 for x in thresholds):
        raise ValueError("positive interval and normalized thresholds in (0,1] required")
    with ZipFile(path) as z:
        with z.open("meta_json.npy") as f: meta=json.loads(str(np.load(f,allow_pickle=False).item()))
        with z.open("times.npy") as f: times=np.load(f,allow_pickle=False)
        if times.ndim!=1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
            raise ValueError("invalid archive clock")
        v=float(meta["voxel_m"])
        if not math.isfinite(v) or v<=0:raise ValueError("invalid grid spacing")
        with z.open("flame.npy") as f:
            ver=np.lib.format.read_magic(f)
            if ver not in ((1,0),(2,0)):raise ValueError("unknown grid header")
            reader=np.lib.format.read_array_header_1_0 if ver==(1,0) else np.lib.format.read_array_header_2_0
            shape,fort,dtype=reader(f)
            if fort or tuple(shape)!=(len(times),*meta["shape"]) or dtype.kind!="f":raise ValueError("grid/schema mismatch")
            size=math.prod(shape[1:])*dtype.itemsize
            next_t=times[0]; rows=[]
            for i,t in enumerate(times):
                buf=f.read(size)
                if len(buf)!=size:raise ValueError("truncated flame field")
                if t<next_t and i<len(times)-1:continue
                next_t=t+interval
                a=np.frombuffer(buf,dtype=dtype).reshape(shape[1:])
                if not np.isfinite(a).all() or a.min()<0 or a.max()>1.0001:raise ValueError("not normalized flame")
                for threshold in thresholds:
                    flame=a>=threshold
                    n=np.count_nonzero(flame)
                    # Project along Habitat/world +Y. One column counts once, regardless of height.
                    footprint=flame.any(axis=1)
                    rows.append(dict(scene=path.parent.parent.name,plan=path.parent.name,time_s=float(t),
                        threshold=threshold,voxel_m=v,gas_proxy_volume_m3=n*v**3,
                        gas_proxy_xz_projected_area_m2=int(footprint.sum())*v*v))
            if f.read(1):raise ValueError("trailing grid bytes")
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("timelines",nargs="+",type=Path)
    p.add_argument("--out",required=True,type=Path); p.add_argument("--interval",type=float,default=10)
    p.add_argument("--thresholds",type=float,nargs="+",default=[.1,.3]); a=p.parse_args()
    if len(set(a.thresholds))!=len(a.thresholds):p.error("thresholds must be distinct")
    out=[];peaks=[]
    for path in a.timelines:
        data=measure(path,a.thresholds,a.interval);out.extend(data)
        for cutoff in a.thresholds:
            these=[r for r in data if r["threshold"]==cutoff]
            peak=max(these,key=lambda r:r["gas_proxy_xz_projected_area_m2"])
            peaks.append(dict(scene=peak["scene"],plan=peak["plan"],threshold=cutoff,
                n_samples=len(these),voxel_m=peak["voxel_m"],sampling_interval_s=a.interval,
                sampled_peak_xz_area_m2=peak["gas_proxy_xz_projected_area_m2"],
                first_sample_of_peak_area_s=peak["time_s"],
                sampled_peak_volume_m3=max(r["gas_proxy_volume_m3"] for r in these)))
    a.out.mkdir(parents=True,exist_ok=True)
    for filename,rows in (("sampled_gas_extent.csv",out),("sampled_gas_peaks.csv",peaks)):
        with (a.out/filename).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(f"{len(peaks)} scene-threshold series, {len(out)} sampled-mask results")


if __name__=="__main__":main()
