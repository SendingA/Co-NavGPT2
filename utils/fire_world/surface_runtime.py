"""Read a v4 surface timeline independently of FireWorld.query()'s three gas fields."""
from pathlib import Path
import numpy as np


class SurfaceTimeline:
    def __init__(self, plan_dir):
        with np.load(Path(plan_dir)/"material_front.npz",allow_pickle=False) as f:
            self.times=f["times"];self.cell_xyz=f["cell_xyz"];self._bits=f["active_bits"]
            self.excluded=f["externally_forced_ever"];self.first_arrival_s=f["first_arrival_s"]
            self.origin=f["origin"];self.voxel_m=float(f["voxel_m"]); self.grid_shape=tuple(f["grid_shape"])
            self.normal_axis_code=int(f["normal_axis_code"])
        n=len(self.cell_xyz)
        if (self.cell_xyz.shape!=(n,3) or self._bits.shape!=(len(self.times),(n+7)//8)
                or self.first_arrival_s.shape!=(n,) or self.excluded.shape!=(n,) or not n
                or self.times.ndim!=1 or not len(self.times) or not np.isfinite(self.times).all()
                or np.any(np.diff(self.times)<=0) or len(self.grid_shape)!=3
                or np.any(self.cell_xyz<0) or np.any(self.cell_xyz>=self.grid_shape)):
            raise ValueError("Inconsistent surface timeline")

    def masks(self, time_s):
        """Return (currently active, ever active) over cell_xyz, on last saved frame <= t.

        No extrapolation, no look into future frames. These are material cells, not
        a threshold applied to RGB, smoke opacity or the native gas-phase flame.
        """
        if not np.isfinite(time_s) or not self.times[0]<=time_s<=self.times[-1]:raise ValueError("outside saved record")
        i=np.searchsorted(self.times,time_s,side="right")-1
        active=np.unpackbits(self._bits[i],bitorder="little",count=len(self.cell_xyz)).astype(bool)
        ever=np.isfinite(self.first_arrival_s)&(self.first_arrival_s<=self.times[i])&~self.excluded
        return active,ever

    def areas_m2(self,time_s):
        return tuple(float(a.sum())*self.voxel_m**2 for a in self.masks(time_s))
