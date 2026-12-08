"""Optional single-compartment no-fan, two-zone smoke approximation (not CFD).

The well-mixed precursor conserves soot up to declared passive/background loss.
Near-ceiling deposition of generated soot initially enriches an upper reservoir;
exchange relaxes the upper/lower concentration difference. A fixed interface and
a delayed, radially spreading ceiling front reconstruct the queried field; this
last step is not a spatially mass-conservative momentum/transport solution.
"""
import numpy as np


def _positive(x):
    return np.isscalar(x) and not isinstance(x, (bool, np.bool_)) and np.isfinite(x) and x > 0


class CargoLayerSmoke:
    def __init__(self, inputs, profile, duration_s, dt_s=.5, *, free_volume_m3):
        if profile.get("model") != "cargo_layer_smoke_v2":
            raise ValueError("Expected cargo_layer_smoke_v2 profile")
        self.inputs = inputs
        self.duration = float(duration_s)
        if not _positive(self.duration) or not _positive(dt_s):
            raise ValueError("Expected positive finite duration and step")
        bb = np.asarray(inputs.bounds_xyz_m, float)
        self.src = np.asarray(inputs.source_xyz_m, float)
        if (bb.shape != (6,) or self.src.shape != (3,) or not np.isfinite(bb).all()
                or not np.isfinite(self.src).all() or np.any(bb[:3] >= bb[3:])):
            raise ValueError("Invalid geometry")
        self.lo, self.hi = bb[:3], bb[3:]
        if np.any(self.src < self.lo) or np.any(self.src > self.hi):
            raise ValueError("Source outside room")
        self.volume = float(free_volume_m3)
        if not _positive(self.volume) or self.volume > np.prod(self.hi-self.lo)*(1+1.e-10):
            raise ValueError("Free volume must be positive and within the bounding volume")
        sch = np.asarray(inputs.source_schedule, float)
        if (sch.ndim != 2 or sch.shape[1] != 2 or not len(sch) or not np.isfinite(sch).all()
                or np.any(sch < 0) or np.any(np.diff(sch[:,0]) <= 0)
                or not np.isfinite(inputs.door_area_m2) or inputs.door_area_m2 < 0):
            raise ValueError("Invalid power schedule/open area")
        par, mat, fixed = (profile[k] for k in ("parameters", "material", "fixed"))
        f, tau, self.v = (par[k] for k in ("upper_volume_fraction", "exchange_time_s", "ceiling_speed_m_per_s"))
        h, y, kappa = (mat[k] for k in ("heat_of_combustion_mj_per_kg", "soot_yield_kg_per_kg",
                                          "mass_extinction_m2_per_kg"))
        self.rise, self.ext = (fixed[k] for k in ("plume_rise_m_per_s", "renderer_extinction_per_m"))
        decay, vent = (fixed[k] for k in ("background_decay_per_s", "passive_door_exchange_m_per_s"))
        if (not all(_positive(x) for x in (f,tau,self.v,h,y,kappa,self.rise,self.ext))
                or f >= 1 or y > 1 or not np.isfinite([decay,vent]).all() or min(decay,vent)<0):
            raise ValueError("Invalid material or compartment smoke parameters")
        # Uniform top slab: effective thickness = actual zone volume / ceiling
        # footprint. In the cargo hold, curvature mostly excludes the lower corners.
        self.upper_depth_m = f*self.volume / np.prod((self.hi-self.lo)[[0,2]])
        self.interface_height_m = self.hi[1]-self.upper_depth_m
        self.t = np.linspace(0., self.duration, int(np.ceil(self.duration/dt_s))+1)
        dt = np.diff(self.t)
        p = np.interp(self.t[:-1]+.5*dt, sch[:,0], sch[:,1], left=0.)
        optical_in = kappa*y*p/h   # physical absorption + scattering area per second [m2/s]
        loss = decay + vent*inputs.door_area_m2*np.cbrt(p)/self.volume

        def solve(source, rate):
            keep = np.exp(-rate*dt)
            seconds = dt.copy()
            nz = rate > 0
            seconds[nz] = -np.expm1(-rate[nz]*dt[nz])/rate[nz]
            out = np.zeros_like(self.t)
            for j,(a,b) in enumerate(zip(keep, seconds*source)):
                out[j+1] = a*out[j]+b
            return out

        # Fraction-weighted mean and concentration difference diagonalize a
        # symmetric-volume exchange: q_ex=V*f*(1-f)/tau. Both zones lose soot
        # at the same first-order rate; exchange alone removes no soot.
        self.mean_extinction = solve(optical_in/self.volume, loss)
        excess = solve(optical_in/(f*self.volume), loss+1/tau)
        self.upper_extinction = self.mean_extinction+(1-f)*excess
        self.lower_extinction = self.mean_extinction-f*excess

    def _points(self, points):
        p = np.asarray(points, float)
        if p.ndim == 0 or p.shape[-1] != 3 or not np.isfinite(p).all():
            raise ValueError("Expected finite XYZ points")
        return p

    def delay_s(self, points):
        p = self._points(points)
        r = np.linalg.norm(p[...,[0,2]]-self.src[[0,2]], axis=-1)
        return (self.hi[1]-self.src[1])/self.rise + r/self.v

    def _sample(self, p, t):
        shifted = t - self.delay_s(p)
        up = p[...,1] >= self.interface_height_m
        inside = np.all((p>=self.lo)&(p<=self.hi), axis=-1)
        k = np.where(up, np.interp(shifted,self.t,self.upper_extinction,left=0.),
                     np.interp(shifted,self.t,self.lower_extinction,left=0.))
        return np.where(inside,np.clip(k/self.ext,0.,1.),0.)

    def smoke(self, points_xyz_m, time_s):
        if not np.isscalar(time_s) or not np.isfinite(time_s) or not 0 <= time_s <= self.duration:
            raise ValueError("Time outside solved interval")
        return self._sample(self._points(points_xyz_m), float(time_s))

    def beam_percent(self, start, end, times_s, n=10):
        ends = self._points([start, end])
        t = np.asarray(times_s,float)
        if (ends.shape != (2,3) or not np.linalg.norm(ends[1]-ends[0]) or
                not isinstance(n,(int,np.integer)) or n<2 or not np.isfinite(t).all()
                or np.any(t<0) or np.any(t>self.duration)):
            raise ValueError("Invalid beam/observation times")
        k = self.ext*self._sample(np.linspace(*ends,n),t[...,None])
        # Identical endpoint quadrature to native renderer/v1, already %/m.
        return 100*np.exp(-np.sum(k,axis=-1)/(n-1))
