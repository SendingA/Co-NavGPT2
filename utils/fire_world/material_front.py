"""Optional, one-way material activity model for a sampled surface (not the gas flame).

Normalized, illustrative thermal response parameters; not material ignition properties.
The host owns the temperature field, fuel-bearing mask, evidence of external forcing,
coordinates, and time base. This model never feeds heat back into the host solver.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FrontConfig:
    ambient_c: float = 20.
    temperature_scale_c: float = 300.  # maps a temperature rise to unitless exposure drive
    memory_s: float = 8.
    trigger_exposure: float = 1.
    burn_duration_s: float = 45.  # normalized finite reservoir after first activation
    contact_drive: float = 1.8  # unitless per active face-neighbour at reference spacing
    contact_reference_spacing_m: float = .10
    max_substep_s: float = 1.

    def __post_init__(self):
        if not all(np.isfinite(x) for x in vars(self).values()):
            raise ValueError("non-finite configuration")
        if self.contact_drive < 0 or any(x <= 0 for x in (
                self.memory_s, self.temperature_scale_c, self.trigger_exposure,
                self.burn_duration_s, self.contact_reference_spacing_m, self.max_substep_s)):
            raise ValueError("time/scale/threshold must be positive; contact drive nonnegative")


def _spacing(values, ndim):
    a = np.asarray(values, dtype=float)
    if a.ndim == 0:
        a = np.full(ndim, a.item())
    if a.shape != (ndim,) or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError("spacing_m must give positive metre pitch per ndarray axis")
    return a


class MaterialFront:
    """Solve a leaky thermal-exposure state and finite material activity on face-adjacent cells.

    Input T is sampled at the material's air side in native use; conditional replays must
    disclose substituting other temperatures. Over each interval, the PREVIOUS sample is
    held constant. The first sample initializes drivers only; repeated/reversed time is an
    error. Cells exchange a local drive only through adjacent eligible cells (no wrapping,
    diagonals, or gap crossing; optional integer region_ids prohibit crossing other labels).
    A separated material may still respond to independently supplied hot air.
    """
    def __init__(self, mask, spacing_m, *, config=None, face_area_m2=None, region_ids=None):
        self.mask = np.asarray(mask, bool).copy()
        if not (1 <= self.mask.ndim <= 3):
            raise ValueError("use a 1D transect, 2D face grid, or 3D surface mask")
        self.spacing_m = _spacing(spacing_m, self.mask.ndim)
        self.config = FrontConfig() if config is None else config
        self.area = None
        if face_area_m2 is not None:
            self.area = np.broadcast_to(np.asarray(face_area_m2, float), self.mask.shape).copy()
            if not np.isfinite(self.area[self.mask]).all() or np.any(self.area[self.mask] <= 0):
                raise ValueError("surface areas must be positive m2 on the supplied material mask")
        elif self.mask.ndim == 2:
            self.area = np.full(self.mask.shape, self.spacing_m.prod())
        self.links = []
        labels = None if region_ids is None else np.asarray(region_ids)
        if labels is not None and labels.shape != self.mask.shape:
            raise ValueError("region_ids shape does not match material grid")
        for axis, dx in enumerate(self.spacing_m):
            lo, hi = [slice(None)]*self.mask.ndim, [slice(None)]*self.mask.ndim
            lo[axis], hi[axis] = slice(None,-1), slice(1,None)
            lo, hi = tuple(lo), tuple(hi)
            valid = self.mask[lo] & self.mask[hi]
            if labels is not None:
                valid &= labels[lo] == labels[hi]
            self.links.append((lo, hi, valid, self.config.contact_drive *
                               self.config.contact_reference_spacing_m/dx))
        self.exposure = np.zeros(self.mask.shape, dtype=np.float32)
        self.fuel_remaining = self.mask.astype(np.float32)
        self.first_arrival_s = np.full(self.mask.shape, np.nan)
        self.forced_ever = np.zeros_like(self.mask)
        self._forced = np.zeros_like(self.mask)
        self._driver = np.zeros(self.mask.shape, dtype=np.float32)
        self.time_s = None

    @property
    def ever_active(self):
        return np.isfinite(self.first_arrival_s) & ~self.forced_ever

    @property
    def active(self):
        return self.ever_active & (self.fuel_remaining > 0)

    def _step(self, t, dt):
        c = self.config
        firing = self.active
        drive = self._driver
        emit = firing | self._forced
        if c.contact_drive > 0 and np.any(emit):
            drive = drive.copy()
            for lo, hi, valid, gain in self.links:
                drive[lo] += (emit[hi] & valid) * gain
                drive[hi] += (emit[lo] & valid) * gain
        # Exact memory step for the frozen drive; no arbitrary offsets at frame boundaries.
        e0 = self.exposure
        decay = np.exp(-dt/c.memory_s)
        e1 = drive + (e0-drive)*decay
        candidates = self.mask & ~self.forced_ever & ~np.isfinite(self.first_arrival_s)
        hit = candidates & (e1 >= c.trigger_exposure)
        if np.any(hit):
            with np.errstate(divide="ignore", invalid="ignore"):
                frac = (drive[hit]-c.trigger_exposure)/(drive[hit]-e0[hit])
                off = -c.memory_s*np.log(np.maximum(frac, np.finfo(float).tiny))
            self.first_arrival_s[hit] = t + np.clip(off.astype(np.float64), 0, dt)
        # Analytic finite burn interval; fuel cannot be replenished or rekindled.
        lit = firing | hit
        if np.any(lit):
            self.fuel_remaining[lit] = np.maximum(
                0., 1.-(t+dt-self.first_arrival_s[lit])/c.burn_duration_s)
        self.exposure = e1

    def update(self, time_s, gas_temperature_c, *, forced_mask=None):
        t = float(time_s)
        gas = np.asarray(gas_temperature_c, dtype=np.float32)
        forced = np.zeros_like(self.mask) if forced_mask is None else np.asarray(forced_mask, bool)
        if not np.isfinite(t) or (self.time_s is not None and t <= self.time_s):
            raise ValueError("time_s must be finite and strictly increasing")
        if gas.shape != self.mask.shape or forced.shape != self.mask.shape:
            raise ValueError("temperature/forcing must have the material grid shape")
        if not np.isfinite(gas[self.mask]).all():
            raise ValueError("provide finite temperatures on material cells; do not substitute zero")
        if self.time_s is not None:
            steps = max(1, int(np.ceil((t-self.time_s)/self.config.max_substep_s)))
            dt = (t-self.time_s)/steps
            for i in range(steps):
                self._step(self.time_s+i*dt, dt)
        self.time_s = t
        self._forced = forced & self.mask
        # Conservative attribution: cells ever explicitly forced are removed from endogenous
        # reporting, even when forcing was only declared after a thermal threshold crossing.
        self.forced_ever |= self._forced
        self.first_arrival_s[self._forced] = np.nan
        self._driver.fill(0.)
        m = self.mask
        self._driver[m] = np.maximum(0., (gas[m]-self.config.ambient_c)/self.config.temperature_scale_c)
        return self.active

    def summary(self):
        active, ever = self.active, self.ever_active
        return dict(time_s=self.time_s, n_active=int(active.sum()), n_ever_active=int(ever.sum()),
                    n_forced_ever=int(self.forced_ever.sum()),
                    active_area_m2=None if self.area is None else float(self.area[active].sum()),
                    ever_area_m2=None if self.area is None else float(self.area[ever].sum()))


def transect_segment_metrics(first_arrival_s, material_mask, spacing_m, *, start, stop,
                             forced_ever=None, observed_until_s=None):
    """Directed secant transit speed on a fixed straight line of material voxel centres.

    Requires a contiguous, nondecreasing sequence of finite arrivals. This describes
    an ordering along a transect, not proof the earliest site caused later activations.
    """
    a, m = np.asarray(first_arrival_s, float), np.asarray(material_mask, bool)
    if a.shape != m.shape:
        raise ValueError("mask/arrival shape mismatch")
    def coord(p):
        if len(p) != a.ndim or any(isinstance(x,(bool,np.bool_)) or not isinstance(x,(int,np.integer))
                                    or x < 0 or x >= n for x,n in zip(p,a.shape)):
            raise ValueError("invalid cell index")
        return np.asarray(p, dtype=int)
    start, stop = coord(start), coord(stop)
    delta = stop-start
    if np.count_nonzero(delta) != 1:
        raise ValueError("transect must differ in exactly one axis")
    axis = int(np.flatnonzero(delta)[0]); steps = int(abs(delta[axis]))
    path = tuple((start+np.arange(steps+1)[:,None]*np.sign(delta)).T)
    length = steps*_spacing(spacing_m,a.ndim)[axis]
    times = a[path]
    limit = float(observed_until_s) if observed_until_s is not None else np.inf
    if observed_until_s is not None and not np.isfinite(limit):
        raise ValueError("invalid observation limit")
    ok = np.isfinite(times) & (times <= limit)
    forced = np.zeros_like(m) if forced_ever is None else np.asarray(forced_ever, bool)
    if forced.shape != m.shape:
        raise ValueError("forced mask shape mismatch")
    if not m[path].all(): state = "material_gap"
    elif forced[path].any(): state = "externally_forced"
    elif not ok.all(): state = "not_all_arrived"
    elif np.any(np.diff(times) < -1.e-6): state = "nonmonotone_arrivals"
    elif times[-1]-times[0] <= 1.e-6: state = "simultaneous_or_unresolved"
    else: state = "measured"
    return dict(status=state, distance_m=float(length), n_sites=steps+1, n_arrived=int(ok.sum()),
                start_time_s=float(times[0]) if ok[0] else None,
                stop_time_s=float(times[-1]) if ok[-1] else None,
                speed_m_s=float(length/(times[-1]-times[0])) if state=="measured" else None)


def connected_transect_arrivals(arrival_s, material_mask, *, forced_ever=None):
    """Earliest time a *cumulative* material footprint covers every site from line origin.

    Trace one fixed ordering of sample centres. Unknown/masked/forced sites disconnect the
    remaining line. This neither bridges a hole nor assumes material ahead ignited locally
    at the same instant the contiguous front caught up to it.
    """
    times, mask = np.asarray(arrival_s, float), np.asarray(material_mask, bool)
    if times.ndim != 1 or times.shape != mask.shape or times.size == 0:
        raise ValueError("use a nonempty 1D transect and aligned mask")
    if forced_ever is not None:
        forced = np.asarray(forced_ever, bool)
        if forced.shape != mask.shape:
            raise ValueError("forced mask shape mismatch")
        mask = mask & ~forced
    c = np.maximum.accumulate(np.where(mask & np.isfinite(times), times, np.inf))
    return np.where(np.isfinite(c), c, np.nan)
