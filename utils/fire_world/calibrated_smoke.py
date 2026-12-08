"""Optional smoke-only single-compartment field for fixed, unforced ventilation.

The precursor is a room-average extinction K [1/m]. The source adds optical
cross-section [m2/s] to a room of physical volume V. Passive doorway exchange
and the legacy first-order decay remove optical burden. Points receive this
signal after a geometry-dependent travel time, with a fixed stratification
profile of unit vertical mean. The delayed reconstruction is not conservative
3-D CFD. Neither a measurement array, probe position, nor a fitted per-scene
offset is needed to construct or query this field.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RoomSmokeInputs:
    """Y-up coordinates in metres; source schedule in Test-03-equivalent MW.

    Schedule points are linearly joined; input is zero before the first point
    and holds its final value afterwards (explicitly end with zero for cutoff).
    Door area is a fixed passive opening. Mechanical ventilation is unsupported.
    """
    bounds_xyz_m: tuple
    source_xyz_m: tuple
    source_schedule: tuple
    door_area_m2: float
    ambient_c: float = 25.0   # recorded by caller, not a fitted thermodynamic quantity


class CompartmentSmoke:
    def __init__(self, inputs, profile, duration_s, dt_s=0.5):
        if profile.get("model") != "fixed_compartment_smoke_v1":
            raise ValueError("Expected a fixed_compartment_smoke_v1 profile")
        self.inputs = inputs
        bounds = np.asarray(inputs.bounds_xyz_m, dtype=float)
        src = np.asarray(inputs.source_xyz_m, dtype=float)
        sch = np.asarray(inputs.source_schedule, dtype=float)
        self.dt = float(dt_s)
        self.duration = float(duration_s)
        if (bounds.shape != (6,) or not np.isfinite(bounds).all() or
                np.any(bounds[3:] <= bounds[:3]) or src.shape != (3,) or
                not np.isfinite(src).all() or np.any(src < bounds[:3]) or np.any(src > bounds[3:])):
            raise ValueError("Expected one positive-volume compartment and a source inside it")
        if (sch.ndim != 2 or sch.shape[1] != 2 or not len(sch) or not np.isfinite(sch).all()
                or np.any(sch < 0) or np.any(np.diff(sch[:, 0]) <= 0)
                or not np.isfinite(inputs.door_area_m2) or inputs.door_area_m2 < 0
                or not np.isfinite(self.dt) or self.dt <= 0
                or not np.isfinite(self.duration) or self.duration <= 0):
            raise ValueError("Invalid source schedule, opening area or simulation interval")
        self._lo, self._hi, self._src = bounds[:3], bounds[3:], src
        p = profile["parameters"]
        emission, door, self.speed = (float(p[k]) for k in
            ("optical_emission_m2_per_s_per_mw", "passive_door_exchange_m_per_s", "transport_m_per_s"))
        fixed = profile["fixed"]
        self.ext = float(fixed["renderer_extinction_per_m"])
        decay = float(fixed["background_decay_per_s"])
        self.floor_weight = float(fixed["vertical_floor_weight"])
        self.vertical_power = float(fixed["vertical_power"])
        if (not np.isfinite([emission, door, self.speed, self.ext, decay, self.floor_weight, self.vertical_power]).all()
                or min(emission, door, decay) < 0 or min(self.speed, self.ext, self.vertical_power) <= 0
                or not 0 <= self.floor_weight <= 1):
            raise ValueError("Invalid room-smoke profile coefficients")
        self.t = np.linspace(0.0, self.duration, int(np.ceil(self.duration / self.dt)) + 1)
        durations = np.diff(self.t)
        power = np.interp(.5 * (self.t[:-1] + self.t[1:]), sch[:, 0], sch[:, 1], left=0.)
        vol = float(np.prod(self._hi - self._lo))
        # Natural doorway flow increases with the cube root of normalized source
        # intensity; it is not a prescribed HVAC exchange rate. No exhaust term.
        loss = decay + door * inputs.door_area_m2 * np.cbrt(power) / vol
        keep = np.exp(-loss * durations)
        seconds = durations.copy()
        nonzero = loss > 0
        seconds[nonzero] = -np.expm1(-loss[nonzero] * durations[nonzero]) / loss[nonzero]
        added = emission * power * seconds / vol
        self._burden = np.zeros_like(self.t)
        for i, (a, b) in enumerate(zip(keep, added)):
            self._burden[i + 1] = a * self._burden[i] + b
        self._grid_cache = None

    def _weights(self, pts):
        height = np.clip((pts[..., 1] - self._lo[1]) / (self._hi[1] - self._lo[1]), 0, 1)
        floor = self.floor_weight
        vertical = (floor + (1-floor)*height**self.vertical_power) / (floor + (1-floor)/(self.vertical_power+1))
        valid = np.all((pts >= self._lo) & (pts <= self._hi), axis=-1)
        delay = np.linalg.norm(pts - self._src, axis=-1) / self.speed
        return delay, np.where(valid, vertical / self.ext, 0.0)

    def _sample(self, delay, weight, ts):
        optical = np.interp(ts - delay, self.t, self._burden, left=0.)
        return np.clip(optical * weight, 0, 1)

    def smoke(self, points_xyz_m, time_s):
        p = np.asarray(points_xyz_m, dtype=float)
        if p.ndim == 0 or p.shape[-1] != 3 or not np.isfinite(p).all():
            raise ValueError("Expected finite XYZ points")
        if not np.isfinite(time_s) or time_s < 0 or time_s > self.duration:
            raise ValueError("Time outside solved interval")
        d, w = self._weights(p)
        return self._sample(d, w, float(time_s))

    def fill_world(self, world, time_s):
        """Overwrite only world.smoke; exterior and known solid voxels are zero.

        Calculate geometry-dependent weights once per world. Does not change the
        native flame/temperature arrays; intended after a native step or on export.
        """
        if not np.isfinite(time_s) or time_s < 0 or time_s > self.duration:
            raise ValueError("Time outside solved interval")
        if self._grid_cache is None or self._grid_cache[0] is not world:
            axes = [world.origin[i]+(np.arange(n)+.5)*world.voxel for i,n in enumerate(world.shape)]
            mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
            delay, weight = self._weights(mesh)
            for name in ("walls", "floors", "ceilings"):
                mask = getattr(world, name, None)
                if mask is not None:
                    weight[mask] = 0.
            self._grid_cache = (world, delay, weight)
        _, delay, weight = self._grid_cache
        world.smoke[...] = self._sample(delay, weight, float(time_s))

    def beam_percent(self, start, end, times_s, n=10):
        """Fast continuous-field equivalent of the native *smoke-only* optical beam.

        All n endpoints carry full L/(n-1) weights to match the shipped navigation
        renderer; a beam crossing a visible flame needs the ordinary optical renderer.
        """
        ends = np.asarray([start, end], dtype=float)
        times = np.asarray(times_s, dtype=float)
        if (ends.shape != (2, 3) or not np.isfinite(ends).all() or
            not np.linalg.norm(ends[1]-ends[0]) or n < 2 or n != int(n)
            or not np.isfinite(times).all() or np.any(times < 0) or np.any(times > self.duration)):
            raise ValueError("Invalid beam or sample times")
        d, w = self._weights(np.linspace(*ends, int(n)))
        sigma = self.ext * self._sample(d, w, times[..., None])
        return 100 * np.exp(-sigma.sum(axis=-1)/(n-1))
