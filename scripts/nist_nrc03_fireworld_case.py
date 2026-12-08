"""One-way Test 03 case-input adapter for the stock FireWorld solver.

This module never opens an experimental or FDS output series. Only the pinned
geometry/source input deck is accepted. A unitless fuel-command ramp scales
the amplitude of one native FireWorld sustained source, not the solver's
transport coefficients. No physical-equivalence claim for the source strength.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from utils.fire_world.propagation import FirePropagation
from utils.fire_world.templates import INTENSITIES, _default_propagation_rules
from utils.fire_world.voxel_world import VoxelWorld


DECK_SHA256 = "b4b9a7f6f4dc1ca18e93bf04e698e6075ad2ca66aab6794069ba46e4083e509d"
# Geometry transcribed from that exact deck, metres; FDS is Z-up.
ROOM_FDS = np.array([4.34 * 5, 2.35 * 3, 3.82])
BEAM_FDS = np.array([[20.90, 0.20, 3.62], [21.50, 0.74, 3.62]])
NOZZLE_FDS = np.array([10.8, 3.6, 0.6])
RAMP = np.array([[0., 0.], [180., 1.], [1380., 1.], [1560., 0.]])


def y_up(coords):
    """Axis permutation for scalar fields: (FDS x,z,y); no rotations of imagery."""
    return np.asarray(coords, dtype=float)[..., [0, 2, 1]]


@dataclass
class Test03Case:
    world: VoxelWorld
    sim: FirePropagation
    beam_world_m: np.ndarray
    duration_s: float
    manifest: dict
    _profile: np.ndarray
    _applied: np.ndarray
    _last_time_s: float = 0.0

    def step(self, dt, t_now):
        """Apply the mid-step normalized fuel command, then unmodified native step."""
        if dt <= 0 or not np.isclose(t_now - dt, self._last_time_s, rtol=0, atol=1e-7):
            raise ValueError("Expected contiguous, positive steps with end-of-step t_now")
        if t_now > self.duration_s + 1e-7:
            raise ValueError("Beyond Test 03 run duration")
        f = np.interp(t_now - 0.5 * dt, RAMP[:, 0], RAMP[:, 1])
        np.multiply(self._profile, f, out=self._applied)
        self.sim.step(dt, t_now=t_now)
        self._last_time_s = t_now


def build_case(deck_path, voxel_m=0.15):
    """Construct a synthetic room with one structural shell and an open doorway."""
    deck = Path(deck_path)
    if hashlib.sha256(deck.read_bytes()).hexdigest() != DECK_SHA256:
        raise ValueError("This geometry adapter only supports the pinned Test 03 input deck")
    v = float(voxel_m)
    if not np.isfinite(v) or v <= 0:
        raise ValueError("Invalid voxel size")
    room = y_up(ROOM_FDS)
    # First interior voxel centre is at +v/2, preceding shell centre at -v/2.
    # Make a one-cell shell *outside* the nearest voxelized interior volume.
    interior = np.floor(room / v + .5 + 1e-10).astype(int)
    if min(interior) < 3:
        raise ValueError("Grid too coarse to resolve the compartment")
    shape = interior + 2
    origin = np.full(3, -v)
    # Choose an upper bound strictly inside the last voxel to avoid accidental
    # ceil() growth by one cell from floating-point error in from_aabb().
    grid_upper = origin + (shape - 0.25) * v
    ambient = 30.
    w = VoxelWorld.from_aabb([*origin, *grid_upper], v, ambient_c=ambient)
    if w.shape != tuple(shape):
        raise AssertionError("Unexpected grid extents")
    xs, ys, zs = [origin[i] + (np.arange(n) + .5) * v for i, n in enumerate(shape)]
    walls = np.zeros(w.shape, dtype=bool)
    walls[[0, -1], :, :] = True
    walls[:, :, [0, -1]] = True
    door_y = (ys >= 0.) & (ys < 2.)
    door_z = (zs >= 2.52) & (zs < 4.52)
    opening = door_y[:, None] & door_z[None, :]
    walls[0][opening] = False
    if not np.any(opening):
        raise ValueError("Door disappears at this grid resolution")
    # The steel catch-pan has a non-burning floor and four zero-thickness
    # 0.1 m high edges. Represent edges in nearest horizontal voxel layer.
    pan_height = (ys > 0.) & (ys < .1)
    xi = [int(np.argmin(abs(xs-x))) for x in (9.85, 11.85)]
    zi = [int(np.argmin(abs(zs-z))) for z in (3.02, 4.02)]
    for i in xi:
        walls[i, pan_height, zi[0]:zi[1]+1] = True
    for k in zi:
        walls[xi[0]:xi[1]+1, pan_height, k] = True
    w.walls = walls
    w.floors = np.zeros_like(walls)
    w.ceilings = np.zeros_like(walls)
    w.floors[:, 0, :] = True
    w.ceilings[:, -1, :] = True
    beam = y_up(BEAM_FDS)
    # Verify not just the centreline but all supporting interpolation voxels.
    probes = np.linspace(beam[0], beam[1], 65)
    lower = np.floor((probes - origin) / v - .5).astype(int)
    solid = w.walls | w.floors | w.ceilings
    for shift in np.ndindex(2, 2, 2):
        idx = lower + shift
        if np.any(idx < 0) or np.any(idx >= shape) or solid[tuple(idx.T)].any():
            raise ValueError("Measurement beam not resolved exclusively in free air")

    rules = _default_propagation_rules("medium")
    # Noncombustible floor and finite supplied fuel rather than HM3D carpet
    # or an unlimited source. All smoke transport coefficients stay untouched.
    rules.update(ambient_temp_c=ambient, floor_fuel_value=0., inextinguishable_sources=0)
    duration, seed = 1800., 0
    sim = FirePropagation(w, rules, seed=seed, duration_s=duration)
    position = y_up(NOZZLE_FDS)
    radius = float(np.clip(.25 + .25 * max(11.85-9.85, 4.02-3.02), .20, .60))
    temp = float(INTENSITIES["medium"].source_temp_c)
    smoke_yield = .4  # templates._make_ignition missing-material fallback (dimensionless)
    sl, profile = w.kindle_ignition(position, radius, temp, smoke_yield=smoke_yield)
    # kindle_ignition is the native profile constructor but also injects a
    # full, instantaneous source. Deck ramp starts at zero: undo only the
    # initialization; the native source registration/step inject all fields.
    w.fuel[sl] = w.flame[sl] = w.smoke[sl] = 0.
    w.temp[sl] = ambient
    amplitude_profile = np.zeros_like(profile)
    sim.add_source(sl, amplitude_profile, source_temp_c=temp, sustain_s=RAMP[-1, 0],
                   t_now=0., smoke_yield=smoke_yield, position=position,
                   source_radius_m=radius)
    manifest = {
        "input_deck_sha256": DECK_SHA256,
        "solver": "utils.fire_world.propagation.FirePropagation.step (unmodified)",
        "coordinate_transform": "FireWorld (x,y,z) = FDS (x,z,y); no translation",
        "nominal_room_fds_xyz_m": ROOM_FDS.tolist(),
        "gas_extent_voxelized_fireworld_xyz_m": (interior * v).tolist(),
        "world_origin_corner_m": origin.tolist(), "shape_with_shell_xyz": shape.tolist(),
        "voxel_m": v, "ambient_deg_c": ambient, "duration_s": duration, "seed": seed,
        "door_fds_xxyyzz_m": [0., 0., 2.52, 4.52, 0., 2.],
        "open_door_voxel_faces": int(opening.sum()),
        "beam_endpoints_fds_m": BEAM_FDS.tolist(), "beam_endpoints_fireworld_m": beam.tolist(),
        "beam_length_m": float(np.linalg.norm(beam[1] - beam[0])),
        "native_propagation_rules": rules,
        "source": {"center_fds_m": NOZZLE_FDS.tolist(), "center_fireworld_m": position.tolist(),
                   "temp_deg_c": temp, "radius_m": radius, "relative_smoke_yield": smoke_yield,
                   "normalized_source_ramp_s_fraction": RAMP.tolist(),
                   "mapping": "Single sphere at nozzle; medium template nominal temperature without jitter, template footprint radius using 2 x 1 m pan, missing-material template smoke yield. Normalized deck fuel command scales the registered native spatial falloff; finite replenishment ends at 1560 s; residual fuel/heat evolve freely."},
        "limitations": [
            "Dimensionless source has no HRR, mass flow, soot yield or spray atomization calibration; only location, footprint proxy and relative fuel command timing are supplied.",
            "Door aperture is geometrically represented, but stock FireWorld has no vent momentum/bidirectional flow or open exterior boundary; its diffusion outer boundary is zero-flux, and smoke can diffuse through masked voxels.",
            "Floor and ceiling are scalar structural masks, not thermal material layers; the steel pan rim is voxelized. Cables, gauges and thermocouples are not resolved as solids or heat sinks.",
            "Voxelized surfaces are approximate at the chosen resolution; this is a single Test 03 room/probe proxy, not a compartment CFD reproduction.",
        ],
    }
    return Test03Case(w, sim, beam, duration, manifest, profile, amplitude_profile)
