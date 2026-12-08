"""Opt-in, one-room no-fan smoke with a layer-resolved passive doorway.

This is a species balance, not an FDS pressure, momentum, or energy solver.
One fixed exterior vertical door with clean ambient inflow is supported. The
neutral plane is assumed at mid-height and the v3 *volume* exchange is retained.
Only which layer exports smoke changes. Unknown or multiple openings must be
passed as None (explicit v3 fallback); never infer their geometry from area.
"""
import numpy as np

from .cargo_layer_smoke import CargoLayerSmoke


def upper_fractions(interface, bottom, top):
    """Partition integrated sqrt(|height-midpoint|) flux into upper layer."""
    if not np.isfinite([interface, bottom, top]).all() or not bottom < top:
        raise ValueError("Invalid fixed vertical door")
    mid, half = (top + bottom) / 2, (top - bottom) / 2
    out = 1 - np.clip((interface - mid) / half, 0, 1) ** 1.5
    entering = np.clip((mid - interface) / half, 0, 1) ** 1.5
    return float(out), float(entering)


def _operators(matrix, dt):
    """exp(A*dt), its first and nested time integrals for coupled 2x2 rates."""
    a, b, c, d = (matrix[:, i, j] for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    gap = np.sqrt((a-d)**2 + 4*b*c)
    slow, fast = .5*(a+d+gap), .5*(a+d-gap)
    eye = np.eye(2)
    ps = (matrix - fast[:, None, None]*eye) / gap[:, None, None]
    pf = eye - ps

    def coefficients(rate):
        x = rate * dt
        small = np.abs(x) < 1.e-3
        phi = np.empty_like(x); psi = np.empty_like(x)
        xs = x[small]; others = x[~small]
        phi[small] = 1 + xs*(.5 + xs*(1/6 + xs/24))
        psi[small] = .5 + xs*(1/6 + xs*(1/24 + xs/120))
        phi[~small] = np.expm1(others)/others
        psi[~small] = (np.expm1(others)-others)/others**2
        return np.exp(x), dt*phi, dt**2*psi

    return tuple(s[:, None, None]*ps + f[:, None, None]*pf
                 for s, f in zip(coefficients(slow), coefficients(fast)))


class FixedRoomV4Smoke(CargoLayerSmoke):
    def __init__(self, inputs, profile, duration_s, dt_s=.5, *, free_volume_m3,
                 opening_vertical_span_m=None):
        if profile.get("plume_exchange", {}).get("model") != "plume_turnover_v1":
            raise ValueError("Pass an already plume-adjusted v3 room profile")
        super().__init__(inputs, profile, duration_s, dt_s, free_volume_m3=free_volume_m3)
        self.vent_diagnostics = {"mode": "v3_no_opening" if inputs.door_area_m2 == 0
                                 else "v3_unresolved_opening", "balance_error_m2": None}
        if opening_vertical_span_m is None:
            return
        door = np.asarray(opening_vertical_span_m, float)
        if (door.shape != (2,) or not np.isfinite(door).all() or inputs.door_area_m2 <= 0
                or not self.lo[1] <= door[0] < door[1] <= self.hi[1]):
            raise ValueError("A known opening must have positive area and valid world-Y span")
        e, i = upper_fractions(self.interface_height_m, *door)
        par, material, fixed = (profile[k] for k in ("parameters", "material", "fixed"))
        f = par["upper_volume_fraction"]; vu, vl = self.volume*f, self.volume*(1-f)
        exchange = self.volume*f*(1-f)/par["exchange_time_s"]
        dt = np.diff(self.t)
        schedule = np.asarray(inputs.source_schedule)
        p = np.interp(self.t[:-1]+.5*dt, *schedule.T, left=0.)
        q = fixed["passive_door_exchange_m_per_s"]*inputs.door_area_m2*np.cbrt(p)
        optical_in = (material["mass_extinction_m2_per_kg"] * material["soot_yield_kg_per_kg"]
                      * p / material["heat_of_combustion_mj_per_kg"])
        decay = fixed["background_decay_per_s"]
        # Volume continuity requires (e-i)*q clean-side/upstream lower air to
        # enter the upper zone; export always carries the donor concentration.
        mat = np.zeros((len(q),2,2))
        mat[:,0,0] = -decay-(exchange+q*e)/vu
        mat[:,0,1] = (exchange+q*(e-i))/vu
        mat[:,1,0] = exchange/vl
        mat[:,1,1] = -decay-(exchange+q*(1-i))/vl
        a, b, c = _operators(mat, dt)
        state = np.zeros((len(self.t),2)); integrals = np.empty((len(q),2))
        src = optical_in / vu
        for n in range(len(q)):
            integrals[n] = b[n] @ state[n] + c[n,:,0]*src[n]
            state[n+1] = a[n] @ state[n] + b[n,:,0]*src[n]
        self.upper_extinction, self.lower_extinction = state.T
        self.mean_extinction = f*state[:,0] + (1-f)*state[:,1]
        vented = q*(e*integrals[:,0] + (1-e)*integrals[:,1])
        decayed = decay*(vu*integrals[:,0] + vl*integrals[:,1])
        burden = self.volume*self.mean_extinction
        residual = np.diff(burden) - (optical_in*dt-vented-decayed)
        absolute = float(np.abs(residual).max())
        if (not np.isfinite(state).all() or state.min() < -1.e-9 or
                absolute > 1.e-9 * max(1., float(burden.max()))):
            raise ValueError("Nonphysical two-zone solution or failed optical balance")
        self.vent_diagnostics = {
            "mode":"single_fixed_vertical_door", "upper_outflow_fraction": e,
            "upper_inflow_fraction": i, "opening_vertical_span_m": door.tolist(),
            "introduced_m2":float(np.sum(optical_in*dt)), "exported_m2":float(vented.sum()),
            "background_loss_m2":float(decayed.sum()), "ending_burden_m2":float(burden[-1]),
            "balance_error_m2":absolute,
        }
