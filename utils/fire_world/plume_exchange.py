"""Opt-in turnover-time correction for the existing fixed two-zone smoke field.

An idealized plume has u ~ (Q/H)^(1/3), so H/u scales as (H^4/Q)^(1/3).
We use the *prescribed* peak HRR (MW) and source-to-ceiling clearance (m).
Using a vertical turnover time for inter-zone concentration exchange is a
reduced-order assumption, not an FDS closure or a new physical measurement.
The peak refers to the full supplied fire program, not a real-time estimate.
"""
from copy import deepcopy
import math
from numbers import Real

import numpy as np


def _finite(x, name):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number")
    return float(x)


def _positive(x, name):
    x = _finite(x, name)
    if x <= 0:
        raise ValueError(f"{name} must be positive")
    return x


def _array(x, name):
    a = np.asarray(x, dtype=object)
    for v in a.flat:
        _finite(v, name)
    return np.asarray(a, dtype=float)


def effective_profile(inputs, base_profile, rule):
    """Return an independent v2-compatible profile; never mutate the base or inputs."""
    if (not isinstance(base_profile, dict) or base_profile.get("model") != "cargo_layer_smoke_v2"
            or not isinstance(base_profile.get("parameters"), dict)):
        raise ValueError("Expected the base cargo_layer_smoke_v2 profile")
    if "plume_exchange" in base_profile:
        raise ValueError("Plume exchange already applied; start from the base profile")
    if not isinstance(rule, dict) or rule.get("model") != "plume_turnover_v1":
        raise ValueError("Expected a plume_turnover_v1 rule")
    tau_ref = _positive(base_profile["parameters"].get("exchange_time_s"), "base exchange time")
    q_ref = _positive(rule.get("reference_peak_mw"), "reference_peak_mw")
    h_ref = _positive(rule.get("reference_height_m"), "reference_height_m")
    low = _positive(rule.get("min_time_ratio"), "min_time_ratio")
    high = _positive(rule.get("max_time_ratio"), "max_time_ratio")
    if not low <= 1 <= high:
        raise ValueError("Time-ratio bounds must contain the unmodified reference (1)")

    b = _array(inputs.bounds_xyz_m, "room bounds")
    p = _array(inputs.source_xyz_m, "source coordinates")
    if (b.shape != (6,) or p.shape != (3,) or np.any(b[:3] >= b[3:])
            or np.any(p < b[:3]) or np.any(p > b[3:])):
        raise ValueError("Expected a source inside a positive-volume room")
    h = _finite(float(b[4]) - float(p[1]), "source-to-ceiling height")
    sch = _array(inputs.source_schedule, "source schedule")
    if (sch.ndim != 2 or sch.shape[1] != 2 or not len(sch) or np.any(sch < 0)
            or np.any(sch[1:, 0] <= sch[:-1, 0])):
        raise ValueError("Expected a strictly time-ordered nonnegative schedule of [s, MW]")
    q = float(sch[:, 1].max())
    if q == 0 or h == 0:
        ratio, status = 1.0, "zero_peak" if q == 0 else "zero_clearance"
    elif math.isclose(h, h_ref, rel_tol=1.e-13) and math.isclose(q, q_ref, rel_tol=1.e-13):
        ratio, status = 1.0, "at_reference"
    else:
        # Log space avoids overflow for extreme but finite inputs before clamping.
        lr = (4*(math.log(h) - math.log(h_ref)) - (math.log(q) - math.log(q_ref))) / 3
        if lr <= math.log(low):
            ratio, status = low, "lower_bound"
        elif lr >= math.log(high):
            ratio, status = high, "upper_bound"
        else:
            ratio, status = math.exp(lr), "active"
    tau = _positive(tau_ref * ratio, "effective exchange time")
    out = deepcopy(base_profile)
    out["parameters"]["exchange_time_s"] = tau
    out["plume_exchange"] = {
        "model": rule["model"], "source_to_ceiling_m": h, "peak_mw": q,
        "reference_height_m": h_ref, "reference_peak_mw": q_ref,
        "min_time_ratio": low, "max_time_ratio": high,
        "time_ratio": ratio, "base_exchange_time_s": tau_ref, "exchange_time_s": tau,
        "status": status,
    }
    return out
