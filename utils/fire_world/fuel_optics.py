"""Opt-in material source for the frozen no-fan compartment model.

For HRR P [MW = MJ/s], mass-loss rate is P / H [kg/s], where H is the
matching effective heat release [MJ/kg fuel lost]; soot mass rate is Y*P/H.
At the same mass-specific optical extinction, optical generation per MW
therefore scales as (Y/H)_fuel / (Y/H)_reference. The NRC field coefficient
is an empirical reference, not an independent measurement of extinction.
This assumes its heptane-equivalent MW can be used as a physical MW scale.
Only the field's generation term changes: neither transmission itself nor P
(also used by passive exchange), transport, sensor gain, nor temperature.

For mass-loss data, convert to MW ONCE with the same fuel H that divides P;
do not multiply prescribed HRR by combustion efficiency twice or mix a gross
heat value used to form P with a different effective heat for P/H.
"""
from copy import deepcopy
import math
from numbers import Real


MODES = ("energy_normalized", "yield_only")
EMISSION = "optical_emission_m2_per_s_per_mw"


def _positive(value, name):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _material(spec, key):
    item = spec.get(key)
    if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
        raise ValueError(f"{key} requires a material name")
    y = _positive(item.get("soot_yield_kg_per_kg"), f"{key} soot yield (kg/kg)")
    if y > 1:
        raise ValueError(f"{key} soot mass yield must not exceed 1 kg/kg")
    h = _positive(item.get("heat_of_combustion_mj_per_kg"), f"{key} heat (MJ/kg)")
    return y, h


def source_factor(material_spec, mode="energy_normalized"):
    """Return unitless *generation* ratio. No reference optical readings are used.

    yield_only varies positive mass yield alone, holding implicit reference
    energy-to-mass conversion fixed. This is an attribution diagnostic, not the
    complete mass balance for different heats of combustion.
    """
    if not isinstance(material_spec, dict) or material_spec.get("schema") != "fuel_optics_v1":
        raise ValueError("Expected fuel_optics_v1 material specification")
    if mode not in MODES:
        raise ValueError(f"Unknown fuel mode {mode!r}; choose one of {MODES}")
    yr, hr = _material(material_spec, "reference")
    yf, hf = _material(material_spec, "fuel")
    hp = material_spec.get("mass_loss_to_hrr_heat_mj_per_kg")
    if hp is not None and not math.isclose(_positive(hp, "mass-loss conversion heat"), hf,
                                           rel_tol=1e-9, abs_tol=0):
        raise ValueError("Power from known mass loss must use the same target fuel heat as P/H")
    factor = yf / yr
    if mode == "energy_normalized":
        factor *= hr / hf
    return _positive(factor, "material source factor")


def with_fuel_optics(frozen_profile, material_spec, mode="energy_normalized"):
    """Return a separate modified profile, refusing accidental repeated scaling."""
    if not isinstance(frozen_profile, dict) or frozen_profile.get("model") != "fixed_compartment_smoke_v1":
        raise ValueError("Expected an unmodified fixed_compartment_smoke_v1 model")
    if "fuel_optics" in frozen_profile:
        raise ValueError("Fuel optics already applied; derive each arm from the original profile")
    factor = source_factor(material_spec, mode)
    base = _positive(frozen_profile.get("parameters", {}).get(EMISSION), EMISSION)
    out = deepcopy(frozen_profile)
    out["parameters"][EMISSION] = _positive(base * factor, "modified optical generation")
    out["fuel_optics"] = {
        "schema": "fuel_optics_v1", "mode": mode, "source_factor": factor,
        "base_emission_m2_per_s_per_mw": base,
        "modified_emission_m2_per_s_per_mw": out["parameters"][EMISSION],
        "reference": deepcopy(material_spec["reference"]), "fuel": deepcopy(material_spec["fuel"]),
        "assumptions": "Same mass-specific visible extinction, shared HRR and transport; no retuning. "
                       "Finite native field saturation and Beer-Lambert mapping still apply.",
    }
    return out


def power_schedule_from_mass_loss(schedule_kg_per_s, material_spec):
    """Convert prescribed [(s, kg/s), ...] to [(s, MW), ...] once; no optical scaling."""
    source_factor(material_spec)  # validate units, basis and positive inputs
    _, h = _material(material_spec, "fuel")
    out = []
    for t, rate in schedule_kg_per_s:
        if any(isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) or x < 0
               for x in (t, rate)) or (out and t <= out[-1][0]):
            raise ValueError("Mass-loss schedule requires ordered nonnegative time [s] and rate [kg/s]")
        power = float(rate) * h
        if not math.isfinite(power):
            raise ValueError("Non-finite HRR")
        out.append((float(t), power))
    if not out:
        raise ValueError("Empty mass-loss schedule")
    return tuple(out)
