"""Extend the paper's seven archived trials by NRC18 without changing a model or lock.

Run with firenav: python scripts/paper_nist_case18.py [--out RELEASE_DIRECTORY]
"""
import argparse
import csv
import io
import json
import re
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import nrc_multicase_inputs as decks, paper_nist_smoke as smoke
from scripts.audit_nrc_multicase_measurements import interp, optics
from scripts.nist_nrc03_fireworld_case import y_up
from scripts.score_multiphysics_heat import get_data, missing_channel, PHYSICAL_XY
from utils.fire_world import compartment_heat as physics

DATA = decks.STATIC / "references"
EXP, FDS = DATA / "NIST_NRC_Test_18_file_1.csv", DATA / "NIST_NRC_18_devc.csv"
RELEASE = ROOT / "outputs/validation"
HEAT = RELEASE / "fireworld_physics_v4/heat_joint"
PROFILE = ROOT / "configs/fire_world/compartment_heat_joint_v4.json"
V3 = RELEASE / "plume_exchange_v3"
PREDICTION = "nrc18_thermal_prediction.csv"
SIDECAR = "nrc18_extension.json"


def checked(path, expected):
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"Changed source: {path}")
    return {"path": str(path.relative_to(ROOT)), "sha256": digest}


def predict():
    """Only the pinned input deck and frozen fit are available to this step."""
    lock_file = HEAT / "fit_lock.json"
    sources = {"heat_fit_lock": checked(lock_file, "9e2999a8e2bba1525e6857da2ee9fdf0adb2c682a3aab20f708c28730c02da78")}
    lock = json.loads(lock_file.read_text())
    sources["heat_profile"] = checked(PROFILE, lock["profile_sha256"])
    sources["heat_physics"] = checked(Path(physics.__file__), lock["physics_sha256"])
    sources["heat_protocol"] = checked(HEAT / "protocol.json", lock["protocol_sha256"])
    profile = json.loads(PROFILE.read_text())
    if set(profile["fit_cases"]) != {"02", "03"} or set(lock["training_exp_sha256"]) != {"02", "03"}:
        raise ValueError("Expected original two-case heat fit")
    # Do not trigger the case loader's optional download during reproduction.
    sources["input_deck"] = checked(decks.STATIC / "NIST_NRC_18.fds", decks.DIGEST["18"])
    cfg = decks.get_case("18")
    sources["input_deck"]["url"] = cfg.deck_url
    deck = cfg.deck_path.read_text()
    if cfg.fuel_basis != "physical_heptane" or cfg.inputs.door_area_m2 != 4 or "RADIATIVE_FRACTION=0.44" not in deck:
        raise ValueError("Outside the pinned heat profile's fuel/room assumptions")
    coords = {}
    for line in deck.splitlines():
        match = re.search(r"ID='Tr ([1-7])-(\d+)'", line)
        if match:
            k = tuple(map(int, match.groups()))
            if k in coords or "QUANTITY='THERMOCOUPLE'" not in line or "RELATIVE" in line:
                raise ValueError(f"Unexpected device {k}")
            coords[k] = decks.nums(line, "XYZ", 3)
    keys = sorted(coords)
    if keys != [(i, j) for i in range(1, 8) for j in range(1, 11)]:
        raise ValueError("Incomplete tree grid")
    t = np.arange(0, cfg.duration_s + 1, 10.)
    field = physics.CompartmentHeat(cfg.inputs, profile, cfg.duration_s, door_height_m=2.)
    fw = field.temperature_series(y_up([coords[k] for k in keys]), t)
    if (not np.isfinite(fw).all() or len(t) != 181 or
            abs(field.budget_j["residual"]) > 1e-9 * field.budget_j["prescribed"]):
        raise ValueError("Failed clock/energy/temperature check")
    data = io.StringIO()
    writer = csv.writer(data, lineterminator="\n")
    writer.writerow(["time_s", *[f"Tree {i}-{j}" for i, j in keys]])
    writer.writerows(np.column_stack([t, fw]))
    return sources, coords, keys, t, fw, data.getvalue().encode()


def thermal(coords, keys, t, fw):
    te, raw = get_data(EXP, keys, "EXP")
    tf, f = get_data(FDS, keys, "FDS")
    at = np.searchsorted(te, t)
    if (not np.array_equal(te[at], t) or not np.all(np.diff(te) == 10)
            or tf[0] > t[0] or tf[-1] < t[-1] or max(np.diff(tf)) >= 10.3):
        raise ValueError("Unmatched reference clocks")
    keep, why = [], {}
    for col, (i, j) in enumerate(keys):
        x = raw[:, col]
        if (i, j) == (4, 9) and missing_channel(x):
            why["4-9"] = "Table E-1 inoperative; 999 followed by zeros"
        elif not np.allclose(coords[i, j], (*PHYSICAL_XY[i-1], .35*j), rtol=0, atol=1e-6):
            why[f"{i}-{j}"] = "Table D-1 vs deck location mismatch (Tree 2 y=6.85 vs 6.64 m)"
        elif missing_channel(x) or np.ptp(x) == 0 or x.min() < -50 or x.max() > 1500:
            raise ValueError(f"Unexpected sensor failure: {i}-{j}")
        else:
            keep.append(col)
    if set(why) != {"4-9", *(f"2-{j}" for j in range(1, 11))} or len(keep) != 59:
        raise ValueError("NRC18 QA differs from documented coverage")
    fds = np.column_stack([np.interp(t, tf, f[:, col]) for col in keep])
    rises = [a - a[0] for a in (raw[at][:, keep], fds, fw[:, keep])]
    row = {"case": "18", "door": "open", "n_probes": len(keep)}
    for key, rise in zip(("experiment", "fds", "fireworld"), rises):
        row[key + "_peak_rise_C"] = float(rise.max(axis=0).mean())
    mae = {name: float(np.abs(arr - rises[0]).mean(axis=0).mean())
           for name, arr in zip(("FDS", "FireWorld"), rises[1:])}
    return row, mae, why


def smoke_rows(t, sources):
    lock = V3 / "seal.json"
    sources["smoke_v3_seal"] = checked(lock, "959487d7053913dabe4d75064608da58b595e6a645d55a14f1fc190fade481c8")
    forecast = V3 / "candidate.csv"
    sources["smoke_v3_predictions"] = checked(forecast, json.loads(lock.read_text())["files"][str(forecast.relative_to(ROOT))])
    with forecast.open(newline="") as f:
        sealed = {float(r["time_s"]): float(r["candidate"]) for r in csv.DictReader(f)
                  if (r["campaign"], r["case"], r["channel"]) == ("NRC", "18", "Trans")}
    a = [r for r in smoke.csv_read("aligned.csv") if (r["campaign"], r["case"], r["beam"]) == ("NRC", "18", "Trans")]
    m = {r["model"]: r for r in smoke.csv_read("beam_metrics.csv")
         if (r["campaign"], r["case"], r["channel"], r["window"]) == ("NRC", "18", "Trans", "full")}
    for name, digest in smoke.HASHES.items():
        sources["smoke_" + name] = checked(smoke.SERIES / name, digest)
    if not np.array_equal(t, [float(r["time_s"]) for r in a]) or not all(r["common"] == "1" for r in a):
        raise ValueError("Expected 181 complete optical samples")
    obs, sim = optics(EXP, False), optics(FDS, True)
    grid = sorted(sim)
    refs = ([obs[s][1] for s in t], [interp(s, grid, sim) for s in t], [sealed[s] for s in t])
    result = []
    for name, key, ys in zip(smoke.MODELS, smoke.COLUMNS, refs):
        y = np.asarray([float(r[key]) for r in a])
        np.testing.assert_allclose(y, ys, atol=1e-9, rtol=0)
        onset = smoke.first_stable(t, y)
        ref = m["fds" if name == "FDS" else "v3"]
        on = "observed_onset_s" if name == "Experiment" else "predicted_onset_s"
        if len(t) != int(ref["n"]) or ref["onset_class"] != "hit" or onset != float(ref[on]):
            raise ValueError("Published onset/coverage mismatch")
        result.append(dict(case="18", door="open", source=name, beam="Trans", window_start_s=float(t[0]),
                           window_end_s=float(t[-1]), n_common_readings=len(t),
                           mean_1m_transmittance_pct=float(np.mean(y)), sustained_t90_s=onset))
    return result


def build(out):
    sources, coords, keys, t, fw, prediction = predict()
    for label, path, digest in (
        ("experiment", EXP, "02cf4388af32bd6ad59da671cbb5ccde328d31aa8e949c1be4dedd2ecac5b320"),
        ("fds", FDS, "0e0cae59bb604beb3a4e925e8d791b5c9952db928caad5cc7f725cf301746c87"),
    ):
        sources[label] = checked(path, digest)
        meta = json.loads(path.with_suffix(".csv.source.json").read_text())
        if meta["sha256"] != digest or meta["path"] != sources[label]["path"]:
            raise ValueError("Unexpected source metadata")
        sources[label]["url"] = meta["url"]
    heat, mae, why = thermal(coords, keys, t, fw)
    optical = smoke_rows(t, sources)
    audit = dict(
        heat_row=heat, smoke_rows=optical, thermal_mae_C=mae, excluded_probes=why,
        n_thermal_times=len(t), window_s=[0, 1800], sources=sources,
        thermal_prediction={"path": "source_data/" + PREDICTION, "sha256": sha256(prediction).hexdigest(),
                            "unit": "absolute degrees Celsius at each nominal FDS thermocouple location"},
        exporter=str(Path(__file__).relative_to(ROOT)), report=decks.REPORT,
        interpretation=[
            "Retrospective eighth non-fit trial, same facility. Neither a new training point nor a member of the original seven-case assessment; no refitting.",
            "Peak metric: maximum rise from each signal's own t=0 baseline, then mean over 59 valid coordinate-matched probes. MAEs use the full common 10 s clock; first average within each probe, then across probes.",
            "NIST SP 1013-1 Table E-1 flags Tree 4-9; the separately flagged Door-17 sensor is not a tree sensor. All Tree 2 levels fail the Table D-1 coordinate match.",
            "The reported raw thermocouple peaks are not a Tree 7 two-layer reduction. Figure 9-15 includes NRC18; Fig. 9-7 omits it and Table 9-3 gives no layer-height uncertainty for it. Table 9-2's -7/+6 C layer-temperature limits do not quantify this pooled peak statistic.",
            "Table 2-2 reports smoke escaping a wall/ceiling joint at 17 min, followed by water application at 18 min 30 s. The room model does not simulate this intervention; the full common window is retained.",
            "Smoke is one-metre optical transmittance, not plume footprint. V3 comes from its original sealed candidate forecast; the measured and FDS signals were independently reconstructed from the raw reference channels.",
        ],
    )
    dest = Path(out) / "source_data"
    dest.mkdir(exist_ok=True, parents=True)
    (dest / PREDICTION).write_bytes(prediction)
    (dest / SIDECAR).write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    return heat, optical, audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=smoke.OUT)
    args = p.parse_args()
    heat, optical, meta = build(args.out)
    print(json.dumps(dict(heat=heat, smoke=optical, thermal_mae_C=meta["thermal_mae_C"]), indent=2))
