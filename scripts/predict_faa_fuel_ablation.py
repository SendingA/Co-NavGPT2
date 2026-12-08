"""Generate/lock paired FAA predictions from static inputs, never from observations."""
import argparse
import csv
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.faa_resin_cases import CASES, CHANNELS, HOLDOUT, STATIC, get_case
from utils.fire_world.calibrated_smoke import CompartmentSmoke
from utils.fire_world.fuel_optics import EMISSION, power_schedule_from_mass_loss, with_fuel_optics

DEST = ROOT / "outputs/validation/faa_fuel_ablation_v1"
PROFILE = ROOT / "configs/fire_world/fixed_smoke_v1.json"
FUEL = ROOT / "configs/fire_world/fuel_faa_standard_resin_v1.json"
FIELD = ROOT / "utils/fire_world/calibrated_smoke.py"
SEAL = DEST / "predictions_seal.json"
FROZEN = {PROFILE: "a3921d21642f6eba0c114992f7dd56a3e323f99053211c1a226e75babecb471d",
          FIELD: "62e1efd13025e006ac79df142c26332925d34642832c9c53a67a15a2b2d68f20"}
ARMS = ("generic", "yield_only", "material")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def formatted(obj):
    return json.dumps(obj, indent=2, allow_nan=False) + "\n"


def save_identical_or_new(path, content):
    raw = content.encode("utf-8")
    if path.exists() and path.read_bytes() == raw:
        return
    with path.open("xb") as f:
        f.write(raw)


def predict():
    if SEAL.exists():
        raise SystemExit("Predictions already sealed. To rescore, use score_faa_fuel_ablation.py.")
    if any(p.suffix.lower() == ".csv" for p in STATIC.glob("*")):
        raise SystemExit("Pre-seal raw-data directory already contains outcome CSVs.")
    if not (DEST / "protocol.json").is_file() or any(digest(p) != h for p, h in FROZEN.items()):
        raise RuntimeError("Protocol missing or frozen NRC model has changed")
    baseline = json.loads(PROFILE.read_text())
    fuel = json.loads(FUEL.read_text())
    profiles = {"generic": baseline, "yield_only": with_fuel_optics(baseline, fuel, "yield_only"),
                "material": with_fuel_optics(baseline, fuel, "energy_normalized")}
    meta = {"cases": {}, "arms": {}, "dt_s": 0.5, "points_per_beam": 10,
            "observer": "native continuous smoke-only quadrature; % transmission per metre",
            "held_out": list(HOLDOUT)}
    for name, profile in profiles.items():
        changed = {k for k in baseline["parameters"] if baseline["parameters"][k] != profile["parameters"][k]}
        if changed != (set() if name == "generic" else {EMISSION}) or profile["fixed"] != baseline["fixed"]:
            raise ValueError("Transport, stratification or sensor changed")
        meta["arms"][name] = {"emission_m2_per_s_per_mw": profile["parameters"][EMISSION],
                              "source_factor": profile["parameters"][EMISSION]/baseline["parameters"][EMISSION]}
    for i in CASES:
        c = get_case(i)
        h = fuel["fuel"]["heat_of_combustion_mj_per_kg"]
        y = fuel["fuel"]["soot_yield_kg_per_kg"]
        schedule = power_schedule_from_mass_loss(c.mass_loss_schedule_kg_s, fuel)
        if not all(np.isclose(p/h*y, m*y, rtol=1e-12, atol=0) and t == u
                   for (t, p), (u, m) in zip(schedule, c.mass_loss_schedule_kg_s)):
            raise ValueError("Inconsistent mass/energy basis")
        common = replace(c.inputs, source_schedule=schedule)
        per_arm = {}
        for name, profile in profiles.items():
            field = CompartmentSmoke(common, profile, c.duration_s, dt_s=meta["dt_s"])
            per_arm[name] = np.array([field.beam_percent(*c.beams[ch], c.times_s, n=meta["points_per_beam"])
                                      for ch in CHANNELS])
        cube = np.stack([per_arm[name] for name in ARMS])
        if (not np.isfinite(cube).all() or cube.min() < 0 or cube.max() > 100
                or np.any(np.diff(cube, axis=0) > 1e-10)):
            raise ValueError("Invalid transmission or reversed source-strength ordering")
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(("time_s", "channel", *ARMS))
        for j, t in enumerate(c.times_s):
            for k, ch in enumerate(CHANNELS):
                writer.writerow((int(t), ch, *(format(per_arm[name][k, j], ".12f") for name in ARMS)))
        save_identical_or_new(DEST / f"test{i}_predictions.csv", buf.getvalue())
        meta["cases"][i] = {"description": c.description, "role": "holdout" if i in HOLDOUT else "diagnostic",
                            "bounds_xyz_m": common.bounds_xyz_m, "source_xyz_m": common.source_xyz_m,
                            "passive_area_m2": common.door_area_m2, "beams_m": c.beams,
                            "mass_loss_kg_s": c.mass_loss_schedule_kg_s, "power_mw_all_arms": schedule,
                            "peak_power_kw": 1000 * max(v for _, v in schedule),
                            "archived_fds_heat_mj_kg": c.heat_mj_kg, "deck_sha256": c.deck_sha256}
    save_identical_or_new(DEST / "prediction_inputs.json", formatted(meta))


def seal():
    predict()  # verifies regenerated bytes of every staged prediction before locking
    fixed = [Path(__file__).resolve(), ROOT / "scripts/score_faa_fuel_ablation.py",
             ROOT / "scripts/faa_resin_cases.py", ROOT / "utils/fire_world/fuel_optics.py",
             PROFILE, FIELD, FUEL, DEST / "protocol.json", DEST / "prediction_inputs.json"]
    fixed += [get_case(i).deck_path for i in CASES] + [DEST / f"test{i}_predictions.csv" for i in CASES]
    info = {"sealed_utc": datetime.now(timezone.utc).isoformat(), "cases": list(CASES), "holdouts": list(HOLDOUT),
            "files": {str(p.relative_to(ROOT)): digest(p) for p in fixed}}
    save_identical_or_new(SEAL, formatted(info))
    print("Sealed", len(fixed), "files at", info["sealed_utc"], "manifest SHA-256", digest(SEAL))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["predict", "seal"])
    args = parser.parse_args()
    (predict if args.action == "predict" else seal)()
