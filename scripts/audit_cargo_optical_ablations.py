"""Post-hoc fixed-input ablation, replay ceiling paths only; no fit or model selection."""
import copy
import csv
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.faa_resin_cases import get_case
from scripts.fit_cargo_layer import faa_free_volume_m3
from scripts.score_cargo_layer import CEILING, DEST, SEAL, digest, onset, verify
from utils.fire_world.calibrated_smoke import CompartmentSmoke
from utils.fire_world.fuel_optics import EMISSION, power_schedule_from_mass_loss, with_fuel_optics

ARMS = ("v1_material", "free_volume_only", "physical_extinction_only", "free_volume_and_extinction", "v2")


def load(p):
    return json.loads(p.read_text())


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    verify()
    old = load(DEST / "summary.json")
    if old["seal_sha256"] != digest(SEAL):
        raise RuntimeError("Primary scores came from a different prediction seal")
    cfg = ROOT / "configs/fire_world"
    fuel = load(cfg / "fuel_faa_standard_resin_v1.json")
    m = load(cfg / "cargo_layer_faa_v2.json")["material"]
    physical = m["mass_extinction_m2_per_kg"] * m["soot_yield_kg_per_kg"] / m["heat_of_combustion_mj_per_kg"]
    v1 = with_fuel_optics(load(cfg / "fixed_smoke_v1.json"), fuel)
    if not np.isclose(physical, 50.4):
        raise RuntimeError("Unexpected fuel basis")
    allrows = [r for r in read_csv(DEST / "aligned.csv")
               if r["case"] in ("2", "3") and r["channel"] in CEILING]
    result = {"scope":"Post-hoc, deterministic, no refit; previously replayed ceiling paths of Tests 2/3 only. All use identical primary mass loss, power, beam positions and 1-s observer clock. This is not a new holdout.",
              "seal_sha256":digest(SEAL), "aligned_sha256":digest(DEST / "aligned.csv"),
              "metric":"Equal mean over three ceiling beams, then both cases; bias = prediction minus measured transmission (%/m). Onset is first sustained <=90%/m for >=5 s, <=1.01-s gaps; errors on matched crossings only. Fwd-to-aft is t_aft minus t_fwd.",
              "v1_empirical_emission_m2_per_s_per_mw":v1["parameters"][EMISSION],
              "absolute_resin_emission_m2_per_s_per_mw":physical,
              "mechanism":"Free-volume substitution in the unmodified v1 equations multiplies BOTH E and passive opening exchange by Vbox/Vfree, preserving vertical reconstruction and straight-line delays. Extinction substitutes 7400*0.126/18.5 for E before any volume change. The further v2 difference groups layer storage, exchange and transit changes; their effects are not individually identifiable. The beam quadrature itself is unchanged.",
              "by_case":{}, "replay_ceiling":{}}
    for i in ("2","3"):
        c = get_case(i); t = c.times_s
        room = replace(c.inputs,source_schedule=power_schedule_from_mass_loss(c.mass_loss_schedule_kg_s, fuel))
        box = float(np.prod(np.diff(np.array(room.bounds_xyz_m).reshape(2,3),axis=0)))
        free = faa_free_volume_m3(c)
        gain = box/free
        fields = {}
        for name in ARMS[:-1]:
            cfg_arm = copy.deepcopy(v1)
            pp = cfg_arm["parameters"]
            if name in ("physical_extinction_only","free_volume_and_extinction"):
                pp[EMISSION] = physical
            if name in ("free_volume_only","free_volume_and_extinction"):
                pp[EMISSION] *= gain
                pp["passive_door_exchange_m_per_s"] *= gain
            fields[name] = CompartmentSmoke(room,cfg_arm,c.duration_s)
        current = result["by_case"][i] = {"Vbox_m3":box, "physical_free_m3":free, "Vbox_over_Vfree":gain}
        current["arms"] = {a:{} for a in ARMS}
        sealed = read_csv(DEST/f"test{i}_predictions.csv")
        case_measures = {}
        for ch in CEILING:
            rows = [r for r in allrows if r["case"] == i and r["channel"] == ch]
            official = [r for r in sealed if r["channel"] == ch]
            if not np.array_equal([float(r["time_s"]) for r in rows], t) or not all(r["common"]=="1" for r in rows):
                raise RuntimeError("The replay clock or availability mask changed")
            obs = np.array([float(r["observed"]) for r in rows])
            sol = np.array([float(r["fds"]) for r in rows])
            pred = {a:f.beam_percent(*c.beams[ch],t,n=10) for a,f in fields.items()}
            pred["v2"] = np.array([float(r["v2"]) for r in official])
            for a in ("v1_material","v2"):
                for series in (np.array([float(r[a]) for r in rows]),np.array([float(r[a]) for r in official])):
                    np.testing.assert_allclose(pred[a], series,rtol=0,atol=1e-9)
            actual = onset(t,obs); case_measures[ch] = actual
            for a, y in pred.items():
                cross = onset(t,y); err = y - obs
                current["arms"][a][ch] = {"mae_pp":float(np.abs(err).mean()),"bias_pp":float(err.mean()),
                    "fds_mae_pp":float(np.abs(y-sol).mean()),"predicted_onset_s":cross,
                    "onset_abs_error_s":None if actual is None or cross is None else abs(cross-actual)}
        current["observed_onsets_s"] = case_measures
        current["observed_front_to_aft_s"] = case_measures["LT_Aft"] - case_measures["LT_Fwd"]
        for a, chrows in current["arms"].items():
            f, z = (chrows[k]["predicted_onset_s"] for k in ("LT_Fwd","LT_Aft"))
            measures = lambda k: [d[k] for d in chrows.values() if d[k] is not None]
            macro = {k:float(np.mean(measures(k))) if measures(k) else None
                     for k in ("mae_pp","bias_pp","fds_mae_pp","onset_abs_error_s")}
            macro.update(n_onset_hits=len(measures("onset_abs_error_s")),n_beams=len(CEILING),
                         predicted_front_to_aft_s=z-f if f is not None and z is not None else None)
            if a in ("v1_material","v2"):
                base = old["by_case"][i]["ceiling"][a]
                for k in ("mae_pp","bias_pp","onset_abs_error_s","fds_mae_pp"):
                    np.testing.assert_allclose(macro[k], base[k],rtol=0,atol=1e-9)
                assert macro["n_onset_hits"] == base["onset_counts"]["hit"]
            current["arms"][a] = {"case_mean":macro,"beams":chrows}
    for a in ARMS:
        means = [d["arms"][a]["case_mean"] for d in result["by_case"].values()]
        agg = {k:float(np.mean([v[k] for v in means if v[k] is not None])) if any(v[k] is not None for v in means) else None
               for k in ("mae_pp","bias_pp","fds_mae_pp","onset_abs_error_s")}
        agg.update(n_beams=sum(v["n_beams"] for v in means),n_onset_hits=sum(v["n_onset_hits"] for v in means),
                   front_to_aft_predicted_s={i:v["arms"][a]["case_mean"]["predicted_front_to_aft_s"] for i,v in result["by_case"].items()})
        result["replay_ceiling"][a] = agg
    out = DEST / "mechanisms.json"
    payload = json.dumps(result,indent=2,allow_nan=False)+"\n"
    if not out.exists():
        with out.open("x") as f:
            f.write(payload)
    elif out.read_text() != payload:
        raise RuntimeError("Refusing to replace an existing different mechanism diagnostic")
    print(json.dumps(result["replay_ceiling"],indent=2))


if __name__ == "__main__":
    main()
