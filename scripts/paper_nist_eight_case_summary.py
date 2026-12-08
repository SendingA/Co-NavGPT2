"""Export the eight non-fit NRC room trials and one equal-trial mean, in physical units.

Temperature peaks are maxima of the rise from t=0 at each matched probe, averaged
within a trial. Temperature and transmission MAEs are from the time histories
against experiment; they are not differences of peaks or of trial means.
T90 is the first of two consecutive 10 s readings at or below 90 %/m.
Counts describe support for a single trial and are blank on the macro row.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper_figures/nist_physics_comparison_v1"
V4 = ROOT / "outputs/validation/fireworld_physics_v4"
CASES = ("01", "07", "08", "13", "09", "14", "15", "18")
SOURCES = ("Experiment", "FDS", "FireWorld")
MODELS = SOURCES[1:]


def released(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unrecognized source release: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def unique(rows, *fields):
    index = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        if key in index:
            raise ValueError(f"Duplicate row: {key}")
        index[key] = row
    return index


def build(figure_dir=PAPER):
    data = Path(figure_dir) / "source_data"
    ext = json.loads((data / "nrc18_extension.json").read_text(encoding="utf-8"))
    heat = released(PAPER / "source_data/fig1_heat_case_peaks.csv",
                    "858a49a187fd9e69935aba8c29c9222cfc6aecb3fe50b2425845dd2d8c833c90")
    smoke = released(PAPER / "source_data/fig2_smoke_data.csv",
                     "08f083fa2bc77b0e0e87b7eb48610ebb07d14c2a6edc4f50d3149793c789c160")
    hr = unique(heat + [ext["heat_row"]], "case")
    sr = unique(smoke + ext["smoke_rows"], "case", "source")
    if set(hr) != {(c,) for c in CASES} or set(sr) != {(c, m) for c in CASES for m in SOURCES}:
        raise ValueError("Heat and optical comparisons must have exactly the same eight trials")
    hs = unique(released(V4 / "heat_joint/case_scores.csv",
                         "284fb59aea2ee32047a062f1d63b4ee6064fd96b802128b5674cd28976864969"), "case", "model")
    ss = unique((r for r in released(V4 / "smoke/beam_metrics.csv",
                    "0e046a113206325901626b2bc2d951d193574a52e92b3a9191484b9a8ba452fb")
                 if r["campaign"] == "NRC" and r["channel"] == "Trans" and r["window"] == "full"),
                "case", "model")
    rows = []
    for c in CASES:
        h = hr[c,]
        e = sr[c, "Experiment"]
        door = "closed" if c in CASES[:4] else "open"
        n, k = int(h["n_probes"]), int(e["n_common_readings"])
        if h["door"] != door or n <= 0 or k <= 0:
            raise ValueError(f"Invalid trial metadata: {c}")
        r = dict(case=c, door=door, n_temperature_probes=n, n_common_optical_readings=k)
        for m in SOURCES:
            s = sr[c, m]
            if s["door"] != door or s["beam"] != "Trans" or int(s["n_common_readings"]) != k:
                raise ValueError(f"Optical support differs for {c}/{m}")
            r[f"{m}_mean_probe_peak_temperature_rise_C"] = float(h[f"{m.lower()}_peak_rise_C"])
        for m in MODELS:
            if c == "18":
                mae = ext["thermal_mae_C"][m]
            else:
                score = hs[c, "joint_03_02" if m == "FireWorld" else "FDS"]
                mae = score["mae_c"]
                if int(score["n_probes"]) != n or not math.isclose(
                        float(score["predicted_peak_rise_c"]), r[f"{m}_mean_probe_peak_temperature_rise_C"]):
                    raise ValueError(f"Different heat support or peak: {c}/{m}")
            r[f"{m}_temperature_curve_MAE_C"] = float(mae)
        for m in SOURCES:
            r[f"{m}_mean_1m_transmittance_pct"] = float(sr[c, m]["mean_1m_transmittance_pct"])
        for m in MODELS:
            opt = ss[c, "v3" if m == "FireWorld" else "fds"]
            if opt["onset_class"] != "hit" or int(opt["n"]) != k:
                raise ValueError(f"Unmatched optical support or onset: {c}/{m}")
            r[f"{m}_1m_transmittance_curve_MAE_pp"] = float(opt["mae_pp"])
        for m in SOURCES:
            r[f"{m}_sustained_T90_s"] = float(sr[c, m]["sustained_t90_s"])
        for m in MODELS:
            opt = ss[c, "v3" if m == "FireWorld" else "fds"]
            pred, obs = r[f"{m}_sustained_T90_s"], r["Experiment_sustained_T90_s"]
            ae = abs(pred - obs)
            if (pred, obs, ae) != tuple(float(opt[key]) for key in
                                        ("predicted_onset_s", "observed_onset_s", "timing_abs_error_s")):
                raise ValueError(f"T90 mismatch: {c}/{m}")
            r[f"{m}_T90_abs_error_s"] = ae
        rows.append(r)
    macro = dict(case="equal_case_mean", door="", n_temperature_probes="", n_common_optical_readings="")
    for key in rows[0].keys() - macro.keys():
        vals = [r[key] for r in rows]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Missing or non-finite {key}")
        macro[key] = fmean(vals)
    rows.append(macro)
    path = data / "eight_case_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figure-dir", type=Path, default=PAPER,
                   help="Directory that contains source_data/nrc18_extension.json and receives the summary")
    print(build(p.parse_args().figure_dir))
