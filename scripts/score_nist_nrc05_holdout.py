"""Score NIST/NRC Test 05 ONLY AFTER the native simulation is locked.

Usage: python scripts/score_nist_nrc05_holdout.py --prediction-sha256 <pre-unblinding SHA-256>
No network access; no transformation of the independent prediction or refitting.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .compare_nist_nrc03_transmission import onset
else:
    from compare_nist_nrc03_transmission import onset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/nist_nrc_test05_transmission"
OUT = ROOT / "outputs/validation/nist_nrc_test05_fireworld"
BASE03 = ROOT / "outputs/validation/nist_nrc_test03_transmission"
EARLY, LATE = (0, 300), (1200, 1800)


def sha(p):
    with p.open("rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load_columns(path, names, units=None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        uu = next(rows) if units else None
        heads = [s.strip() for s in next(rows)]
        ii = [heads.index(name) for name in names]
        if units and [uu[i].strip() for i in ii] != units:
            raise ValueError(f"{path}: expected units {units}.")
        def number(value):
            value = value.strip()
            if value.upper() in {"", "NA", "N/A", "NAN", "NULL", "-"}:
                return np.nan
            return float(value)
        rec = np.asarray([[number(row[i]) for i in ii] for row in rows if row])
    if (len(rec) < 2 or not np.isfinite(rec[:, 0]).all()
            or not (np.diff(rec[:, 0]) > 0).all()):
        raise ValueError(f"{path}: invalid or unordered timestamps.")
    return rec.T


def valid(x):
    # Preserve slight excursions above 100% from baseline noise. The extra
    # margin matches the pilot; 999/-999, missing cells, etc. cannot be %/m.
    return np.isfinite(x) & (x >= 0) & (x < 110)


def arrivals(t, curves, threshold):
    hit = {k: None if threshold is None else onset(t, v, threshold) for k, v in curves.items()}
    return {"threshold_pct_per_m": threshold, "time_s": hit,
            "model_minus_observed_s": {k: None if h is None or hit["experiment"] is None
                                       else h-hit["experiment"]
                                       for k, h in hit.items() if k != "experiment"}}


def phase(t, err, lo, hi):
    ix = (t >= lo) & (t <= hi)
    if not ix.any():
        return {"window_s_requested": [lo,hi], "n": 0, "mean_bias_pp": None}
    sub = err[ix]
    return {"window_s_requested": [lo, hi], "window_s_scored": [float(t[ix][0]), float(t[ix][-1])],
            "n": int(ix.sum()), "mean_bias_pp": float(sub.mean()),
            "mae_pp": float(np.abs(sub).mean()), "positive_error_count": int((sub > 0).sum()),
            "negative_error_count": int((sub < 0).sum())}


def metrics(t, exp, pred):
    err = pred - exp
    i = int(np.argmax(np.abs(err)))
    a,b = phase(t, err, *EARLY),phase(t, err, *LATE)
    return {"mae_pp": float(np.abs(err).mean()), "mean_bias_model_minus_measured_pp": float(err.mean()),
            "max_abs_error_pp": float(abs(err[i])), "max_abs_error_time_s": float(t[i]),
            "measured_at_max_error_pct_per_m": float(exp[i]), "predicted_at_max_error_pct_per_m": float(pred[i]),
            "early": a, "late": b,
            "early_positive_late_negative_mean_bias": (
                None if not a["n"] or not b["n"] else bool(a["mean_bias_pp"] > 0 > b["mean_bias_pp"]))}


def plot(dest, t, obs, fds, fw, threshold, hits):
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(8.7, 6.0),
                                     gridspec_kw={"height_ratios": [1.7, 1]}, layout="constrained")
    # Don't draw a fictitious line through gaps, should any reference samples be unavailable.
    gaps = np.flatnonzero(np.diff(t) > 10 + 1e-6) + 1
    xp = np.insert(t, gaps, np.nan)
    for k, label, vals, color, style in [
            ("experiment", "NIST", obs, "#005878", "-"),
            ("fds", "FDS", fds, "#c55528", "--"),
            ("fireworld", "FireWorld", fw, "#6d4d9a", "-.")]:
        if threshold is None:
            subtitle = "onset not assessed"
        else:
            subtitle = f"onset {hits[k]:g} s" if hits[k] is not None else "onset not observed"
        opts = dict(color=color, ls=style, lw=1.8)
        top.plot(xp, np.insert(vals, gaps, np.nan), label=f"{label}: {subtitle}", **opts)
        if hits[k] is not None:
            top.scatter(hits[k], vals[t == hits[k]][0], color=color, s=25, zorder=4)
        if k != "experiment":
            bottom.plot(xp, np.insert(vals-obs, gaps, np.nan), **opts)
    if threshold is not None:
        top.axhline(threshold, color="#999999", lw=0.8, ls=":", zorder=0)
    top.set(ylabel="Transmission (% per metre)", ylim=(0, max(106, obs.max()+2)))
    top.legend(loc="upper center", bbox_to_anchor=(0.5,-0.025), ncol=3, fontsize=8.7, frameon=False)
    bottom.axhline(0, lw=.9, color="#555")
    for label, (lo, hi) in [("Early", EARLY), ("Late", LATE)]:
        lo, hi = max(t[0], lo), min(t[-1], hi)
        if hi > lo:
            bottom.axvspan(lo, hi, color="#647983", alpha=.09, lw=0, zorder=0)
            bottom.text((lo+hi)/2, .965, label, ha="center", va="top",
                        transform=bottom.get_xaxis_transform(), fontsize=8, color="#46535A")
    bottom.set(xlabel="Time from ignition (s)", ylabel="Model minus NIST\n(percentage points)",
               xlim=(t[0], t[-1]))
    for ax in (top,bottom):
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("NIST/NRC Test 05  |  Held-out near-ceiling smoke transmission",
                 fontsize=14, fontweight="semibold")
    fig.savefig(dest / "transmission_three_way.png", dpi=190)
    fig.savefig(dest / "transmission_three_way.pdf")
    plt.close(fig)


def score(experiment, archive, beam, frozen03, dest, locked_sha):
    if sha(beam) != locked_sha:
        raise ValueError("Native beam hash differs from the externally recorded prediction lock")
    et, ey = load_columns(experiment, ["Time", "Trans. (%/m)"])
    ft, fy = load_columns(archive, ["Time", "Trans"], ["s", "%/m"])
    bt, by, trap = load_columns(beam, ["time_s", "fireworld_pct_per_m", "fireworld_trapezoid_pct_per_m"])
    if not (np.all(valid(by) & (by <= 100.000001) & valid(trap) & (trap <= 100.000001))
            and np.isclose(np.diff(bt),10).all()):
        raise ValueError("Invalid/missing native prediction samples.")
    fixed03 = float(json.loads(frozen03.read_text())["onset_threshold_pct_per_m"])
    baseline = (et < 0) & valid(ey)
    bg = ey[baseline]
    mean = float(bg.mean()) if len(bg) else None
    sd = float(bg.std(ddof=1)) if len(bg) > 1 else None
    threshold = mean - 3*sd if sd is not None and sd > 0 and np.ptp(bg) > 0 else None
    match = (et >= max(0,bt[0],ft[0])) & (et <= min(1800,ft[-1],bt[-1])) & np.isin(et,bt)
    # Invalid FDS readings are encoded as NaN before interpolation so an invalid
    # original or either adjacent invalid bracket cannot be bridged.
    yfds = np.interp(et[match], ft, np.where(valid(fy), fy, np.nan))
    good = valid(ey[match]) & valid(yfds)
    t, obs, fds = et[match][good], ey[match][good], yfds[good]
    if len(t) < 2:
        raise ValueError("No usable common postignition series for Test 05.")
    indices = np.searchsorted(bt, t)
    fw, trap = by[indices], trap[indices]
    curves = {"experiment": obs, "fds": fds, "fireworld": fw}
    primary = arrivals(t, curves, threshold)
    h, hd = primary["time_s"], primary["model_minus_observed_s"]
    results = {k: {**metrics(t, obs, curve), "onset_s": h[k], "onset_model_minus_measured_s": hd[k]}
               for k, curve in (("fds",fds),("fireworld",fw))}
    diag = arrivals(t, {"experiment":obs, "fireworld_trapezoid":trap}, threshold)
    report = {
        "case": "NIST/NRC Test 05", "unit": "%/m", "sampling_interval_s": 10,
        "paired_samples": len(t), "evaluated_window_s": [float(t[0]),float(t[-1])],
        "native_prediction_preunblinding_sha256": locked_sha,
        "inputs_sha256": {p.name:sha(p) for p in (experiment,archive,beam,frozen03)},
        "alignment": "No shifts, amplitude adjustment or extrapolation. Native and experimental samples must have the same timestamp. FDS interpolated linearly within record.",
        "excluded_unusable_paired_timestamps_s": et[match][~good].tolist(),
        "unavailable_measured_timestamps_within_evaluated_grid_s": np.setdiff1d(bt[(bt >= t[0]) & (bt <= t[-1])],t).tolist(),
        "preignition_measured": {"times_s": et[baseline].tolist(),"values_pct_per_m": bg.tolist(),
            "excluded_time_s":et[(et < 0) & ~valid(ey)].tolist(), "mean": mean,"sample_sd":sd},
        "onset_rule": "First of two consecutive 10-second samples strictly below mean minus 3 sample SD of valid preignition experimental readings. With fewer than two readings or zero spread, no primary threshold is inferred. Secondarily report frozen Test 03 cutoff.",
        "primary_onset": primary, "onset_threshold_pct_per_m": threshold, "measured_onset_s":h["experiment"],
        "sensitivity_fixed_test03_onset": arrivals(t, curves, fixed03),
        **results,
        "quadrature_diagnostic_only": {"description":"Same simulated fields with geometric trapezoid endpoint weighting, not a second run or primary score.",
                                     "metrics":metrics(t,obs,trap),"onset":diag},
        "spot_checks": [{k:float(v) for k,v in zip(("time_s","measured","fds","fireworld"),row)}
                        for row in zip(t,obs,fds,fw) if row[0] in (40,170,280,300,1200,1800,t[-1])],
        "scope": "One measured optical path, not validation of navigation or RGB-D; percentage points refer to differences in transmission percent per metre."
    }
    dest.mkdir(exist_ok=True, parents=True)
    with (dest/"aligned_three_way.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["time_s","measured_pct_per_m","fds_interp_pct_per_m","fireworld_pct_per_m",
                         "fds_minus_measured_pp","fireworld_minus_measured_pp","fireworld_trapezoid_diagnostic_pct_per_m"])
        writer.writerows(zip(t,obs,fds,fw,fds-obs,fw-obs,trap))
    (dest/"comparison_summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    plot(dest,t,obs,fds,fw,threshold,h)
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prediction-sha256",required=True)
    args=p.parse_args()
    result=score(DATA/"NIST_NRC_Test_05_file_1.csv", DATA/"NIST_NRC_05_devc.csv",
                 OUT/"fireworld_beam.csv",BASE03/"summary.json",OUT,args.prediction_sha256)
    print(json.dumps({k:result[k] for k in ("paired_samples","primary_onset","fds","fireworld")},indent=2))
