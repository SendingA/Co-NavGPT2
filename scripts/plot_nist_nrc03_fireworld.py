"""Overlay the independent FireWorld beam run on the frozen Test 03 measurement/FDS comparison.

From the repo root, after producing outputs/validation/nist_nrc_test03_fireworld/fireworld_beam.csv:
    python scripts/plot_nist_nrc03_fireworld.py

This analysis reads the already-aligned experimental/FDS baseline without modifying it.
The independent prediction must be in % transmission per metre at 0:10:1800 s.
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
BASELINE = ROOT / "outputs/validation/nist_nrc_test03_transmission"
DEST = ROOT / "outputs/validation/nist_nrc_test03_fireworld"


def columns(path, names):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not set(names).issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing one of {names}: {path}")
        data = np.asarray([[float(row[name]) for name in names] for row in reader])
    if data.shape != (181, len(names)) or not np.isfinite(data).all():
        raise ValueError(f"Expected 181 complete, finite samples: {path}")
    if not np.array_equal(data[:, 0], np.arange(0, 1801, 10)):
        raise ValueError(f"Expected the exact ordered 0:10:1800 s grid: {path}")
    return data.T


def metrics(t, pred, exp, threshold, measured_onset):
    diff = pred - exp
    i = int(np.argmax(np.abs(diff)))
    first = onset(t, pred, threshold)
    return {
        "mae_pp": float(np.abs(diff).mean()),
        "mean_bias_model_minus_measured_pp": float(diff.mean()),
        "onset_s": first,
        "onset_model_minus_measured_s": (None if first is None else first - measured_onset),
        "max_abs_error_pp": abs(float(diff[i])), "time_of_max_abs_error_s": float(t[i]),
        "measured_at_max_error_pct_per_m": float(exp[i]),
        "predicted_at_max_error_pct_per_m": float(pred[i]),
        "range_pct_per_m": [float(pred.min()), float(pred.max())],
    }


def plot(t, exp, fds, fw, stats, dest):
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8.6, 5.9), sharex=True, layout="constrained",
        gridspec_kw={"height_ratios": (1.7, 1)})
    colors = {"NIST": "#005878", "FDS": "#c55528", "FireWorld": "#6d4d9a"}
    styles = {"NIST": "-", "FDS": "--", "FireWorld": "-."}
    arrivals = [stats["measured_onset_s"], stats["fds"]["onset_s"], stats["fireworld"]["onset_s"]]
    for (name, arr), hit in zip([("NIST", exp), ("FDS", fds), ("FireWorld", fw)], arrivals):
        label = f"{name}: " + (f"onset {hit:g} s" if hit is not None else "no onset by 1800 s")
        line = dict(color=colors[name], ls=styles[name], lw=1.75)
        top.plot(t, arr, label=label, **line)
        if hit is not None:
            top.scatter(hit, arr[t == hit][0], s=25, color=colors[name], zorder=4)
        if name != "NIST":
            bottom.plot(t, arr-exp, **line)
    top.set(ylim=(0, 106), ylabel="Transmission (% per metre)")
    top.axhline(stats["onset_threshold_pct_per_m"], color="#999999", ls=":", lw=.85, zorder=0)
    top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.025), frameon=False,
               ncol=3, fontsize=9, handlelength=2.8)
    bottom.axhline(0, color="#525252", lw=.9, zorder=0)
    bottom.set(ylabel="Model minus NIST\n(percentage points)", xlabel="Time from ignition (s)",
               xlim=(0, 1800), xticks=np.arange(0, 1801, 300))
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.16)
    fig.suptitle("NIST/NRC Test 03  |  Near-ceiling light transmission", fontsize=14,
                 fontweight="semibold")
    fig.savefig(dest / "transmission_three_way.png", dpi=190)
    fig.savefig(dest / "transmission_three_way.pdf")
    plt.close(fig)


def comparison(baseline, beam, dest):
    baseline, beam, dest = baseline.resolve(), beam.resolve(), dest.resolve()
    for guarded in (baseline, BASELINE.resolve()):
        if dest == guarded or guarded in dest.parents:
            raise ValueError("Choose a separate output directory; the baseline is read-only.")
    outfiles = ("aligned_three_way.csv", "comparison_summary.json",
                "transmission_three_way.png", "transmission_three_way.pdf")
    if any((dest / name).is_symlink() or (dest / name) == beam for name in outfiles):
        raise ValueError("An output aliases an input or is a symlink.")
    summary_file = baseline / "summary.json"
    ref = json.loads(summary_file.read_text())
    base_csv = baseline / "aligned_transmission.csv"
    t, exp, fds, archived_diff = columns(base_csv, ["time_s", "measured_pct_per_m",
                                                   "fds_interp_pct_per_m", "fds_minus_measured_pp"])
    tfw, fw = columns(beam, ["time_s", "fireworld_pct_per_m"])
    if not np.array_equal(t, tfw) or np.min(fw) < 0 or np.max(fw) > 100 + 1e-9:
        raise ValueError("Misaligned timestamps or nonphysical FireWorld transmission.")
    threshold = ref["onset_threshold_pct_per_m"]
    measured_onset = onset(t, exp, threshold)
    if (ref["unit"] != "%/m" or measured_onset != ref["measured_onset_s"] or
            measured_onset is None or not np.allclose(fds-exp, archived_diff, rtol=0, atol=1e-10)):
        raise ValueError("Experimental reference or frozen FDS reference did not reproduce.")
    fds_stats = metrics(t, fds, exp, threshold, measured_onset)
    if (fds_stats["onset_s"] != ref["fds_onset_s"]
            or abs(fds_stats["mae_pp"]-ref["mae_pp"]) > 1e-10
            or abs(fds_stats["mean_bias_model_minus_measured_pp"]
                   - ref["mean_bias_fds_minus_measured_pp"]) > 1e-10):
        raise ValueError("FDS results no longer reproduce the frozen baseline.")
    recorded = {}
    for name, path in [("baseline_csv", base_csv), ("baseline_summary", summary_file),
                       ("independent_fireworld_beam", beam)]:
        recorded[name] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    result = {
        "case": ref["case"], "unit": "%/m", "paired_samples": len(t),
        "evaluated_window_s": [float(t.min()), float(t.max())], "sampling_interval_s": 10,
        "alignment": "Use the frozen measurement/FDS alignment and native FireWorld samples, with no temporal or amplitude adjustment.",
        "onset_rule": ref["onset_rule"], "onset_threshold_pct_per_m": threshold,
        "measured_onset_s": measured_onset,
        "onset_note": "A null model onset means no qualifying two-sample drop in this window; no numeric timing error is assigned.",
        "baseline_mean": ref["baseline_mean"], "baseline_sample_sd": ref["baseline_sample_sd"],
        "baseline_window_s": ref["baseline_window_s"], "baseline_samples": ref["baseline_samples"],
        "fds": fds_stats, "fireworld": metrics(t, fw, exp, threshold, measured_onset),
        "sources": ref["sources"], "fds_build": ref["fds_build"], "inputs": recorded,
        "scope": "One single open-door case, one optical line of sight. FireWorld is compared as a native proxy; this does not validate RGB-D sensors or navigation.",
    }
    with beam.open(newline="") as f:
        has_trap = "fireworld_trapezoid_pct_per_m" in next(csv.reader(f))
    if has_trap:
        _, trap = columns(beam, ["time_s", "fireworld_trapezoid_pct_per_m"])
        if trap.min() < 0 or trap.max() > 100 + 1e-9:
            raise ValueError("Nonphysical diagnostic FireWorld transmission.")
        result["quadrature_diagnostic_only"] = {
            "description": "Trapezoidal endpoint weights along the same beam in the same native fields. Sensitivity check only; not the primary prediction or a second simulation.",
            "source_column": "fireworld_trapezoid_pct_per_m",
            "vs_measurement": metrics(t, trap, exp, threshold, measured_onset),
            "max_abs_change_vs_primary_pp": float(np.max(np.abs(trap - fw))),
        }
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "aligned_three_way.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "measured_pct_per_m", "fds_interp_pct_per_m",
                         "fireworld_pct_per_m", "fds_minus_measured_pp", "fireworld_minus_measured_pp"])
        writer.writerows(zip(t, exp, fds, fw, fds-exp, fw-exp))
    (dest / "comparison_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot(t, exp, fds, fw, result, dest)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline-dir", type=Path, default=BASELINE)
    cli.add_argument("--fireworld-csv", type=Path, default=DEST / "fireworld_beam.csv")
    cli.add_argument("--output-dir", type=Path, default=DEST)
    args = cli.parse_args()
    result = comparison(args.baseline_dir, args.fireworld_csv, args.output_dir)
    print(json.dumps({m: result[m] for m in ("fds", "fireworld")}, indent=2))


if __name__ == "__main__":
    main()
