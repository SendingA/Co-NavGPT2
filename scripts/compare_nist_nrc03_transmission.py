"""Compare the archived NIST/NRC Test 03 FDS and experimental smoke-transmission records."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://raw.githubusercontent.com/firemodels/"
SOURCES = {
    "experiment": (
        "exp/704e0d91f15088ae41c6a30a662a7524bf5ff4e8/NIST_NRC/NIST_NRC_Test_03_file_1.csv",
        "1a491f2d4fcfb39cfdff13ec3a0bfe6532b53afa7426289a36ca6463f0daeaeb"),
    "fds": (
        "out/882194950ce79028ece37ca425642227698654f5/NIST_NRC/NIST_NRC_03_devc.csv",
        "c76205d240c04eeab84b38e50e4b4bbfc19edc951b9cc252b9af827de02caf63"),
    "solver_version": (
        "out/882194950ce79028ece37ca425642227698654f5/NIST_NRC/NIST_NRC_03_git.txt",
        "09c7f54bef9f5c61eb51936ad48e0c218d9f75f05be0dcc3ea13defae393324a"),
    "input_deck": (
        "fds/c444053894debec107e7078c6c90c70ffaaf030c/Validation/NIST_NRC/FDS_Input_Files/NIST_NRC_03.fds",
        "b4b9a7f6f4dc1ca18e93bf04e698e6075ad2ca66aab6794069ba46e4083e509d"),
}


def inputs(directory):
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for role, (url_path, digest) in SOURCES.items():
        path = directory / Path(url_path).name
        if path.exists():
            blob = path.read_bytes()
        else:
            with urlopen(BASE + url_path, timeout=30) as response:
                blob = response.read()
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"Unexpected contents: {path}")
        if not path.exists():
            path.write_bytes(blob)
        paths[role] = path
    return paths


def series(path, column, has_units=False):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        units = next(rows) if has_units else None
        names = [v.strip() for v in next(rows)]
        i, j = names.index("Time"), names.index(column)
        if units and (units[i].strip(), units[j].strip()) != ("s", "%/m"):
            raise ValueError(f"Unexpected time or transmission unit: {path}")
        data = np.array([(float(row[i]), float(row[j])) for row in rows if row], dtype=float)
    t, y = data.T
    if not (np.all(np.isfinite(data)) and np.all(np.diff(t) > 0)
            and np.all((y >= 0) & (y < 110))):
        raise ValueError(f"Unexpected time, missing or invalid transmission: {path}")
    return t, y


def onset(t, y, threshold):
    below = y < threshold
    hits = np.flatnonzero(below[:-1] & below[1:] & np.isclose(np.diff(t), 10))
    return float(t[hits[0]]) if len(hits) else None


def figure(dest, t, y, et, ey, ft, fy, threshold, exp_on, fds_on):
    exp_color, sim_color = "#005878", "#c55528"
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.4, 4.4), gridspec_kw={"width_ratios": [1.5, 1]},
        layout="constrained")
    plot_end = t[-1]
    show_ref = et <= plot_end
    for ax in (left, right):
        ax.axvline(0, color="#8b9196", lw=0.85, zorder=0)
        ax.plot(et[show_ref], ey[show_ref], color=exp_color, lw=1.9, label="NIST measurement")
        ax.plot(ft, fy, color=sim_color, lw=1.8, ls="--", label="Archived FDS prediction")
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Time relative to ignition (s)")
    left.set(xlim=(0, plot_end), ylim=(0, 105), ylabel="Light transmission (% per metre)")
    left.set_title("Full comparison window", loc="left")
    left.legend(loc="upper right", frameon=False)
    right.set(xlim=(-62, 75), ylim=(74, 102.5))
    right.set_title("First sustained drop", loc="left")
    right.axhline(threshold, color="#555", lw=.9, ls=":")
    right.text(-58, threshold - .9, f"Onset threshold: {threshold:.2f} %/m",
               va="top", color="#454545", fontsize=8)
    near = (et >= -60) & (et <= 75)
    right.scatter(et[near], ey[near], color=exp_color, s=10, zorder=3)
    # Mark onsets on the actual 10-second comparison grid, not by visual interpolation.
    for start, col, label, yy, label_xy in [
        (exp_on, exp_color, "Measured", y, (58, 100.6)),
        (fds_on, sim_color, "FDS", np.interp(t, ft, fy), (4, 92)),
    ]:
        if start is not None:
            value = yy[t == start][0]
            right.scatter([start], [value], color=col, s=30, zorder=4)
            right.annotate(f"{label}: {start:g} s", (start, value), xytext=label_xy,
                           textcoords="data", ha="center", color=col, fontsize=8,
                           arrowprops={"arrowstyle": "-", "color": col, "lw": .8})
    fig.suptitle("NIST/NRC Test 03  |  Smoke transmission near the ceiling",
                 fontsize=14, weight="semibold")
    fig.savefig(dest / "transmission.png", dpi=180)
    fig.savefig(dest / "transmission.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "data/raw/nist_nrc_test03_transmission")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "outputs/validation/nist_nrc_test03_transmission")
    args = parser.parse_args()
    paths = inputs(args.data_dir)
    et, ey = series(paths["experiment"], "Trans. (%/m)")
    ft, fy = series(paths["fds"], "Trans", has_units=True)
    match = (et >= max(0, ft[0])) & (et <= ft[-1])
    t, y = et[match], ey[match]
    if not np.array_equal(t, np.arange(0, 1801, 10)):
        raise ValueError("Incomplete 0:10:1800 comparison grid")
    pred = np.interp(t, ft, fy)
    err = pred - y
    background = ey[et < 0]
    mean, sd = float(background.mean()), float(background.std(ddof=1))
    threshold = mean - 3 * sd
    eon, fon = onset(t, y, threshold), onset(t, pred, threshold)
    summary = {
        "case": "NIST/NRC Test 03, open door; near-ceiling transmission",
        "sources": {k: {"url": BASE + u, "sha256": h} for k, (u, h) in SOURCES.items()},
        "fds_build": paths["solver_version"].read_text().strip(),
        "experiment_column": "Trans. (%/m)", "fds_column": "Trans", "unit": "%/m",
        "alignment": "Measured timestamps in the common post-ignition window, linear interpolation of FDS; no time shift, smoothing, clipping or extrapolation.",
        "evaluated_window_s": [float(t[0]), float(t[-1])], "paired_samples": len(t),
        "baseline_window_s": [float(et.min()), float(et[et < 0][-1])],
        "baseline_samples": len(background), "baseline_mean": mean, "baseline_sample_sd": sd,
        "onset_rule": "First of two consecutive 10-second common-grid readings strictly below experimental preignition mean minus 3 sample standard deviations, for both curves.",
        "onset_threshold_pct_per_m": threshold, "measured_onset_s": eon, "fds_onset_s": fon,
        "onset_fds_minus_measured_s": fon-eon if fon is not None and eon is not None else None,
        "mae_pp": float(np.abs(err).mean()), "mean_bias_fds_minus_measured_pp": float(err.mean()),
        "scope": "Archived FDS vs experiment only; no FireWorld run, no camera or navigation validation.",
    }
    dest = args.output_dir
    dest.mkdir(exist_ok=True, parents=True)
    with (dest / "aligned_transmission.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "measured_pct_per_m", "fds_interp_pct_per_m", "fds_minus_measured_pp"])
        writer.writerows(zip(t, y, pred, err))
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    figure(dest, t, y, et, ey, ft, fy, threshold, eon, fon)
    print(f"{len(t)} paired points; measured/FDS onset {eon}/{fon} s; "
          f"MAE {summary['mae_pp']:.4f} pp; signed bias {err.mean():.4f} pp; output: {dest}")


if __name__ == "__main__":
    main()
