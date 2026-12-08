"""Render the manuscript heat panels from the locked retrospective NRC comparison."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import evaluate_heat_joint_v4 as joint
from scripts.score_multiphysics_heat import get_data, PHYSICAL_XY
from scripts.paper_nist_style import configure, save, ROOT, OUT, STYLES, CASES
import matplotlib.pyplot as plt

SERIES = ("Experiment", "FDS", "FireWorld")
PEAK_KEYS = ("experiment_peak_rise_C", "fds_peak_rise_C", "fireworld_peak_rise_C")
TRACE_KEYS = ("experiment_rise_C", "fds_rise_C", "fireworld_rise_C")
TRACE_PROBE = (1, 10)  # fixed for every case; not selected by fit or error
COHORT = ("01", "07", "08", "13", "09", "14", "15")


def _csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def _data():
    if tuple(CASES) != COHORT:
        raise ValueError("Heat cohort/order must match the seven locked non-fit trials")
    locks = json.loads((joint.OUT / "prediction_lock.json").read_text())
    sources = json.loads((joint.OUT / "decision.json").read_text())["sources"]
    if joint.base.sha(joint.PROFILE) != locks["profile_sha256"]:
        raise ValueError("Not the locked joint thermal profile")
    with (joint.OUT / "case_scores.csv").open() as f:
        ref = {(r["case"], r["model"]): r for r in csv.DictReader(f)}
    with (joint.OUT / "per_probe_scores.csv").open() as f:
        pp = {(r["case"], int(r["tree"]), int(r["level"]), r["model"]): r for r in csv.DictReader(f)
              if r["case"] in COHORT and r["model"] in ("joint_03_02", "FDS")}
    case_rows, height_rows, trace_rows = [], [], []
    for c in COHORT:
        cfg, xyz, _, t = joint.inputs(c); ks = list(xyz)
        fp = joint.file_for(c).with_name(f"NIST_NRC_{c}_devc.csv")
        vp = joint.OUT / f"prediction_{c}.csv"
        for path, digest in [
            (joint.file_for(c), sources[c]["exp"]["sha256"]), (fp, sources[c]["fds"]["sha256"]),
            (cfg.deck_path, locks["cases"][c]["deck_sha256"]), (vp, locks["cases"][c]["output_sha256"]),
        ]:
            if joint.base.sha(path) != digest: raise ValueError(f"Hash mismatch: {path}")
        # Uses archived inclusion, report D-1 coordinates and E-1 quality masks.
        exp, good = joint.obs(c, xyz, t)
        tf, fds = get_data(fp, ks, "FDS"); tv, fw = get_data(vp, ks, "FireWorld")
        if not (np.array_equal(t, tv) and tf[0] <= t[0] and tf[-1] >= t[-1]
                and (np.diff(tf) < 10.3).all()): raise ValueError("Different clocks")
        fds = np.stack([np.interp(t, tf, x) for x in fds.T], axis=1)
        a = (exp, fds-fds[0], fw-fw[0])
        peaks = np.stack([x.max(axis=0) for x in a])
        for k, (i, j) in enumerate(ks):
            if not good[k]: continue
            rr, ff = pp[c, i, j, "joint_03_02"], pp[c, i, j, "FDS"]
            if not np.allclose(xyz[i, j], (*PHYSICAL_XY[i-1], .35*j)):
                raise ValueError("Cannot bin sensors by unmatched height")
            yy = [float(rr["measured_peak_rise_c"]), float(ff["predicted_peak_rise_c"]), float(rr["predicted_peak_rise_c"])]
            np.testing.assert_allclose(peaks[:, k], yy, rtol=0, atol=1e-7)
        means = peaks[:, good].mean(axis=1)
        rec = dict(case=c, door="open" if cfg.inputs.door_area_m2 else "closed", n_probes=int(good.sum()),
                   **dict(zip(PEAK_KEYS, means)))
        q, r = ref[c, "joint_03_02"], ref[c, "FDS"]
        np.testing.assert_allclose(means, [float(q["measured_peak_rise_c"]), float(r["predicted_peak_rise_c"]),
                                           float(q["predicted_peak_rise_c"])], atol=1e-7, rtol=0)
        case_rows.append(rec)
        for j in range(1, 11):
            grp = good & np.array([level == j for _, level in ks])
            if not grp.any(): raise ValueError(f"No heat sensors at level {j} for {c}")
            height_rows.append(dict(case=c, height_m=round(.35*j, 2), n_cases=1, n_probe_cases=int(grp.sum()),
                                    **dict(zip(PEAK_KEYS, peaks[:, grp].mean(axis=1)))))
        pos = ks.index(TRACE_PROBE)
        if not good[pos]: raise ValueError("Fixed diagnostic thermocouple not matched")
        for n, tt in enumerate(t):
            trace_rows.append(dict(case=c, time_s=tt, tree=TRACE_PROBE[0], level=TRACE_PROBE[1],
                                   height_m=xyz[TRACE_PROBE][2], **{k: x[n, pos] for k, x in zip(TRACE_KEYS, a)}))
    for height in (.35*j for j in range(1, 11)):
        group = [r for r in height_rows if r["case"] in COHORT and r["height_m"] == round(height, 2)]
        if len(group) != 7: raise ValueError("Missing trial in vertical summary")
        height_rows.append(dict(case="seven_case_mean", height_m=round(height, 2), n_cases=7,
                                n_probe_cases=sum(r["n_probe_cases"] for r in group),
                                **{name: np.mean([r[name] for r in group]) for name in PEAK_KEYS}))
    if sum(r["n_probes"] for r in case_rows) != 399: raise ValueError("Wrong thermal cohort")
    return case_rows, height_rows, trace_rows


def _marked_style(k):
    return {**STYLES[k], "markerfacecolor": "white" if k == "Experiment" else STYLES[k]["color"]}


def _key_legend(fig, axes):
    handles = [axes.plot([], [], **_marked_style(k), markersize=4, markeredgewidth=.85,
                         linewidth=1.2)[0] for k in SERIES]
    fig.legend(handles, SERIES, loc="lower center", bbox_to_anchor=(.52, .0), ncol=3,
               handlelength=2.8, columnspacing=2.2, frameon=False)


def _main_figure(out, rows, vertical):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.05, 3.16), gridspec_kw={"width_ratios": [1.16, 1.]})
    fig.subplots_adjust(left=.083, right=.985, top=.88, bottom=.255, wspace=.37)
    xs = np.arange(len(rows))
    for name, key, offset in zip(SERIES, PEAK_KEYS, (-.18, 0., .18)):
        style = _marked_style(name); style["linestyle"] = "none"
        a.plot(xs + offset, [r[key] for r in rows], **style, markersize=4.8, markeredgewidth=.85)
    a.axvline(3.5, linewidth=.7, color="#939393", linestyle=":", zorder=0)
    a.set_xlim(-.55, 6.55); a.set_xticks(xs, COHORT); a.set_ylim(76, 346)
    for pos, text in [(1.5, "Closed door"), (5., "Open door")]:
        a.text(pos, 333, text, ha="center", va="center", fontsize=7.5)
    a.set_yticks([100, 150, 200, 250, 300])
    a.set(xlabel="NIST/NRC test", ylabel="Mean peak temperature rise (°C)")
    a.set_title("(a)  Case means", loc="left", pad=6, fontsize=9, fontweight="bold")
    a.grid(axis="y", linewidth=.45, alpha=.33)
    v = [r for r in vertical if r["case"] == "seven_case_mean"]
    for name, key in zip(SERIES, PEAK_KEYS):
        b.plot([r[key] for r in v], [r["height_m"] for r in v], **_marked_style(name), linewidth=1.25,
               markersize=4.1, markeredgewidth=.85)
    b.set(xlabel="Mean peak temperature rise (°C)", ylabel="Probe height (m)", ylim=(.19, 3.66))
    b.set_yticks([.35, 1.05, 1.75, 2.45, 3.50], labels=["0.35", "1.05", "1.75", "2.45", "3.50"])
    b.grid(axis="x", linewidth=.45, alpha=.33)
    b.set_title("(b)  Case means by probe height", loc="left", pad=6, fontsize=9, fontweight="bold")
    _key_legend(fig, b); save(fig, out, "fig1_heat"); plt.close(fig)


def _trace_figure(out, rows):
    fig, axs = plt.subplots(2, 4, figsize=(7.05, 3.65), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.977, top=.84, bottom=.16, wspace=.12, hspace=.40)
    for ax, c in zip(axs.flat, COHORT):
        sub = [r for r in rows if r["case"] == c]
        for label, key in zip(SERIES, TRACE_KEYS):
            style = dict(STYLES[label]); style.pop("marker", None)
            ax.plot([r["time_s"]/60. for r in sub], [r[key] for r in sub], **style, linewidth=1.12)
        ax.set(xlim=(0, 30), xticks=[0, 10, 20, 30])
        if sub[-1]["time_s"] < 1800:
            ax.axvspan(sub[-1]["time_s"]/60., 30, facecolor="#EEEEEE", linewidth=0, zorder=0)
        ax.set_title("Test "+c+(" · closed" if c in COHORT[:4] else " · open"), loc="left", fontsize=7.6, pad=3)
        ax.grid(axis="y", linewidth=.4, alpha=.33); ax.tick_params(axis="both", labelsize=7.5)
    axs[0,-1].tick_params(axis="x", labelbottom=True)
    axs.flat[-1].set_axis_off()
    for ax in axs.flat:
        if ax.get_visible(): ax.set_xlabel(""); ax.set_ylabel("")
    fig.text(.53, .028, "Time since start of fuel spray (min)", ha="center", fontsize=8.2)
    fig.text(.014, .51, "Temperature rise (°C)", va="center", rotation=90, fontsize=8.2)
    hs = [axs.flat[-1].plot([], [], color=STYLES[k]["color"], linestyle=STYLES[k]["linestyle"], linewidth=1.2)[0] for k in SERIES]
    fig.legend(hs, SERIES, loc="upper center", bbox_to_anchor=(.52, .997), ncol=3,
               handlelength=3, columnspacing=2, frameon=False)
    save(fig, out, "supp_heat_traces"); plt.close(fig)


def build(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); configure()
    data_dir = out/"source_data"; data_dir.mkdir(exist_ok=True)
    rows, v, traces = _data()
    _csv(data_dir/"fig1_heat_case_peaks.csv", rows)
    _csv(data_dir/"fig1_heat_height_profiles.csv", v)
    _csv(data_dir/"supp_heat_traces.csv", traces)
    _main_figure(out, rows, v); _trace_figure(out, traces)


if __name__ == "__main__":
    build(OUT)
