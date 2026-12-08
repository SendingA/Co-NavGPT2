"""Rebuild appendix heat and optical histories from the paper's two locked releases.

    python scripts/paper_nist_appendix_traces8.py [--out OUTPUT_DIR]

The first seven trials are read from the original figure-book traces unchanged.
The eighth uses the independently sealed NRC18 extension to the main-text figure.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.paper_nist_appendix_style import configure_appendix
from scripts.paper_nist_style import CASES, OUT, STYLES, save
from scripts.paper_nist_smoke import first_stable
from scripts.score_multiphysics_heat import get_data
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ORDER = (*CASES, "18")
MODELS = ("Experiment", "FDS", "FireWorld")
HEAT_KEYS = tuple(f"{m.lower()}_rise_C" for m in MODELS)
SMOKE_KEYS = tuple(f"{m}_1m_transmittance_pct" for m in MODELS)
HEAT_STEM = "appendix_heat_traces_8case"
SMOKE_STEM = "appendix_smoke_traces_8case"


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected release of {path}")
    return path


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load(book):
    manifest = json.loads((book / "manifest.json").read_text())["files"]
    def original(name):
        name = f"source_data/{name}.csv"
        return csv_rows(checked(book / name, manifest[name]))
    heat = original("supp_heat_traces")
    smoke = original("supp_smoke_traces_data")
    optical_stats = original("fig2_smoke_data")
    ext = json.loads(checked(book / "source_data/nrc18_extension.json",
                             "c96ac87af4f2dad34c791b0695bf06b0ae9b45936b1d461d4f53654be62aa3b3").read_text())
    if "1-10" in ext["excluded_probes"]:
        raise ValueError("Requested NRC18 probe has not passed quality control")
    def path_for(name):
        item = ext["sources"][name]
        return checked(ROOT / item["path"], item["sha256"])
    pred = ext["thermal_prediction"]
    te, exp = get_data(path_for("experiment"), [(1, 10)], "EXP")
    tf, fds = get_data(path_for("fds"), [(1, 10)], "FDS")
    t, fw = get_data(checked(book / pred["path"], pred["sha256"]), [(1, 10)], "FireWorld")
    at = np.searchsorted(te, t)
    if (not np.array_equal(t, np.arange(0., 1801., 10.)) or not np.array_equal(te[at], t)
            or tf[0] > t[0] or tf[-1] < t[-1] or np.max(np.diff(tf)) >= 10.3):
        raise ValueError("NRC18 thermal series do not cover the same clock")
    curves = (exp[at, 0], np.interp(t, tf, fds[:, 0]), fw[:, 0])
    for ts, ys in zip(t, zip(*(y-y[0] for y in curves))):
        heat.append(dict(case="18", time_s=ts, tree=1, level=10, height_m=3.5,
                         **dict(zip(HEAT_KEYS, ys))))

    s18 = [r for r in csv_rows(path_for("smoke_aligned.csv"))
           if (r["campaign"], r["case"], r["beam"]) == ("NRC", "18", "Trans")]
    if not all(r["common"] == "1" for r in s18) or not np.array_equal(t, [float(r["time_s"]) for r in s18]):
        raise ValueError("Incomplete aligned NRC18 optical series")
    v3 = {float(r["time_s"]): float(r["candidate"]) for r in csv_rows(path_for("smoke_v3_predictions"))
          if (r["campaign"], r["case"], r["channel"]) == ("NRC", "18", "Trans")}
    for r in s18:
        ts = float(r["time_s"])
        if not np.isclose(v3[ts], float(r["v3"]), rtol=0, atol=1e-9):
            raise ValueError("Optical forecast differs from the sealed release")
        smoke.append(dict(case="18", door="open", beam="Trans", time_s=ts, common=1,
                          **{k: r[src] for k, src in zip(SMOKE_KEYS, ("measured", "fds", "v3"))}))

    stats = {(r["case"], r["source"]): r for r in optical_stats + ext["smoke_rows"]}
    if set(stats) != {(c, m) for c in ORDER for m in MODELS}:
        raise ValueError("Unexpected smoke cohort")
    for c in ORDER:
        stop = 900 if c in ("08", "13") else 1800
        grid = np.arange(0., stop + 1, 10.)
        for rows, keys in [(heat, HEAT_KEYS), (smoke, SMOKE_KEYS)]:
            group = [r for r in rows if r["case"] == c]
            assert np.array_equal(grid, [float(r["time_s"]) for r in group])
            for m, k in zip(MODELS, keys):
                y = np.asarray([float(r[k]) for r in group])
                assert np.isfinite(y).all()
                if keys == HEAT_KEYS:
                    assert all((int(r["tree"]), int(r["level"]), float(r["height_m"])) == (1, 10, 3.5)
                               for r in group) and y[0] == 0
                else:
                    assert all(int(r["common"]) == 1 and r["beam"] == "Trans" for r in group)
                    assert len(group) == int(stats[c, m]["n_common_readings"])
                    np.testing.assert_allclose(y.mean(), float(stats[c, m]["mean_1m_transmittance_pct"]),
                                               atol=1e-9, rtol=0)
                    assert first_stable(grid, y) == float(stats[c, m]["sustained_t90_s"])
    assert len(heat) == len(smoke) == 1268
    return heat, smoke


def render(rows, keys, stem, out):
    optical = keys == SMOKE_KEYS
    configure_appendix()
    fig, axes = plt.subplots(2, 4, figsize=(7.05, 3.45), sharex=True, sharey=True)
    fig.subplots_adjust(left=.089, right=.984, top=.835, bottom=.15, wspace=.19, hspace=.38)
    gray = "#eeeeee"
    handles = []
    for ax, c in zip(axes.flat, ORDER):
        group = [r for r in rows if r["case"] == c]
        t = np.asarray([float(r["time_s"])/60 for r in group])
        if t[-1] < 30:
            ax.axvspan(t[-1], 30, color=gray, lw=0, zorder=0)
        if optical:
            ax.axhline(90, color="#666666", ls=":", lw=.85, zorder=1)
        for model, key in zip(MODELS, keys):
            style = STYLES[model]
            line, = ax.plot(t, [float(r[key]) for r in group],
                            color=style["color"], ls=style["linestyle"], lw=1.25, zorder=3)
            if ax is axes.flat[0]:
                handles.append(line)
        ax.set_xlim(0, 30)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_title(f"Test {c} · {'closed' if c in ORDER[:4] else 'open'}",
                     fontsize=10.5, loc="center", fontweight="bold", pad=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=.43, color="#d8d8d8")
        if optical:
            ax.set(ylim=(0, 110), yticks=(0, 25, 50, 75, 100))
        else:
            ax.set(ylim=(-5, 445), yticks=(0, 100, 200, 300, 400))
    labels = list(MODELS)
    if optical:
        handles.append(Line2D([], [], color="#666666", ls=":", lw=.85))
        labels.append("90% threshold")
    handles.append(Patch(facecolor=gray, edgecolor="#bfbfbf", linewidth=.5))
    labels.append("Outside window")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.51, .993), ncol=len(handles),
               handlelength=2.25 if not optical else 1.75, handletextpad=.42,
               columnspacing=1.15, borderpad=.15, frameon=False, fontsize=10)
    fig.text(.529, .023, "Time since start of fuel spray (min)", ha="center", fontsize=10)
    fig.text(.020, .493, "1 m transmittance (%)" if optical else "Temperature rise (°C)",
             ha="center", va="center", rotation=90, fontsize=10)
    save(fig, out, stem)
    plt.close(fig)


def build(out=OUT, book=OUT):
    out = Path(out)
    target = out / "source_data"
    target.mkdir(parents=True, exist_ok=True)
    for rows, keys, stem in zip(load(Path(book)), (HEAT_KEYS, SMOKE_KEYS), (HEAT_STEM, SMOKE_STEM)):
        with (target / f"{stem}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        render(rows, keys, stem, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--book", type=Path, default=OUT)
    opt = cli.parse_args()
    build(opt.out, opt.book)
