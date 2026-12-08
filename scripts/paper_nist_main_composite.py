"""Replot the original figure-book panels with the frozen-model NRC18 extension.

Run with the firenav environment: python scripts/paper_nist_main_composite.py
To regenerate the NRC18 source sidecar first: python scripts/paper_nist_case18.py
For other templates: --width-in 7.0 --body-pt 10 --font "Liberation Serif".
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from paper_nist_style import CASES as BOOK_CASES, OUT, STYLES, save
from paper_nist_appendix_style import configure_appendix
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


MODELS = ("Experiment", "FDS", "FireWorld")
HEAT = ("experiment_peak_rise_C", "fds_peak_rise_C", "fireworld_peak_rise_C")
STEM = "main_physical_validity_4panel"
CASES = [*BOOK_CASES, "18"]  # Keep the original release intact; append the open-door trial.


def load_book(book):
    manifest = json.loads((book / "manifest.json").read_text())["files"]

    def read(name):
        key = f"source_data/{name}.csv"
        path = book / key
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f"Input differs from the published figure book: {name}")
        with path.open(newline="") as f:
            return list(csv.DictReader(f))

    heat = read("fig1_heat_case_peaks")
    smoke = read("fig2_smoke_data")
    front = read("fig3_spread_front")
    assert [r["case"] for r in heat] == BOOK_CASES and sum(int(r["n_probes"]) for r in heat) == 399
    extension = (book / "source_data/nrc18_extension.json").read_bytes()
    if hashlib.sha256(extension).hexdigest() != "c96ac87af4f2dad34c791b0695bf06b0ae9b45936b1d461d4f53654be62aa3b3":
        raise ValueError("Unexpected NRC18 extension: regenerate it with paper_nist_case18.py")
    ext = json.loads(extension)
    assert ext["heat_row"]["case"] == "18" and ext["heat_row"]["door"] == "open"
    assert int(ext["heat_row"]["n_probes"]) == 59
    assert len(ext["smoke_rows"]) == 3 and all(r["case"] == "18" and r["door"] == "open"
                                                for r in ext["smoke_rows"])
    heat.append(ext["heat_row"])
    smoke.extend(ext["smoke_rows"])
    assert len(smoke) == 3*len(CASES) and {(r["case"], r["source"]) for r in smoke} == {
        (c, m) for c in CASES for m in MODELS}
    assert {r["series"] for r in front} == {"FDS", "FireWorld"}
    return heat, {(r["case"], r["source"]): r for r in smoke}, front


def draw(book, out, width, body, font):
    heat, smoke, front = load_book(book)
    configure_appendix(font=font, body=body)
    # Explicit physical margins: keep the PDF MediaBox at the requested print width.
    fig, axs = plt.subplots(2, 2, figsize=(width, 3.70 * body / 10))
    fig.subplots_adjust(left=.078, right=.990, bottom=.150, top=.921,
                        hspace=.60, wspace=.275)
    a, b, c, d = axs.flat
    for ax in axs.flat:
        ax.grid(axis="y", color="#d8d8d8", linewidth=.43)
        ax.tick_params(length=2.6, width=.6)
        ax.spines[["bottom", "left"]].set_color("#505050")

    def marker(m):
        s = STYLES[m]
        return dict(color=s["color"], marker=s["marker"],
                    mfc="white" if m == "Experiment" else s["color"],
                    mec=s["color"], mew=.85, ms=4.8)

    nclosed = sum(r["door"] == "closed" for r in heat)
    assert [r["door"] for r in heat] == ["closed"]*nclosed + ["open"]*(len(CASES)-nclosed)
    for ax in (a, c, d):
        ax.set(xlim=(-.47, len(CASES)-.53), xticks=range(len(CASES)), xticklabels=CASES)
        ax.axvline(nclosed-.5, color="#888888", ls=(0, (1, 2)), lw=.65, zorder=1)
    for model, key, offset in zip(MODELS, HEAT, (-.19, 0, .19)):
        x = [i + offset for i in range(len(CASES))]
        for ax, ys in [(a, [float(r[key]) for r in heat]),
                       (c, [float(smoke[k, model]["mean_1m_transmittance_pct"]) for k in CASES]),
                       (d, [float(smoke[k, model]["sustained_t90_s"]) for k in CASES])]:
            ax.plot(x, ys, ls="none", **marker(model), zorder=3)
    a.set(ylim=(78, 359), yticks=(100, 150, 200, 250, 300),
          xlabel="NIST/NRC test", ylabel="Mean peak rise (°C)")
    for x, label in (((nclosed-1)/2, "Closed door"), ((nclosed+len(CASES)-1)/2, "Open door")):
        a.text(x, 346, label, ha="center", va="center", fontsize=body,
               color="#393939", bbox=dict(ec="none", fc="white", pad=.05))
    c.set(ylim=(0, 87), yticks=(0, 20, 40, 60, 80),
          xlabel="NIST/NRC test", ylabel="1 m transmittance (%)")
    d.set(ylim=(0, 354), yticks=(0, 100, 200, 300),
          xlabel="NIST/NRC test", ylabel="Onset time (s)")

    for model in MODELS[1:]:
        rs = [r for r in front if r["series"] == model]
        b.step([float(r["time_s"]) for r in rs], [float(r["connected_length_m"]) for r in rs],
               where="post", color=STYLES[model]["color"], ls=STYLES[model]["linestyle"],
               lw=1.55, zorder=3)
    b.set(xlim=(20,145), ylim=(-.07,2.54), xticks=(20,50,80,110,140),
          yticks=(0,.6,1.2,1.8,2.4), xlabel="Time since burner ignition (s)",
          ylabel="Connected length (m)")
    b.text(.026, .91, "FDS wall input to FireWorld", transform=b.transAxes,
           ha="left", va="top", fontsize=body, color="#393939")

    # Anchor each caption to the bottom center of its rendered x-axis label.
    # The gap is in print points, independent of the plotting area's height.
    for ax, caption in zip(axs.flat, (
        "(a)  Temperature", "(b)  Cumulative front length",
        "(c)  Optical attenuation", "(d)  Obscuration onset",
    )):
        ax.annotate(caption, xy=(.5, 0), xycoords=ax.xaxis.label,
                    xytext=(0, -.28 * body), textcoords="offset points",
                    ha="center", va="top", fontsize=body + .5, fontweight="bold",
                    annotation_clip=False)

    # Only (b) has lines, and only two models. Do not imply a measured front.
    handles = [Line2D([], [], **marker(m), lw=1.4,
                      ls="none" if m == "Experiment" else STYLES[m]["linestyle"])
               for m in MODELS]
    fig.legend(handles, MODELS, loc="upper center", bbox_to_anchor=(.5, .980),
               ncol=3, borderaxespad=0, borderpad=0, frameon=False, handlelength=2.25,
               handletextpad=.46, columnspacing=1.9)
    save(fig, out, STEM)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--book", type=Path, default=OUT)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--width-in", type=float, default=7.05)
    cli.add_argument("--body-pt", type=float, default=10.0)
    cli.add_argument("--font", default="Liberation Serif")
    opt = cli.parse_args()
    draw(opt.book, opt.out, opt.width_in, opt.body_pt, opt.font)
