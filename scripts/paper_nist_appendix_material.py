"""Typeset the two archived material-test datasets at the main figure's print size."""
import argparse
import csv
import hashlib
from pathlib import Path

try:
    from .paper_nist_style import OUT, STYLES, save
    from .paper_nist_appendix_style import configure_appendix
except ImportError:  # python scripts/paper_nist_appendix_material.py
    from paper_nist_style import OUT, STYLES, save
    from paper_nist_appendix_style import configure_appendix
import matplotlib.pyplot as plt


STEM = "appendix_material_ignition"
DIGESTS = {
    "supp_ignition_historical_spread.csv": "d18f4fdb842e8bf01e5a24fb3826c00b29d3924903e3110239e26bd3ea8fd549",
    "supp_ignition_events.csv": "9d21b80974601e7aaad3dc60cf4b97b0ea3c411fc6b4450f7d5791e9e892dcc4",
}


def read(book, name):
    path = book / "source_data" / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected data release: {path}")
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def draw(book=OUT, out=OUT):
    historical = read(book, "supp_ignition_historical_spread.csv")
    events = read(book, "supp_ignition_events.csv")
    assert len(historical) == 3 and all(not r["fireworld_speed_mm_s"] for r in historical)
    assert len(events) == 6 and sum(r["observed"] == "yes" for r in events) == 3
    assert all(r["endpoint"] == "target_eave_rafter_ignition" for r in events)

    configure_appendix()
    fig = plt.figure(figsize=(7.05, 2.87))
    a = fig.add_axes((.071, .289, .305, .575))
    b = fig.add_axes((.430, .289, .556, .575))
    a.set_title("(a)  Historical PMMA slab", loc="center", fontweight="bold")
    b.set_title("(b)  Secondary ignition: experiments only", loc="center", fontweight="bold")

    def values(key):
        return [float(row[key]) for row in historical]

    for source, key, label in (
        ("Experiment", "orloff", "Orloff experiment"),
        ("FDS", "historical_fds", "Historical FDS 2.0"),
    ):
        style = STYLES[source]
        a.errorbar(values("pyrolysis_height_m_approx"), values(key + "_speed_mm_s_approx"),
                   xerr=values("read_halfwidth_height_m"),
                   yerr=values("read_halfwidth_" + ("orloff" if source == "Experiment" else "fds") + "_mm_s"),
                   linestyle="none", marker=style["marker"], ms=4.7, mew=.85,
                   mfc="white" if source == "Experiment" else style["color"],
                   color=style["color"], capsize=2.4, elinewidth=.9, label=label)
    a.set(xlim=(.32, .85), ylim=(0, 22.3), xticks=(.4, .5, .6, .7, .8),
          yticks=(0, 5, 10, 15, 20), xlabel="Pyrolysis-front height (m)", ylabel="Front speed (mm/s)")
    a.grid(axis="y", linewidth=.43, color="#d8d8d8")
    a.legend(loc="upper left", bbox_to_anchor=(.015, 1.007), frameon=False,
             handlelength=1.25, handletextpad=.35, labelspacing=.21, borderaxespad=0, borderpad=0)

    b.set(xlim=(0, 1), ylim=(0, 7))
    b.axis("off")
    columns = (.015, .312, .572)
    def cell(column, row, text, weight="normal"):
        b.text(columns[column], row, text, fontsize=10, va="center", fontweight=weight)

    for col, heading in enumerate(("NIST shed test", "Rafter ignition", "Reported timing")):
        cell(col, 6.60, heading, "bold")
    for y, color in ((6.13, "#777777"), (.04, "#777777")):
        b.hlines(y, 0, 1, color=color, lw=.65)
    for i, r in enumerate(events):
        y = 5.61 - i
        if i % 2:
            b.axhspan(y - .48, y + .48, color="#f4f4f4", lw=0, zorder=0)
        absolute, delay = (r["absolute_time_from_crib_ignition_s_approx"],
                           r["delay_vs_original_s_approx"])
        assert not (absolute and delay) and (r["observed"] == "yes") == bool(absolute or delay)
        cell(0, y, r["case_id"])
        cell(1, y, "Ignited" if r["observed"] == "yes" else "Not observed")
        cell(2, y, f"≈{absolute} s from crib ignition" if absolute else
             (f"≈{delay} s later than original" if delay else "—"))

    fig.text(.222, .060, "Bars show graph-reading uncertainty,\nnot experimental confidence intervals.",
             ha="center", va="center", linespacing=1.1, fontsize=10)
    fig.text(.434, .178, "Non-ignition is limited to the observation period.",
             ha="left", va="center", fontsize=10)
    fig.text(.434, .063, "Neither series has a matched FireWorld prediction.",
             ha="left", va="center", fontsize=10)
    paths = save(fig, Path(out), STEM)
    plt.close(fig)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=OUT)
    options = parser.parse_args()
    draw(options.book, options.out)
