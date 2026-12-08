"""Shared final-print style for the English FireWorld/NIST manuscript figures."""
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_figures/nist_physics_comparison_v1"
CASES = ["01", "07", "08", "13", "09", "14", "15"]
STYLES = {
    "Experiment": dict(color="#222222", marker="o", linestyle="-"),
    "FDS":        dict(color="#0072B2", marker="s", linestyle="--"),
    "FireWorld":  dict(color="#D55E00", marker="^", linestyle="-."),
}


def configure():
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 8.5,
        "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": .65, "axes.axisbelow": True,
        "lines.linewidth": 1.4, "lines.markersize": 4.4,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "grid.color": "#d8dcde", "grid.linewidth": .45,
        "text.color": "#212529", "axes.labelcolor": "#212529",
        "xtick.color": "#354047", "ytick.color": "#354047",
        "axes.edgecolor": "#354047", "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "savefig.bbox": None, "figure.dpi": 110,
    })


def save(fig, out, stem):
    """Use a fixed media box; 'tight' cropping would change intended print size."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pdf, png = out / (stem + ".pdf"), out / (stem + ".png")
    fig.savefig(pdf, format="pdf", metadata={"Title":stem.replace("_"," "),
            "Subject":"FireWorld physical validation", "CreationDate":None,"ModDate":None})
    fig.savefig(png, format="png", dpi=600)
    return pdf, png
