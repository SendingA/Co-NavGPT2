"""Final-size text settings shared by the current main figure and its appendix."""
try:
    from .paper_nist_style import configure
except ImportError:  # Direct script invocation from the project root
    from paper_nist_style import configure

import matplotlib.pyplot as plt
from matplotlib import font_manager


def configure_appendix(font="Liberation Serif", body=10.0):
    configure()
    font_manager.findfont(font, fallback_to_default=False)
    plt.rcParams.update({
        "font.family": font, "font.size": body, "axes.labelsize": body,
        "axes.titlesize": body + .5, "axes.titleweight": "bold",
        "axes.titlelocation": "center", "xtick.labelsize": body, "ytick.labelsize": body,
        "legend.fontsize": body, "axes.labelpad": 3, "axes.titlepad": 3,
        "xtick.major.pad": 2.6, "ytick.major.pad": 2.6,
        "text.color": "#191919", "axes.labelcolor": "#191919",
        "xtick.color": "#222222", "ytick.color": "#222222",
    })
