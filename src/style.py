import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#999999"
TEXT, TEXT2 = "#191919", "#666666"
def setup():
    plt.rcParams.update({
        "font.family": "Liberation Serif", "font.size": 8, "axes.titlesize": 8,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
        "lines.linewidth": 1.2, "savefig.dpi": 300, "legend.frameon": False})
