"""Generate the network overview figure used in the README."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")
os.makedirs(ASSETS, exist_ok=True)

NAVY = "#10243e"
TEAL = "#1f7a8c"
ORANGE = "#e07a3f"
GREY = "#8a94a6"


def main():
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 9.5,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=(12.0, 4.2))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    ax.text(0.35, 3.85, "DELOS network", fontsize=16, fontweight="bold", color=NAVY)
    ax.text(0.35, 3.52, "one folded light curve -> 2048-d representation -> transit-likeness score",
            fontsize=10, color="#57606a")

    def box(x, y, w, h, title, subtitle, colour):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.10",
                                    facecolor=colour, alpha=0.10, edgecolor=colour,
                                    linewidth=1.6, zorder=2))
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center",
                fontsize=11, fontweight="bold", color=colour, zorder=3)
        ax.text(x + w / 2, y + h - 0.78, subtitle, ha="center", va="center",
                fontsize=8.3, color="#24292f", zorder=3, linespacing=1.4)

    box(0.35, 1.05, 2.1, 1.65, "Input", "phase-folded curve\n4096 bins, normalized", GREY)
    box(3.0, 1.05, 3.2, 1.65, "Encoder", "5 conv blocks\n1 -> 16 -> ... -> 256 channels", TEAL)
    box(6.75, 1.05, 2.1, 1.65, "Features", "adaptive average pool\n2048-d vector", NAVY)
    box(9.4, 2.15, 2.25, 0.95, "Classifier", "2048 -> 512 -> 512 -> 1\nsigmoid score", ORANGE)
    box(9.4, 0.35, 2.25, 0.95, "Projection head", "2048 -> 2048 -> 128\nL2-normalized, training only", TEAL)

    for x in (2.75, 6.5):
        ax.annotate("", xy=(x + 0.20, 1.875), xytext=(x, 1.875),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))
    ax.annotate("", xy=(9.38, 2.62), xytext=(8.95, 1.95),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.2))
    ax.annotate("", xy=(9.38, 1.00), xytext=(8.95, 1.75),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.2))

    ax.text(5.9, 0.55, "trained with supervised contrastive loss over the views of each pair",
            ha="center", fontsize=9, color="#57606a")
    for extension in ("png", "svg"):
        path = os.path.join(ASSETS, "network_overview.{}".format(extension))
        fig.savefig(path, bbox_inches="tight", pad_inches=0.08)
        print("wrote", path)
    plt.close(fig)


if __name__ == "__main__":
    main()
