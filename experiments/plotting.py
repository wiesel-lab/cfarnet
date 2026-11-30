"""Shared matplotlib styling and the panels that Figures 1-3 have in common."""
from pathlib import Path

import matplotlib.pyplot as plt

FONT_SIZE = 15


def apply_paper_style():
    plt.rc("font", size=FONT_SIZE)
    plt.rc("axes", titlesize=FONT_SIZE)
    plt.rc("axes", labelsize=FONT_SIZE)
    plt.rc("xtick", labelsize=FONT_SIZE)
    plt.rc("ytick", labelsize=FONT_SIZE)
    plt.rc("legend", fontsize=FONT_SIZE)
    plt.rc("figure", titlesize=FONT_SIZE)


def new_figure(n_panels):
    apply_paper_style()
    return plt.subplots(1, n_panels, figsize=(5 * n_panels, 4.5), constrained_layout=True)


def roc_panel(ax, fpr, tpr, names, colors, title, xlim):
    for j, name in enumerate(names):
        ax.plot(fpr[j], tpr[j], label=name, color=colors[j])
    ax.set_xlim(xlim)
    ax.set_xscale("log")
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title(title)
    ax.legend()


def cfar_panel(ax, fpr_x, fpr_y, names, colors, xlabel, ylabel, lim):
    """FPR against FPR at the same threshold; a CFAR detector is on the diagonal."""
    for j, name in enumerate(names):
        ax.plot(fpr_x[j], fpr_y[j], label=name, color=colors[j])
    ax.plot([0, 1], [0, 1], "--", label="Perfect", color="black")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title("FPR at the same threshold")
    ax.legend()


def np_panel(ax, grid, tpr_curve, names, colors, xlabel, level):
    for j, name in enumerate(names):
        ax.plot(grid, tpr_curve[:, j], label=name, color=colors[j])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("TPR")
    ax.set_title(rf"TPR at FPR$\leq${level}")
    ax.legend()


def save_figure(fig, path):
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path.relative_to(Path(__file__).resolve().parent.parent)}")
