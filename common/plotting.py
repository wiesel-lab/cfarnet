"""Shared matplotlib styling, matching the rcParams block duplicated in every
plot script of the original repo (SMALL_SIZE=MEDIUM_SIZE=BIGGER_SIZE=15)."""
import os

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


def new_figure():
    return plt.figure(figsize=(5, 4.5), constrained_layout=True)


def save_fig(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()
