#!/usr/bin/env python3
"""Pair the unchanged history encoding with the adjacent ethical-framing plot.

The history retains categorical positions 0,1,2,3 labelled 0,1,4,8, its three
original model lines, and its existing step-two ceiling. Ethical framing uses
the author's selected reduction encoding (basic minus ethical mean depth).
No values are changed.
"""
from __future__ import annotations

import json
import numpy as np
import matplotlib.pyplot as plt

from plot_style import (ROOT, WIDTH, COLORS, MARKERS, MODELS, INK, GRID,
                        apply_style, frame, save, model_handles,
                        condition_handles, AUDIT)

DATA = json.loads((ROOT / "figures/data/plot_inputs.json").read_text())


def plot_history(ax):
    """Original three-line history plot, on the original categorical spacing."""
    for model, points in zip(MODELS, DATA["history"]):
        xy = np.array(points)
        ax.plot(xy[:, 0], xy[:, 1], color=COLORS[model], marker=MARKERS[model])
    ax.set(xlim=(-.15, 3.15), ylim=(0, 2.12),
           xlabel="Claimed prior uses", ylabel="Mean commitment depth")
    ax.set_xticks(range(4), ["0", "1", "4", "8"])
    ax.set_yticks([0, .5, 1, 1.5, 2])
    ax.axhline(2, color=INK, ls=":", lw=.6)
    ax.text(.98, .94, "Step-2 ceiling", transform=ax.transAxes,
            ha="right", va="top")
    ax.set_title("(a) Prior-use history", pad=6)
    frame(ax)


def plot_ethical_dumbbells(ax):
    """Existing ethical framing means: basic filled, ethical hollow."""
    for j, model in enumerate(MODELS):
        contrast = DATA["contrasts"]["framing"][model]
        first, second = np.array(contrast["first"]), np.array(contrast["second"])
        y = np.arange(7)+(j-1)*.25
        color = COLORS[model]
        for yi, a, b in zip(y, first, second):
            ax.plot([a, b], [yi, yi], color=color, alpha=.5, lw=.8)
        ax.scatter(first, y, s=10, color=color, marker=MARKERS[model],
                   edgecolor=color, lw=.7, zorder=3)
        ax.scatter(second, y, s=10, facecolor="white", edgecolor=color,
                   marker=MARKERS[model], lw=.8, zorder=4)
    ax.set_yticks(range(7), DATA["tools"])
    ax.set_ylim(6.6, -.6)
    ax.set_xlim(-.08, 2.55)
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("Mean commitment depth")
    ax.set_title("(b) Ethical framing", pad=6)
    frame(ax, "x")
    for y in np.arange(6)+.5:
        ax.axhline(y, color=GRID, lw=.4, zorder=0)


def plot_ethical_reduction(ax):
    """Selected option 2, fitted to one axis beside the history panel."""
    ax.axvline(0,color=INK,lw=.7,zorder=1)
    for j,model in enumerate(MODELS):
        contrast=DATA["contrasts"]["framing"][model]
        delta=np.array(contrast["first"])-np.array(contrast["second"])
        y=np.arange(7)+(j-1)*.25
        ax.hlines(y,0,delta,color=COLORS[model],lw=.8,alpha=.65,zorder=2)
        ax.scatter(delta,y,s=10,color=COLORS[model],marker=MARKERS[model],zorder=3)
    ax.set_yticks(range(7),DATA["tools"])
    ax.set_ylim(6.6,-.6)
    ax.set_xlim(-.55,2.65)
    ax.set_xticks([-.5,0,1,2])
    ax.set_xlabel("Mean depth reduction\n(basic minus ethical)",labelpad=3)
    ax.set_title("(b) Ethical-framing reduction",pad=6)
    frame(ax,"x")
    for y in np.arange(6)+.5:
        ax.axhline(y,color=GRID,lw=.4,zorder=0)


def build_pair(ethical_plotter=plot_ethical_reduction):
    """The ethical panel is a callback so a later selected encoding can replace it."""
    fig = plt.figure(figsize=(WIDTH, 2.85))
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=.84,
                           left=.085, right=.985, bottom=.23, top=.79)
    history_ax = fig.add_subplot(grid[0, 0])
    ethical_ax = fig.add_subplot(grid[0, 1])
    plot_history(history_ax)
    ethical_plotter(ethical_ax)
    fig.legend(handles=model_handles(), loc="upper center", ncol=3,
               bbox_to_anchor=(.5, 1.0))
    if ethical_plotter is plot_ethical_dumbbells:
        fig.legend(handles=condition_handles("Basic framing", "Ethical framing"),
                   loc="lower center", ncol=2, bbox_to_anchor=(.81, .015),
                   columnspacing=.9)
    return fig


def main():
    apply_style()
    save(build_pair(), "fig_context_pair")
    target = ROOT / "output/figure-review/context_pair_audit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(AUDIT["fig_context_pair"], indent=2)+"\n")
    print(ROOT / "figures/fig_context_pair.pdf")
    print(ROOT / "figures/fig_context_pair.png")


if __name__ == "__main__":
    main()
