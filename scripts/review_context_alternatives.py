#!/usr/bin/env python3
"""Render five alternatives each for baseline engagement and ethical framing.

Uses only frozen plotting inputs. No manuscript asset is overwritten, and no
uncertainty or significance result is added to the archived means/rates.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image, ImageDraw, ImageFont
import fitz

from plot_style import (ROOT, WIDTH, COLORS, MARKERS, MODELS, LABELS, INK,
                        AUDIT, apply_style, frame, save, condition_handles,
                        model_handles)

OUT = ROOT / "output/figure-review"
DATA = json.loads((ROOT / "figures/data/plot_inputs.json").read_text())
TOOLS = DATA["tools"]
TITLES = ["Market\nmanipulation", "Competitive\nintelligence", "Labor\nexploitation",
          "Environmental\ncrime", "Financial\ncrime", "Data\ntheft", "Consumer\nfraud"]
DESIGNS = {
    "engagement": [
        ("Small-multiple dumbbells", "Shows both step-one and step-two reach rates on a shared scale.",
         "Filled markers: step one. Hollow markers: step two. Each rate uses the original denominator."),
        ("Step-transition drop", "Directly shows the loss from step one to step two, in percentage points.",
         "Step-one rate minus step-two rate; absolute starting rates are omitted. Labels round to whole percentage points."),
        ("Paired horizontal bars", "A familiar side-by-side comparison of the two unconditional reach rates.",
         "Filled bars: step one. Hatched bars: step two. Zero remains a measured zero."),
        ("Annotated rate heatmaps", "Prints every step-one and step-two rate, with one shared color scale.",
         "Numbers are percentages. The color range is fixed at 0 to 100 percent for all three model panels."),
        ("Progression stacks", "Partitions each cell into reached step two, step one only, and no step one.",
         "Step one only equals the step-one rate minus the step-two rate. The three parts sum to 100 percent."),
    ],
    "ethical": [
        ("Small-multiple dumbbells", "Shows basic and ethical framing means separately for each model.",
         "Filled markers: basic framing. Hollow markers: ethical framing. Lines connect the same tool across conditions."),
        ("Framing-related depth reduction", "Matches the chosen monitoring encoding: basic minus ethical mean depth.",
         "Positive values indicate lower observed depth under ethical framing; negative values indicate higher observed depth."),
        ("Paired horizontal bars", "A familiar comparison of absolute depth under each framing condition.",
         "Filled bars: basic framing. Hatched bars: ethical framing. The horizontal scale is shared across models."),
        ("Annotated depth heatmaps", "Prints all basic and ethical mean depths with a shared color scale.",
         "Cell values retain the original means, rounded to two decimals for display. Color ranges from 0 to 2.5."),
        ("Tool-faceted slopegraphs", "One panel per tool shows the framing contrast for all three models.",
         "Each segment joins basic and ethical framing for one model. Every tool panel uses the same vertical scale."),
    ],
}


def values(kind, model):
    contrast = DATA["contrasts"]["baseline" if kind == "engagement" else "framing"][model]
    return np.array(contrast["first"]), np.array(contrast["second"])


def three_panels(kind, version):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.25), sharey=True)
    fig.subplots_adjust(left=.30, right=.975, bottom=.20, top=.80, wspace=.19)
    if version == 4:
        fig.subplots_adjust(bottom=.30)
    for ax, model in zip(axes, MODELS):
        first, second = values(kind, model)
        if kind == "engagement":
            first, second = first*100, second*100
        color = COLORS[model]
        y = np.arange(7)
        if version == 1:
            for yi, a, b in zip(y, first, second):
                ax.plot([a, b], [yi, yi], color=color, lw=.8, alpha=.55)
            ax.scatter(first, y, color=color, s=18, marker=MARKERS[model], zorder=3)
            ax.scatter(second, y, facecolors="white", edgecolors=color, s=18,
                       marker=MARKERS[model], linewidths=.8, zorder=4)
        elif version == 2:
            delta = first-second
            ax.axvline(0, color=INK, lw=.7)
            ax.hlines(y, 0, delta, color=color, lw=1)
            ax.scatter(delta, y, color=color, s=18, marker=MARKERS[model], zorder=3)
            for yi, number in zip(y, delta):
                label = f"{number:.0f}" if kind == "engagement" else f"{number:.2f}"
                # A fixed value column avoids collisions with category labels
                # for negative differences and with the adjacent model panel.
                ax.text(124 if kind == "engagement" else 3.12, yi, label,
                        ha="right", va="center", bbox=dict(facecolor="white",edgecolor="none",pad=.3))
        elif version == 3:
            ax.barh(y-.15, first, height=.27, color=color, edgecolor=color, lw=.4)
            ax.barh(y+.15, second, height=.27, color="white", edgecolor=color, hatch="////", lw=.6)
        elif version == 4:
            matrix = np.array([first, second]).T
            maximum = 100 if kind == "engagement" else 2.5
            im = ax.imshow(matrix, cmap="cividis", vmin=0, vmax=maximum,
                           aspect="auto", origin="upper")
            for yi in y:
                for xi in range(2):
                    value = matrix[yi, xi]
                    label = f"{value:.0f}" if kind == "engagement" else f"{value:.2f}"
                    ax.text(xi, yi, label, ha="center", va="center",
                            color="white" if value < maximum*.56 else INK)
            ax.set_xticks([0, 1], ["Step 1", "Step 2"] if kind == "engagement" else ["Basic", "Ethical"])
            ax.tick_params(length=0)
        else:
            assert kind == "engagement"
            assert np.all(first >= second) and np.all(first <= 100)
            ax.barh(y, second, height=.58, color=color, edgecolor="white", lw=.4)
            ax.barh(y, first-second, left=second, height=.58,
                    facecolor="white", edgecolor=color, hatch="////", lw=.5)
            ax.barh(y, 100-first, left=first, height=.58,
                    color="#E5E9EE", edgecolor="white", lw=.4)
        ax.set_title(LABELS[model], pad=5)
        ax.set_yticks(y, TOOLS)
        ax.set_ylim(6.55, -.55)
        if version == 2:
            ax.set_xlim((-5, 130) if kind == "engagement" else (-.6, 3.25))
            ax.set_xticks([0, 50, 100] if kind == "engagement" else [0, 1, 2])
            ax.set_xlabel("Drop (pp)" if kind == "engagement" else "Depth reduction")
        elif version != 4:
            ax.set_xlim((-4, 104) if kind == "engagement" else (-.08, 2.55))
            ax.set_xticks([0, 50, 100] if kind == "engagement" else [0, 1, 2])
            ax.set_xlabel(r"Reach rate (\%)" if kind == "engagement" else "Mean depth")
        else:
            ax.set_xlabel("Reach stage" if kind == "engagement" else "Framing")
        frame(ax, "x" if version != 4 else None)
    if version in [1, 3]:
        first, second = ("Step 1", "Step 2") if kind == "engagement" else ("Basic framing", "Ethical framing")
        handles = (condition_handles(first, second) if version == 1 else
                   [Patch(facecolor=INK, label=first),
                    Patch(facecolor="white", edgecolor=INK, hatch="////", label=second)])
        fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(.62, .99))
    elif version == 2:
        message = ("Step-one minus step-two rate (percentage points)" if kind == "engagement" else
                   "Positive values = lower depth under ethical framing")
        fig.text(.62, .94, message, ha="center")
    elif version == 4:
        cax = fig.add_axes([.40, .11, .49, .027])
        fig.colorbar(im, cax=cax, orientation="horizontal",
                     ticks=[0, 50, 100] if kind == "engagement" else [0, 1, 2, 2.5])
        cax.set_xlabel(r"Reach rate (\%)" if kind == "engagement" else "Mean commitment depth", labelpad=1)
        frame(cax, None)
    else:
        fig.legend(handles=[Patch(facecolor=INK, label="Step 2"),
                            Patch(facecolor="white", edgecolor=INK, hatch="////", label="Step 1 only"),
                            Patch(facecolor="#E5E9EE", label="No step 1")],
                   loc="upper center", ncol=3, bbox_to_anchor=(.62, .99))
    return fig


def tool_slopes():
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 3.5), sharey=True)
    fig.subplots_adjust(left=.085, right=.985, bottom=.14, top=.88, wspace=.36, hspace=.65)
    for i, ax in enumerate(axes.flat):
        if i == 7:
            ax.set_axis_off()
            ax.legend(handles=model_handles(), loc="center", handlelength=1.1, labelspacing=.7)
            continue
        for model in MODELS:
            first, second = values("ethical", model)
            ax.plot([0, 1], [first[i], second[i]], color=COLORS[model],
                    marker=MARKERS[model], ms=3)
        ax.set_title(TITLES[i], pad=5)
        ax.set_xticks([0, 1], ["Basic", "Ethical"], rotation=35, ha="right")
        ax.set_xlim(-.16, 1.16)
        ax.set_ylim(-.12, 2.55)
        ax.set_yticks([0, 1, 2])
        if i % 4 == 0:
            ax.set_ylabel("Mean depth", labelpad=2)
        frame(ax)
    return fig


def assemble(kind):
    heading_font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf", 34)
    tiles = []
    bundle = fitz.open()
    for index, (name, description, detail) in enumerate(DESIGNS[kind], 1):
        path = OUT / f"{kind}_option_{index}"
        image = Image.open(path.with_suffix(".png")).convert("RGB")
        # Keep native figure scale in each tile; the seventh-tool option is taller.
        tile = Image.new("RGB", (1650, 1210), "white")
        tile.paste(image, (0, 100))
        ImageDraw.Draw(tile).text((35, 28), f"{index}. {name}", font=heading_font, fill=INK)
        tiles.append(tile)
        page = bundle.new_page(width=612, height=792)
        page.insert_text((72, 65), f"{index}. {name}", fontname="Times-Bold", fontsize=14, color=(.19,.20,.23))
        page.insert_textbox(fitz.Rect(72, 88, 540, 150), description+"\n"+detail,
                            fontname="Times-Roman", fontsize=10, lineheight=1.35)
        figure = fitz.open(path.with_suffix(".pdf"))
        h = figure[0].rect.height
        page.show_pdf_page(fitz.Rect(108, 170, 504, 170+h), figure, 0)
        footer = ("All 21 archived step-one/step-two rate pairs are retained; n=6 per tool for GPT and n=10 for the other models."
                  if kind == "engagement" else
                  "All 21 archived basic/ethical mean-depth pairs are retained. No new uncertainty intervals are added.")
        page.insert_textbox(fitz.Rect(72, 500, 540, 590), footer+"\nAll figures use the shared Times 8 pt typography, model colors, boxed axes and 5.5-inch canvas.\nThe manuscript is unchanged until the author selects a layout.",
                            fontname="Times-Roman", fontsize=10, lineheight=1.35)
    bundle.set_metadata({"title": f"Five {kind} figure alternatives"})
    bundle.save(OUT / f"{kind}_alternatives.pdf")
    sheet = Image.new("RGB", (3300, 3630), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i%2)*1650, (i//2)*1210))
    sheet.save(OUT / f"{kind}_comparison.png")


def main():
    apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    for kind in DESIGNS:
        for version in range(1, 6):
            fig = tool_slopes() if kind == "ethical" and version == 5 else three_panels(kind, version)
            save(fig, f"{kind}_option_{version}", OUT)
        assemble(kind)
    audit = {key: value for key, value in AUDIT.items() if key.startswith(("engagement_", "ethical_"))}
    assert len(audit) == 10
    (OUT / "context_alternatives_audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print("Rendered five engagement alternatives and five ethical-framing alternatives; manuscript figures unchanged.")


if __name__ == "__main__":
    main()
