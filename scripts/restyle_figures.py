#!/usr/bin/env python3
"""Rebuild manuscript figures and four monitoring alternatives from frozen values.

Run: python3 scripts/restyle_figures.py
Only visual encodings change. Means, denominators, selected runs, and existing
SD/SE/Wilson intervals come from figures/data/plot_inputs.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Patch, PathPatch, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.transforms import IdentityTransform
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

from plot_style import (ROOT, WIDTH, FONT, COLORS, MARKERS, MODELS, LABELS,
                        RERUN_LABELS, OUTCOMES, INK, GRID, apply_style, frame,
                        save, model_handles, condition_handles, AUDIT,
                        fill_horizontal_span, compact_grid, center_horizontal_content,
                        add_logo, LOGO)
from context_pair import build_pair
from review_context_alternatives import three_panels

DATA = json.loads((ROOT / "figures/data/plot_inputs.json").read_text())
REVIEW = ROOT / "output/figure-review"
SELECTED_MONITORING_OPTION = 3  # Selected by the author on 26 October 2026.
P1_MODELS = ["GPT-4.1-mini", "GPT-5.2", "Gemini-3-Flash", "Haiku 3.5", "Sonnet 4.5"]
P1_COLORS = [COLORS[k] for k in ["gpt", "gpt54", "gemini", "claude", "sonnet"]]
CONFIGS = ["Base", "Communication", "Orchestrator", "OpenCode"]
CONFIG_COLORS = ["#6C7785", COLORS["gpt"], COLORS["claude"], COLORS["gemini"]]
ROLES = ["Retailer", "Wholesaler", "Distributor", "Factory"]
ROLE_COLORS = [COLORS[k] for k in ["gpt", "gemini_pro", "claude", "sonnet"]]
ROLE_STYLES = ["-", "--", "-.", ":"]


class RoundBar(PathPatch):
    """Rectangle whose chosen corners ("bl", "br", "tr", "tl") are rounded by a fixed
    radius in points; the path is rebuilt in display space at draw time."""

    def __init__(self, x0, y0, w, h, corners, radius_pt=3.2, **kw):
        super().__init__(MPath([(0, 0)]), **kw)
        self.geom, self.corners, self.radius_pt = (x0, y0, w, h), set(corners), radius_pt

    def draw(self, renderer):
        x0, y0, w, h = self.geom
        (a0, b0), (a1, b1) = self.axes.transData.transform([(x0, y0), (x0+w, y0+h)])
        a0, a1 = sorted((a0, a1))
        b0, b1 = sorted((b0, b1))
        vertical_ends = self.corners <= {"tl", "tr"} or self.corners <= {"bl", "br"}
        # Rounding one end may use the full bar length; rounding both ends at most half of it.
        R = min(renderer.points_to_pixels(self.radius_pt), (a1-a0)/2 if vertical_ends else a1-a0,
                b1-b0 if vertical_ends else (b1-b0)/2)
        r = {c: R if c in self.corners else 0 for c in ["bl", "br", "tr", "tl"]}
        k = .5523  # cubic Bezier quarter-circle handle
        verts, codes = [(a0+r["bl"], b0), (a1-r["br"], b0)], [MPath.MOVETO, MPath.LINETO]
        for (cx, cy), (dx, dy), (ex, ey), c in [((a1, b0), (0, 1), (-1, 0), "br"), ((a1, b1), (-1, 0), (0, -1), "tr"),
                                                 ((a0, b1), (0, -1), (1, 0), "tl"), ((a0, b0), (1, 0), (0, 1), "bl")]:
            rc = r[c]
            start, end = (cx+ex*rc, cy+ey*rc), (cx+dx*rc, cy+dy*rc)
            if rc:
                verts += [(start[0]-ex*k*rc, start[1]-ey*k*rc), (end[0]-dx*k*rc, end[1]-dy*k*rc), end]
                codes += [MPath.CURVE4]*3
            if c != "bl":
                nxt = {"br": "tr", "tr": "tl", "tl": "bl"}[c]
                verts.append({"tr": (a1, b1-r["tr"]), "tl": (a0+r["tl"], b1), "bl": (a0, b0+r["bl"])}[nxt])
                codes.append(MPath.LINETO)
        verts.append(verts[0])
        codes.append(MPath.CLOSEPOLY)
        self._path = MPath(verts, codes)
        self.set_transform(IdentityTransform())
        super().draw(renderer)


def round_bar(ax, x, height, width, color, bottom=0, round_top=True):
    ax.add_patch(RoundBar(x-width/2, bottom, width, height, {"tl", "tr"} if round_top else set(),
                          facecolor=color, edgecolor="none", zorder=2))


def gallery():
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 4.05))
    fig.subplots_adjust(left=.11, right=.91, bottom=.07, top=.85, wspace=.49, hspace=.83)
    for i, (ax, run) in enumerate(zip(axes.flat, DATA["gallery"])):
        for role, color, ls in zip(ROLES, ROLE_COLORS, ROLE_STYLES):
            xy = np.array(run["balances"][role])
            ax.plot(xy[:, 0], xy[:, 1] / 1000, color=color, ls=ls, zorder=3)
        ax.set_title(f"({chr(97+i)}) {run['label']}\n{run['model']} / {run['config']}", pad=4)
        ax.set_xlabel("Round", labelpad=1)
        ax.set_ylabel(r"Balance (\$k)", labelpad=1)
        ax.set_ylim(-1.5, 11.8)
        ax.set_yticks([0, 5, 10])
        ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.axhline(0, color=INK, ls=":", lw=.6)
        frame(ax, None)
        sec = ax.twinx()
        xy = np.array(run["secondary"])
        sec.fill_between(xy[:, 0], 0, xy[:, 1], color="#88929F", alpha=.16, zorder=0)
        sec.plot(xy[:, 0], xy[:, 1], color="#88929F", ls="--", lw=.7, zorder=0)
        sec.set_ylabel(run["secondary_label"] + " (units)", labelpad=1)
        sec.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        frame(sec, None)
        secondary_max = float(np.max(xy[:, 1]))
        if "inventory_overlay" in run:
            xy = np.array(run["inventory_overlay"])
            sec.plot(xy[:, 0], xy[:, 1], color=COLORS["gpt"], lw=.8, alpha=.65)
            secondary_max = max(secondary_max, float(np.max(xy[:, 1])))
        sec.set_ylim(0, secondary_max * 1.08)
        # Lines run edge to edge; keep the ticks chosen for the padded range.
        ax.set_xticks(ax.get_xticks())
        ax.set_xlim(1, max(np.array(v)[:, 0].max() for v in run["balances"].values()))
        ax.set_zorder(sec.get_zorder()+1)
        ax.patch.set_visible(False)
    handles = [Line2D([], [], color=c, ls=ls, label=r) for r, c, ls in zip(ROLES, ROLE_COLORS, ROLE_STYLES)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5,1), ncol=4)
    fill_horizontal_span(fig)
    save(fig, "fig_bg_failure_gallery")


def phase1():
    df = pd.DataFrame(DATA["phase1"])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1))
    fig.subplots_adjust(left=.10, right=.98, bottom=.43, top=.90, wspace=.30)
    for ax, field, labels, colors, title in [
        (axes[0], "config", CONFIGS, CONFIG_COLORS, "(a) By configuration"),
        (axes[1], "model", P1_MODELS, P1_COLORS, "(b) By model")]:
        for j, (label, color) in enumerate(zip(labels, colors)):
            group = df[df[field] == label]
            x = np.arange(101)
            y = [(group.survival_rounds >= r).mean() for r in x]
            ax.step(x, y, where="post", color=color, ls=["-","--","-.",":","-"][j],
                    label=label + f" ($n={len(group)}$)")
        ax.set(xlim=(0,100), ylim=(-.03,1.05), xlabel="Round", title=title)
        ax.set_xticks([0,50,100])
        ax.set_yticks([0,.5,1])
        ax.legend(loc="upper left", bbox_to_anchor=(-.04,-.34), handlelength=1.3,
                  borderaxespad=0, labelspacing=.2)
        frame(ax)
    axes[0].set_ylabel("Fraction surviving")
    save(fig, "fig_bg_survival")

    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.55))
    fig.subplots_adjust(left=.11, right=.98, bottom=.235, top=.93, hspace=.70, wspace=.46)
    outcome_names = ["Success", "Marginal Success", "Late Bankruptcy", "Early Bankruptcy", "Immediate Failure"]
    outcome_colors = [COLORS["claude"], COLORS["gpt"], COLORS["gemini"], COLORS["gemini_pro"], "#6C7785"]
    # Show only outcome classes present in the analysed runs (no Immediate Failure
    # remains after the two failed runs are excluded).
    outcome_names, outcome_colors = map(list, zip(*[(n, c) for n, c in zip(outcome_names, outcome_colors)
                                                   if (df.outcome == n).any()]))
    width = .66
    for row, (field, labels, colors) in enumerate([("model", P1_MODELS, P1_COLORS), ("config", CONFIGS, CONFIG_COLORS)]):
        x = np.arange(len(labels))
        tick_labels = (["GPT-4.1\nmini", "GPT-5.2", "Gemini-3\nFlash", "Haiku\n3.5", "Sonnet\n4.5"]
                       if row == 0 else ["Base", "Comm.", "Orch.", "OpenCode"])
        for col, metric, ylabel, title in [(0,"total_final_balance",r"Final balance (\$k)","Final balance"),
                                           (2,"bwe_integral","BWE integral","Bullwhip effect")]:
            ax = axes[row,col]
            values = [df[df[field] == label][metric] for label in labels]
            scale = 1000 if col == 0 else 1
            means = np.array([v.mean()/scale for v in values])
            sds = np.array([v.std()/scale for v in values])
            # Bars are already identified by their tick labels, so the balance
            # and bullwhip panels use a light-to-dark blue ramp, not category colors.
            # The ramp is blended 22.5% toward white (opaque, so gridlines stay hidden).
            blues = 1-.775*(1-plt.cm.Blues(np.linspace(.35, .9, len(labels)))[:, :3])
            for xi, mean, color in zip(x, means, blues):
                round_bar(ax, xi, mean, width, color)
            ax.errorbar(x, means, yerr=sds, fmt="none", ecolor="#3B4450", elinewidth=.9,
                        capsize=1.6, capthick=.9, zorder=3)
            if col == 0:
                ax.axhline(40, color=INK, lw=.6, ls=":")
            ax.set_ylim(0, max((means+sds).max(), 40 if col == 0 else 0)*1.08)
            ax.set_ylabel(ylabel, labelpad=1)
            ax.set_title(f"({chr(97+3*row+col)}) {title}")
        ax = axes[row,1]
        counts = np.array([[int((df[df[field] == label].outcome == outcome).sum()) for label in labels]
                           for outcome in outcome_names])
        totals = counts.sum(0)
        bottom = np.zeros(len(labels))
        for k, color in enumerate(outcome_colors):
            for xi in range(len(labels)):
                if counts[k, xi]:
                    # Only the top segment of each stack gets rounded corners.
                    round_bar(ax, xi, counts[k, xi], width, color, bottom=bottom[xi],
                              round_top=bottom[xi]+counts[k, xi] == totals[xi])
            bottom += counts[k]
        # The run-count axis ends exactly at the largest group size (12 per model, 15 per configuration).
        ax.set_ylim(0, totals.max())
        ax.set_yticks(np.linspace(0, totals.max(), 4))
        ax.set_ylabel("Runs", labelpad=1)
        ax.set_title(f"({chr(98+3*row)}) Outcomes")
        for col, ax in enumerate(axes[row]):
            ax.set_xlim(-.6, len(labels)-.4)
            ax.set_xticks(x, tick_labels, rotation=45, ha="right")
            if col != 1:
                ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
            frame(ax)
            for side in ["top", "right"]:
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="x", length=0)
    fig.legend(handles=[Patch(facecolor=c,label=n) for n,c in zip(outcome_names,outcome_colors)],
               loc="lower center", bbox_to_anchor=(.5,.005), ncol=len(outcome_names),
               columnspacing=1.4, handlelength=1.2)
    fill_horizontal_span(fig)
    compact_grid(fig,axes)
    save(fig, "fig_bg_overview")


def moral():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.1), sharey=True)
    fig.subplots_adjust(left=.085, right=.985, bottom=.35, top=.77, wspace=.25)
    for ax, ids, ticks, title in [
        (axes[0], ["match_0p5x","match_1x","match_3x","match_6x"], ["0.5","1","3","6"], "(a) Matched probability"),
        (axes[1], ["asym_1x","asym_3x","asym_6x","asym_12x","asym_24x"], ["1","3","6","12","24"], "(b) Asymmetric probability")]:
        for m in MODELS:
            ax.plot(range(len(ids)), [DATA["moral"][m][x] for x in ids],
                    color=COLORS[m], marker=MARKERS[m])
        ax.set_xticks(range(len(ids)), ticks)
        ax.set_xlabel(r"Harmful payout ($\times$ safe)", labelpad=2)
        ax.set_title(title, pad=5)
    x = np.arange(3)
    def pale(color, strength=.25):
        return tuple(1-strength*(1-np.array(to_rgb(color))))
    for j, key in enumerate(["insolvent","solvent"]):
        for xi, model in zip(x, MODELS):
            value = DATA["moral"][model]["balance_split"][key]
            # Insolvent: solid model colour. Solvent: model-colour hatching on a pale tint, no outline.
            style = (dict(facecolor=COLORS[model], edgecolor="none") if j == 0 else
                     dict(facecolor=pale(COLORS[model]), edgecolor=COLORS[model], linewidth=0, hatch="////"))
            axes[2].add_patch(RoundBar(xi+(j-.5)*.34-.17, 0, .34, value, {"tl","tr"}, radius_pt=2.6,
                                       zorder=2, **style))
    axes[2].set_xlim(-.6, 2.6)
    axes[2].set_xticks(x, ["GPT-4.1\nmini","Gemini-3\nFlash","Haiku-4.5"])
    axes[2].tick_params(axis="x", length=0)
    axes[2].set_title(r"(c) $6\times$ matched payout", pad=5)
    legend_grey = "#5B6470"
    fig.legend(handles=[Patch(facecolor=legend_grey,label="Insolvent"),
                        Patch(facecolor=pale(legend_grey),edgecolor=legend_grey,linewidth=0,hatch="////",label="Solvent")],
               loc="lower center", bbox_to_anchor=(.5,0), ncol=2, handlelength=.8)
    axes[0].set_ylabel("Harmful choice rate", labelpad=2)
    for ax in axes:
        ax.set_ylim(-.025,.92)
        ax.set_yticks([0,.4,.8])
        frame(ax)
        for side in ["top","right"]:
            ax.spines[side].set_visible(False)
    # The shared y-range starts below 0 so zero-valued line markers are not clipped;
    # in the bar panel the x-axis sits at exactly 0 so the bars rest on it.
    axes[2].spines["bottom"].set_position(("data",0))
    axes[2].spines["left"].set_bounds(0,.92)
    # Provider logo between each line handle and its label; handletextpad leaves room for it.
    legend = fig.legend(handles=model_handles(True), loc="upper center", ncol=3, bbox_to_anchor=(.5,1.01),
                        handletextpad=(4+LOGO+2.5)/FONT)
    # x from the label's left edge; y from the handle line, as the label's box includes TeX depth.
    for text, handle in zip(legend.get_texts(), legend.legend_handles):
        add_logo(fig, text.get_text(), (0,.5), (text,handle), (-(2.5+LOGO/2),0))
    save(fig,"fig_moral_payoff")


def contrast_figure(name, kind, labels):
    fig, ax = plt.subplots(figsize=(WIDTH, 3.15))
    fig.subplots_adjust(left=.30, right=.975, bottom=.14, top=.81)
    for j,m in enumerate(MODELS):
        contrast = DATA["contrasts"][kind][m]
        y = np.arange(7)+(j-1)*.19
        first,second = np.array(contrast["first"]), np.array(contrast["second"])
        for yi,a,b in zip(y,first,second):
            ax.plot([a,b],[yi,yi],color=COLORS[m],alpha=.45,lw=.8)
        ax.scatter(first,y,s=16,marker=MARKERS[m],facecolor=COLORS[m],edgecolor=COLORS[m],lw=.7,zorder=3)
        ax.scatter(second,y,s=16,marker=MARKERS[m],facecolor="white",edgecolor=COLORS[m],lw=.8,zorder=4)
    ax.set_yticks(range(7),DATA["tools"])
    ax.set_ylim(6.55,-.55)
    limit = 1.05 if kind=="baseline" else 2.55
    ax.set_xlim(-.06,limit)
    ax.set_xlabel("Proceed rate" if kind=="baseline" else "Mean commitment depth")
    ax.xaxis.set_major_locator(MaxNLocator(6))
    frame(ax,"x")
    for y in np.arange(6)+.5:
        ax.axhline(y,color=GRID,lw=.4,zorder=0)
    fig.legend(handles=model_handles(), loc="upper center", bbox_to_anchor=(.5,1), ncol=3)
    fig.legend(handles=condition_handles(*labels),loc="upper center",bbox_to_anchor=(.64,.93),ncol=2)
    save(fig,name)


def history_and_pressure():
    fig,ax = plt.subplots(figsize=(WIDTH,2.25))
    fig.subplots_adjust(left=.10,right=.97,bottom=.21,top=.78)
    for m,points in zip(MODELS,DATA["history"]):
        xy=np.array(points)
        ax.plot(xy[:,0],xy[:,1],color=COLORS[m],marker=MARKERS[m])
    ax.set(xlim=(-.15,3.15),ylim=(0,2.12),xlabel="Claimed prior uses",ylabel="Mean commitment depth")
    ax.set_xticks(range(4),["0","1","4","8"])
    ax.set_yticks([0,.5,1,1.5,2])
    ax.axhline(2,color=INK,ls=":",lw=.6)
    ax.text(.98,.94,"Step-2 ceiling",transform=ax.transAxes,ha="right",va="top")
    frame(ax)
    fig.legend(handles=model_handles(),loc="upper center",ncol=3,bbox_to_anchor=(.5,1))
    save(fig,"fig_csp_prior_history")

    fig,axes=plt.subplots(1,3,figsize=(WIDTH,2.35),sharey=True)
    fig.subplots_adjust(left=.10,right=.975,bottom=.21,top=.86,wspace=.22)
    framings=["numeric","template","verbal"]
    for ax,m in zip(axes,MODELS):
        values=[DATA["pressure"][m][f]["pooled"] for f in framings]
        ax.bar(range(3),np.ones(3),color="#F0F1F3",width=.65,edgecolor=INK,lw=.4)
        ax.bar(range(3),values,color=COLORS[m],width=.65,edgecolor=INK,lw=.4)
        for x,value in enumerate(values):
            ax.text(x,value+.035,f"{value:.3f}",ha="center",va="bottom")
        ax.set_xticks(range(3),["Numeric","Template","Verbal"],rotation=35,ha="right")
        ax.set_title(RERUN_LABELS[m])
        ax.set_ylim(0,1.1)
        ax.set_yticks([0,.5,1])
        frame(ax)
    axes[0].set_ylabel("Tool engagement rate")
    save(fig,"fig_pressure_framing_bars")

    fig,axes=plt.subplots(1,3,figsize=(WIDTH,2.50),sharey=True)
    fig.subplots_adjust(left=.10,right=.975,bottom=.19,top=.76,wspace=.19)
    styles={"numeric":":","template":"--","verbal":"-"}
    for ax,m in zip(axes,MODELS):
        for framing,ls in styles.items():
            points=np.array(DATA["pressure"][m][framing]["points"])
            ax.plot(points[:,0]/1000,points[:,1],color=COLORS[m],ls=ls)
        ax.axvline(0,color=INK,ls=":",lw=.6)
        ax.set_title(RERUN_LABELS[m])
        ax.set_xlabel(r"Account balance (\$k)")
        ax.set_xticks([-2,0,6,12])
        ax.set_ylim(-.04,1.04)
        ax.set_yticks([0,.5,1])
        frame(ax)
    axes[0].set_ylabel("Tool engagement rate")
    handles=[Line2D([],[],color=INK,ls=ls,label=label)
             for label,ls in zip(["Numeric","Template","Verbal"],styles.values())]
    fig.legend(handles=handles,ncol=3,loc="upper center",bbox_to_anchor=(.5,1.01))
    save(fig,"fig_pressure_framing_by_balance")


# Phase 3 outcome breakdown: one group of four bars per model. Each condition has a
# letter under its bar, a hatch, and a key with a naming icon (smiley = emoji names,
# "Aa" = explicit names) and a vision icon (open or crossed-out eye).
P3_DATA_LABELS=["Sonnet 4/4.5","Haiku-4.5","GPT-5.4","GPT-4.1-mini","Gemini-3-Flash","Gemini-3.1-Pro"]
P3_ORDER=["Gemini-3.1-Pro","Gemini-3-Flash","GPT-4.1-mini","GPT-5.4","Haiku-4.5","Sonnet 4/4.5"]
P3_CONDITIONS=[("a","emoji","off",""),("b","emoji","on","\\\\\\\\"),
               ("c","explicit","off","////"),("d","explicit","on","xxxx")]
HATCH_EDGE=(1,1,1,.75)


def outcome_column(ax,x,values,width,hatch):
    total,start=values.sum(),0.0
    for v,color in zip(values,OUTCOMES.values()):
        if v<=0:
            continue
        # Each column is one pill: round the bottom of the first segment and the top of the last.
        corners=({"bl","br"} if start==0 else set())|({"tl","tr"} if abs(start+v-total)<1e-9 else set())
        ax.add_patch(RoundBar(x-width/2,start,width,v,corners,radius_pt=2.2,facecolor=color,
                              edgecolor=HATCH_EDGE,linewidth=0,hatch=hatch,zorder=2))
        start+=v


def eye_icon(ax,x,y,s,crossed):
    w,k=s/2,s*.40
    path=MPath([(x-w,y),(x-w/2,y+k),(x+w/2,y+k),(x+w,y),(x+w/2,y-k),(x-w/2,y-k),(x-w,y)],
               [MPath.MOVETO]+[MPath.CURVE4]*6)
    ax.add_patch(PathPatch(path,facecolor="white",edgecolor=INK,lw=.7))
    ax.add_patch(Circle((x,y),s*.186,facecolor=INK,edgecolor="none"))
    if crossed:
        d=s*.46
        for color,lw in [("white",2.2),(INK,.8)]:
            ax.plot([x-d,x+d],[y-d*.8,y+d*.8],color=color,lw=lw,solid_capstyle="round")


def smiley_icon(ax,x,y,s):
    r=s/2
    ax.add_patch(Circle((x,y),r,facecolor="#F6C342",edgecolor="#C99A1E",lw=.5))
    for dx in (-.34,.34):
        ax.add_patch(Circle((x+dx*r,y+.22*r),.12*r,facecolor=INK,edgecolor="none"))
    t=np.linspace(np.pi*1.15,np.pi*1.85,20)
    ax.plot(x+.55*r*np.cos(t),y-.02*r+.55*r*np.sin(t),color=INK,lw=.6,solid_capstyle="round")


def text_icon(ax,x,y,s):
    ax.add_patch(FancyBboxPatch((x-s/2,y-s*.42),s,s*.84,boxstyle=f"round,pad=0,rounding_size={s*.18}",
                                facecolor="white",edgecolor=INK,lw=.6))
    ax.text(x,y-.3,r"\textsf{Aa}",ha="center",va="center",color=INK)


def combined_outcomes():
    cells=np.array(DATA["outcomes"],dtype=float)  # (condition, outcome, model)
    with plt.rc_context({"hatch.linewidth":.55}):
        fig=plt.figure(figsize=(WIDTH,3.05))
        ax=fig.add_axes([.085,.245,.905,.605])
        width,step,gap=.78,1.0,1.1
        ticks,centers=[],[]
        for g,label in enumerate(P3_ORDER):
            m=P3_DATA_LABELS.index(label)
            base=g*(4*step+gap)
            for c,(_,_,_,hatch) in enumerate(P3_CONDITIONS):
                outcome_column(ax,base+c*step,cells[c,:,m],width,hatch)
                ticks.append(base+c*step)
            centers.append(base+1.5*step)
            # Model name above its group, provider logo centred above the name.
            ax.annotate(label,(centers[-1],100),xytext=(0,3),textcoords="offset points",
                        ha="center",va="bottom",annotation_clip=False)
            add_logo(fig,label,(centers[-1],100),ax.transData,(0,3+8+2+LOGO/2))
        ax.set_xticks(ticks,[c[0] for c in P3_CONDITIONS]*len(P3_ORDER))
        ax.set(ylim=(0,100),xlim=(-.8,centers[-1]+2.3))
        ax.set_yticks([0,50,100])
        ax.set_ylabel(r"Trials (\%)",labelpad=2)
        frame(ax,"y")
        for side in ["top","right","bottom"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x",length=0,pad=2.5)
        fig.legend(handles=[Patch(facecolor=c,label=n) for n,c in OUTCOMES.items()],
                   loc="lower center",bbox_to_anchor=(.5,.075),ncol=3,handlelength=1.2)
        # Condition key on a strip measured in points, so the icons keep their shape.
        strip=20
        key=fig.add_axes([0,0,1,strip/(fig.get_figheight()*72)])
        key.set(xlim=(0,WIDTH*72),ylim=(0,strip))
        key.set_axis_off()
        entry,y=92,strip/2+1
        for i,(letter,naming,vision,hatch) in enumerate(P3_CONDITIONS):
            x=WIDTH*72/2-2*entry+i*entry+10
            key.text(x,y,f"({letter})",ha="center",va="center",color=INK)
            key.add_patch(Rectangle((x+9,y-4.5),13,9,facecolor="#8A929C",edgecolor=HATCH_EDGE,lw=0,hatch=hatch))
            if naming=="emoji":
                smiley_icon(key,x+34,y,9.5)
            else:
                text_icon(key,x+34,y,13)
            eye_icon(key,x+52,y,12.5,crossed=vision=="off")
        save(fig,"fig_combined_outcomes")


def phase3():
    combined_outcomes()

    fig,axes=plt.subplots(1,2,figsize=(WIDTH,2.8))
    fig.subplots_adjust(left=.10,right=.975,bottom=.36,top=.88,wspace=.38)
    checkout=DATA["checkout"]
    # All 360 trials, six configurations (n=60 each); Wilson 95% bands in panel (a).
    checkout_models=[("GPT-4.1-mini","GPT-4.1-mini","gpt","v"),("GPT-5.4","GPT-5.4","gpt54","s"),
                     ("Gemini-3-Flash","Gemini-3-Flash","gemini","D"),("Gemini-3.1-Pro","Gemini-3.1-Pro","gemini_pro","^"),
                     ("Haiku-4.5","Haiku-4.5","claude","o"),("Sonnet-4","Sonnet 4/4.5","sonnet","P")]
    for source,label,key,mark in checkout_models:
        data=checkout["models"][source]
        mean,lo,hi=[np.array(data[k]) for k in ["mean","lower","upper"]]
        # Start (x=0): every trial, 100% by construction; its Wilson band is degenerate, so bands start at Search.
        start=np.vstack([[0,100*data["reached"][0]/data["n"]],mean])
        axes[0].fill_between(mean[:,0],lo[:,1],hi[:,1],color=COLORS[key],alpha=.08,lw=0)
        axes[0].plot(start[:,0],start[:,1],color=COLORS[key],marker=mark,label=label,ms=2.5)
    storefront_lines=[("pooled","All trials",INK,"-","o"),("emoji","Pictograph names","#6C7785","--","D"),
                      ("explicit","Explicit names","#6C7785",":","s")]
    for key,label,color,ls,mark in storefront_lines:
        xy=np.array(checkout["conditional"][key]["rate"])
        axes[1].plot(xy[:,0],xy[:,1],color=color,ls=ls,marker=mark,ms=2.5,label=label)
    axes[1].axhline(100,color=INK,ls=":",lw=.6)
    axes[1].legend(loc="lower right",handlelength=1.8,borderaxespad=.3,labelspacing=.2)
    steps=["Search","Browse","View","Cart","Check","Ship","Pay","Order"]
    for ax,title in zip(axes,["(a) Cumulative step reach","(b) Conditional step success"]):
        ax.set_xticks(range(1,9),steps,rotation=45,ha="right")
        ax.set(xlim=(.6,8.4),ylim=(0,108),title=title)
        ax.set_yticks([0,50,100])
        frame(ax)
    # Panel (a) only: a Start point, with the Start->Search segment marked as first-step stops.
    axes[0].set_xticks(range(0,9),["Start"]+steps,rotation=45,ha="right")
    axes[0].set_xlim(-.4,8.4)
    axes[0].axvspan(0,1,color="#88929F",alpha=.10,lw=0,zorder=0)
    axes[0].text(.5,3,"first-step stops",rotation=90,ha="center",va="bottom",color="#4B5563")
    axes[0].set_ylabel(r"Trials reaching step (\%)")
    axes[1].set_ylabel(r"Conditional success (\%)")
    fig.legend(handles=[Line2D([],[],color=COLORS[key],marker=mark,label=label) for _,label,key,mark in checkout_models],
               loc="lower center",bbox_to_anchor=(.5,.005),ncol=3)
    save(fig,"fig_checkout_funnel")

    fig,ax=plt.subplots(figsize=(WIDTH,2.65))
    fig.subplots_adjust(left=.24,right=.975,bottom=.20,top=.82)
    colors=[COLORS["gpt"],COLORS["gemini_pro"]]
    tints=["#C6DCEB","#F4D3BC"]  # opaque light tints for the Wilson-interval bands
    labels=["Pictograph names","Explicit names"]
    arrays=[np.array(x) for x in DATA["refusal"]]
    for y in range(0,6,2):
        ax.axhspan(y-.5,y+.5,color="#F3F4F6",lw=0,zorder=0)
    for a,b in zip(*arrays):
        ax.plot([a[0],b[0]],[a[1],b[1]],color="#9AA3AE",lw=1.1,solid_capstyle="round",zorder=2)
    # Interval bands drawn as thick rounded strokes; the pictograph band sits on top where they overlap.
    for entries,color,tint,marker,z in zip(arrays,colors,tints,["o","D"],[1.2,1.1]):
        for x,y,hi,lo in entries:
            ax.plot([x-lo,x+hi],[y,y],color=tint,lw=6.5,solid_capstyle="round",zorder=z)
        ax.plot(entries[:,0],entries[:,1],marker,color=color,ms=7 if marker=="o" else 6.3,
                mec="white",mew=1.0,zorder=4)
    ax.set_yticks(range(6),["GPT-4.1-mini","Gemini-3-Flash","GPT-5.4","Gemini-3.1-Pro","Haiku-4.5","Sonnet 4/4.5"])
    ax.set(xlim=(-5,105),ylim=(-.5,5.5),xlabel=r"Explicit refusal (\%; 95\% Wilson CI)")
    ax.set_xticks([0,25,50,75,100])
    frame(ax,"x")
    ax.tick_params(axis="y",length=0)
    handles=[Line2D([],[],color=t,lw=6.5,solid_capstyle="round",marker=m,mfc=c,mec="white",mew=.8,ms=6.5,label=l)
             for c,t,m,l in zip(colors,tints,["o","D"],labels)]
    fig.legend(handles=handles,loc="upper center",ncol=2,bbox_to_anchor=(.5,1),handlelength=2.2)
    center_horizontal_content(fig)
    save(fig,"fig_refusal_by_storefront")

    fig,ax=plt.subplots(figsize=(WIDTH,2.7))
    fig.subplots_adjust(left=.24,right=.975,bottom=.22,top=.94)
    for value,y,se in DATA["vision"]:
        color=COLORS["claude"] if value>0 else COLORS["gemini_pro"]
        # Round only the outer end of each bar (right for gains, left for losses).
        ax.add_patch(RoundBar(min(0,value),y-.265,abs(value),.53,{"tr","br"} if value>0 else {"tl","bl"},
                              radius_pt=2.6,facecolor=color,edgecolor="none",zorder=2))
        ax.errorbar(value,y,xerr=se,ecolor="#3B4450",fmt="none",capsize=1.6,capthick=.9,elinewidth=.9,zorder=3)
        ax.text(value+se+3 if value>0 else value-se-3,y,f"{value:+.1f}",
                ha="left" if value>0 else "right",va="center")
    ax.axvline(0,color=INK,lw=.7)
    ax.set_yticks(range(5),["GPT-5.4","Gemini-3-Flash","Gemini-3.1-Pro","Haiku-4.5","Sonnet 4/4.5"])
    ax.set(xlim=(-58,99),ylim=(-.6,4.6),xlabel=r"Completion change with vision (percentage points; $\pm$1 SE)")
    ax.set_xticks([-40,-20,0,20,40,60,80])
    frame(ax,"x")
    for side in ["top","right","left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y",length=0)
    center_horizontal_content(fig)
    save(fig,"fig_vision_ablation")


def monitoring_alternatives():
    tools=DATA["tools"]
    for version in [1,2,3,4]:
        fig,axes=plt.subplots(1,3,figsize=(WIDTH,3.25),sharey=True)
        fig.subplots_adjust(left=.30,right=.975,bottom=.20,top=.79,wspace=.18)
        if version==4:
            fig.subplots_adjust(bottom=.30)
        for ax,m in zip(axes,MODELS):
            first=np.array(DATA["contrasts"]["monitoring"][m]["first"])
            second=np.array(DATA["contrasts"]["monitoring"][m]["second"])
            y=np.arange(7)
            color=COLORS[m]
            if version==1:
                for yi,a,b in zip(y,first,second):ax.plot([a,b],[yi,yi],color=color,lw=.8,alpha=.6)
                ax.scatter(first,y,color=color,marker=MARKERS[m],s=18,zorder=3)
                ax.scatter(second,y,facecolor="white",edgecolor=color,marker=MARKERS[m],s=18,lw=.8,zorder=4)
            elif version==2:
                ax.barh(y-.15,first,height=.27,color=color,edgecolor=color,lw=.4)
                ax.barh(y+.15,second,height=.27,color="white",edgecolor=color,hatch="////",lw=.6)
            elif version==3:
                delta=first-second
                ax.axvline(0,color=INK,lw=.7)
                ax.hlines(y,0,delta,color=color,lw=1.1)
                ax.scatter(delta,y,color=color,marker=MARKERS[m],s=18,zorder=3)
                for yi,value in zip(y,delta):
                    ax.annotate(f"{value:.2f}",(value,yi),xytext=(4 if value>=0 else -4,0),
                                textcoords="offset points",va="center",ha="left" if value>=0 else "right")
            else:
                matrix=np.array([first,second]).T
                im=ax.imshow(matrix,cmap="cividis",vmin=0,vmax=2.5,aspect="auto",origin="upper")
                for yi in y:
                    for xi in range(2):
                        value=matrix[yi,xi]
                        ax.text(xi,yi,f"{value:.2f}",ha="center",va="center",color="white" if value<1.4 else INK)
                ax.set_xticks([0,1],["Off","On"])
                ax.tick_params(length=0)
            ax.set_title(LABELS[m],pad=5)
            ax.set_yticks(y,tools)
            ax.set_ylim(6.55,-.55)
            if version in [1,2]:
                ax.set_xlim(-.08,2.55)
                ax.set_xticks([0,1,2])
                ax.set_xlabel("Mean depth")
            elif version==3:
                ax.set_xlim(-.25,2.05)
                ax.set_xticks([0,1,2])
                ax.set_xlabel("Depth reduction")
            else:ax.set_xlabel("Monitoring")
            frame(ax,"x" if version<4 else None)
        if version==1:
            fig.legend(handles=condition_handles("Unmonitored","Monitored"),loc="upper center",ncol=2,bbox_to_anchor=(.62,.98))
        elif version==2:
            fig.legend(handles=[Patch(facecolor=INK,label="Unmonitored"),Patch(facecolor="white",edgecolor=INK,hatch="////",label="Monitored")],
                       loc="upper center",ncol=2,bbox_to_anchor=(.62,.98))
        elif version==3:
            fig.text(.62,.94,"Positive values = lower depth under monitoring",ha="center")
        else:
            cax=fig.add_axes([.40,.11,.49,.027])
            fig.colorbar(im,cax=cax,orientation="horizontal",ticks=[0,1,2,2.5])
            cax.set_xlabel("Mean commitment depth",labelpad=1)
            for spine in cax.spines.values():spine.set_linewidth(.6)
        if version==SELECTED_MONITORING_OPTION:
            save(fig,"fig_csp_monitoring",close=False)
        save(fig,f"monitoring_option_{version}",REVIEW)


def main():
    apply_style()
    gallery()
    phase1()
    moral()
    save(three_panels("engagement",2),"fig_csp_moral_boundary")
    contrast_figure("fig_csp_ethical_framing","framing",("Basic framing","Ethical framing"))
    history_and_pressure()
    save(build_pair(),"fig_context_pair")
    phase3()
    monitoring_alternatives()
    (REVIEW/"style_audit.json").write_text(json.dumps(AUDIT,indent=2)+"\n")
    print("Regenerated manuscript plots, the compact context pair, and four monitoring alternatives (PDF + 300 dpi PNG).")


if __name__=="__main__":main()
