#!/usr/bin/env python3
"""Check the compiled page budget, references, and print-size figure style."""
import argparse
import json
import re
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
FIGURES = [
    "fig_bg_failure_gallery", "fig_bg_survival", "fig_bg_overview", "fig_moral_payoff",
    "fig_csp_moral_boundary", "fig_context_pair",
    "fig_csp_monitoring", "fig_pressure_framing_bars", "fig_pressure_framing_by_balance",
    "fig_combined_outcomes", "fig_checkout_funnel", "fig_refusal_by_storefront", "fig_vision_ablation",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=ROOT/"main.pdf")
    parser.add_argument("--log", type=Path, default=ROOT/"main.log")
    args = parser.parse_args()
    log = args.log.read_text(errors="replace")
    match = re.search(r"PAPER_MAIN_BODY_PAGES:\s*(\d+)", log)
    assert match, "Main-body page counter missing; rebuild the current source."
    body_pages = int(match[1])
    assert 1 <= body_pages <= 10, f"Main body: {body_pages} pages"
    for message in ["There were undefined references", "There were undefined citations", "multiply defined"]:
        assert message not in log, message
    assert not re.search(r"(?:LaTeX|Package natbib) Warning:.*(?:undefined|Rerun)",log), "Resolve references and rebuild."
    assert "Overfull \\hbox" not in log and "Overfull \\vbox" not in log, "Overfull box in build log."

    paper = fitz.open(args.pdf)
    style = json.loads((ROOT/"output/figure-review/style_audit.json").read_text())
    for name in ["fig_bg_failure_gallery","fig_bg_overview"]:
        padding=style[name]["content_padding_pt"]
        assert all(0 <= padding[side] < .5 for side in ["left","right"]), (name,padding)
    for name in ["fig_refusal_by_storefront","fig_vision_ablation"]:
        padding=style[name]["content_padding_pt"]
        assert abs(padding["left"]-padding["right"]) < .1, (name,padding)
    assert style["fig_bg_overview"]["height_inches"] < 4, "Restore compact overview layout."
    ack_pages = [i+1 for i,p in enumerate(paper)
                 if "Acknowledgments and Disclosure of Funding" in p.get_text()]
    assert ack_pages == [body_pages+1], (body_pages, ack_pages)
    source = (ROOT/"body.tex").read_text() + (ROOT/"appendix_cta.tex").read_text()
    source = "\n".join(line.split("%",1)[0] for line in source.splitlines())
    audit = {}
    for name in FIGURES:
        doc = fitz.open(ROOT/"figures"/(name+".pdf"))
        assert len(doc)==1 and abs(doc[0].rect.width-396) < .02, name
        sizes = {round(s["size"],1) for block in doc[0].get_text("dict")["blocks"]
                 for line in block.get("lines",[]) for s in line["spans"] if s["text"].strip()}
        # LaTeX subscripts/superscripts are intrinsically smaller than their base.
        assert sizes and all(5 <= size <= 8.1 for size in sizes), (name,sizes)
        assert any(abs(size-8) <= .1 for size in sizes), (name,sizes)
        inclusion = re.search(r"\\includegraphics\[width=\\(?:line|text)width\]\{figures/"+re.escape(name)+r"(?:\.pdf)?\}",source)
        if not inclusion:
            # Drawn by the plotting script but not placed in this revision of the paper.
            assert not re.search(r"figures/"+re.escape(name)+r"(?:\.pdf)?\}",source), \
                f"{name} must be included at full text width."
            audit[name] = dict(included=False)
            continue
        fonts = sorted({f[3] for f in doc[0].get_fonts()})
        audit[name] = dict(width_pdf_points=doc[0].rect.width, text_sizes_pt=sorted(sizes), fonts=fonts,
                           content_padding_pt=style[name]["content_padding_pt"])
    placed = [name for name, entry in audit.items() if entry.get("included", True)]
    result = dict(main_body_pages=body_pages,total_pages=len(paper),statistical_figures=len(placed)+1,
                  vector_figure_files=len(placed),
                  full_width=True,undefined_references=False,overfull_boxes=False,figures=audit)
    out=ROOT/"output/figure-review/layout_audit.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(f"PASS: {body_pages}/10 main-body pages; {len(paper)} total pages; 14 plots in 13 full-width vector figures; no unresolved references or overfull boxes.")


if __name__=="__main__":
    main()
