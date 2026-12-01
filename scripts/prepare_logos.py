#!/usr/bin/env python3
"""Freeze the provider logos in figures/logos/*.svg as Matplotlib path data.

Run once after replacing an SVG: python3 scripts/prepare_logos.py
Needs svgelements (pip install svgelements==1.9.6); the plotting script then
reads only figures/data/logo_paths.json, so it keeps its existing dependencies.
Arcs become cubic Beziers; each logo is centered in a unit square, y pointing up.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from svgelements import (SVG, Arc, Close, CubicBezier, Line, Move, Path as SvgPath,
                         QuadraticBezier)

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "claude": "https://upload.wikimedia.org/wikipedia/commons/b/b0/Claude_AI_symbol.svg",
    "openai": "https://upload.wikimedia.org/wikipedia/commons/6/66/OpenAI_logo_2025_%28symbol%29.svg",
    "google": "https://upload.wikimedia.org/wikipedia/commons/c/c1/Google_%22G%22_logo.svg",
}
MOVETO, LINETO, CURVE3, CURVE4, CLOSEPOLY = 1, 2, 3, 4, 79


def convert(path):
    path = SvgPath(path)
    path.approximate_arcs_with_cubics()
    vertices, codes = [], []
    for seg in path:
        if isinstance(seg, Move):
            pts, code = [seg.end], MOVETO
        elif isinstance(seg, Line):
            pts, code = [seg.end], LINETO
        elif isinstance(seg, QuadraticBezier):
            pts, code = [seg.control, seg.end], CURVE3
        elif isinstance(seg, CubicBezier):
            pts, code = [seg.control1, seg.control2, seg.end], CURVE4
        elif isinstance(seg, Close):
            pts, code = [seg.end], CLOSEPOLY
        else:
            raise TypeError(f"Unsupported segment after arc conversion: {type(seg).__name__}")
        assert not isinstance(seg, Arc)
        vertices += [(float(p.x), float(p.y)) for p in pts]
        codes += [code]*len(pts)
    return vertices, codes


def main():
    out = {}
    for name, url in SOURCES.items():
        source = ROOT / "figures/logos" / f"{name}.svg"
        parts = []
        for element in SVG.parse(str(source)).elements():
            if isinstance(element, SvgPath) and element.fill is not None and element.fill.value is not None:
                vertices, codes = convert(element)
                parts.append(dict(color=element.fill.hex[:7].upper(), vertices=vertices, codes=codes))
        xs = [x for p in parts for x, _ in p["vertices"]]
        ys = [y for p in parts for _, y in p["vertices"]]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        scale = max(x1-x0, y1-y0)
        for p in parts:
            p["vertices"] = [[round((x-(x0+x1)/2)/scale+.5, 6), round(((y0+y1)/2-y)/scale+.5, 6)]
                             for x, y in p["vertices"]]
        out[name] = dict(source=url, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                         aspect=round((x1-x0)/(y1-y0), 6), parts=parts)
    target = ROOT / "figures/data/logo_paths.json"
    target.write_text(json.dumps(out, indent=1)+"\n")
    print(f"Wrote {target.relative_to(ROOT)}: " +
          ", ".join(f"{k} ({len(v['parts'])} part{'s'*(len(v['parts'])>1)})" for k, v in out.items()))


if __name__ == "__main__":
    main()
