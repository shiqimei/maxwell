#!/usr/bin/env python3
"""Generate a clean, zero-dependency SVG performance progression line chart from benchmarks/history.jsonl."""
from __future__ import annotations
import json
from html import escape
from pathlib import Path
from textwrap import wrap

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "benchmarks" / "history.jsonl"
OUT_SVG = ROOT / "benchmarks" / "perf_curve.svg"


def main():
    rows = [json.loads(l) for l in HIST.read_text(encoding="utf-8").splitlines() if l.strip()]
    for row in rows:
        ranks = row.get("decode_by_rank")
        if ranks and len(ranks) == 2:
            row.setdefault("mini_decode", ranks[1])
    labels = [wrap(r["label"], width=16) for r in rows]
    ML, MR, MT, MB = 78, 72, 78, 56 + max(map(len, labels)) * 13
    W, H = max(1000, ML + MR + 112 * (len(rows) - 1)), MT + 340 + MB
    PW, PH = W - ML - MR, H - MT - MB

    series = [
        ("cluster_decode", "Cluster Aggregate Decode (tok/s)", "#38bdf8"),
        ("train_orpo", "Synchronized ORPO Train (tok/s)", "#f472b6"),
        ("spec_b1", "B=1 (speculative estimate from v4)", "#4ade80"),
        ("lookup_b1", "B=1 prompt lookup (measured, Pro)", "#fbbf24"),
        ("mini_decode", "Mac Mini batched decode (tok/s)", "#c4b5fd"),
        ("mini_rollout", "Mini greedy rollout incl. prefill", "#fb923c"),
        ("mini_train", "Mini ORPO train (standalone)", "#2dd4bf"),
    ]
    series = [s for s in series if any(r.get(s[0]) is not None for r in rows)]
    max_y = max(r[k] for r in rows for k, _, _ in series if r.get(k) is not None)
    # Round up nicely
    step_y = 500 if max_y > 1500 else 250
    top_y = ((int(max_y) // step_y) + 1) * step_y

    def sx(i: int) -> float:
        if len(rows) == 1:
            return ML + PW / 2
        return ML + (i / (len(rows) - 1)) * PW

    def sy(v: float) -> float:
        return MT + PH - (v / top_y) * PH

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="{ML}" y="34" fill="#f8fafc" font-family="ui-sans-serif,system-ui,sans-serif" font-size="18" font-weight="700">'
        'metal-rl-engine · Throughput progression</text>',
        f'<text x="{W-MR}" y="33" text-anchor="end" font-family="sans-serif" font-size="13" '
        'fill="#cbd5e1">M4 Pro + M4  /  tokens per second</text>',
    ]

    # Grid lines + Y labels
    for yv in range(0, top_y + 1, step_y):
        yy = sy(yv)
        svg.append(f'<line x1="{ML}" y1="{yy:.1f}" x2="{W - MR}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        svg.append(
            f'<text x="{ML - 27}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" '
            f'font-family="ui-monospace,monospace" font-size="11">{yv}</text>'
        )

    # X axis labels
    for i, r in enumerate(rows):
        xx = sx(i)
        svg.append(f'<line x1="{xx:.1f}" y1="{MT}" x2="{xx:.1f}" y2="{MT + PH}" stroke="#1e293b" stroke-dasharray="3,4" stroke-width="1"/>')
        svg.append(
            f'<text x="{xx:.1f}" y="{MT + PH + 20}" text-anchor="middle" fill="#e2e8f0" '
            f'font-family="ui-monospace,monospace" font-size="12" font-weight="600">{escape(r["ver"])}</text>'
        )
        for j, line in enumerate(labels[i]):
            svg.append(
                f'<text x="{xx:.1f}" y="{MT + PH + 37 + j*13}" text-anchor="middle" fill="#b6c5db" '
                f'font-family="ui-sans-serif,system-ui,sans-serif" font-size="11">{escape(line)}</text>'
            )

    # Legend
    lx = ML
    for key, name, color in series:
        svg.append(f'<rect x="{lx}" y="52" width="12" height="4" fill="{color}" rx="2"/>')
        svg.append(
            f'<text x="{lx + 18}" y="58" fill="#cbd5e1" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12">{name}</text>'
        )
        lx += 265

    # Curves + data points + value labels
    for key, name, color in series:
        # An unmeasured metric stays blank. Do not carry over results from a different workload.
        pts = [(i, sx(i), sy(r[key]), r[key]) for i, r in enumerate(rows) if r.get(key) is not None]
        for (i, x, y, _), (j, x2, y2, _) in zip(pts, pts[1:]):
            dash = ' stroke-dasharray="5,6"' if j > i + 1 else ''
            svg.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="3"{dash}/>')
        for i, x, y, val in pts:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#0f172a" stroke-width="1.5"><title>{escape(rows[i]["notes"])}</title></circle>')
            # The speculative estimate can sit close to the Mini rate.
            below = key in ("mini_decode", "mini_train") or (key == "spec_b1" and not rows[i].get("mini_decode"))
            dy = 15 if below else -9
            if key == "cluster_decode" and i + 1 < len(rows) and rows[i + 1].get(key) is not None and y - sy(rows[i + 1][key]) > 48:
                x -= 16
            if key == "train_orpo" and rows[i].get("cluster_decode") is not None and abs(y - sy(rows[i]["cluster_decode"])) < 18:
                dy -= 15
            svg.append(
                f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" fill="{color}" '
                f'font-family="ui-monospace,monospace" font-size="11" font-weight="700">{val:.1f}</text>'
            )

    svg.append("</svg>")
    OUT_SVG.write_text("\n".join(svg) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_SVG} ({len(rows)} milestones, top_y={top_y})")


if __name__ == "__main__":
    main()
