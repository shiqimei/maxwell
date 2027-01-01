#!/usr/bin/env python3
"""Generate a clean, zero-dependency SVG performance progression line chart from benchmarks/history.jsonl."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "benchmarks" / "history.jsonl"
OUT_SVG = ROOT / "benchmarks" / "perf_curve.svg"


def main():
    rows = [json.loads(l) for l in HIST.read_text(encoding="utf-8").splitlines() if l.strip()]
    W, H = 960, 440
    ML, MR, MT, MB = 78, 36, 62, 74
    PW, PH = W - ML - MR, H - MT - MB

    series = [
        ("cluster_decode", "Cluster Aggregate Decode (tok/s)", "#38bdf8"),
        ("train_orpo", "Synchronized ORPO Train (tok/s)", "#f472b6"),
        ("spec_b1", "B=1 Latency / SpecDecode (tok/s)", "#4ade80"),
    ]
    max_y = max(max(r[k] for k, _, _ in series) for r in rows)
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
        'metal-rl-engine — Apple Silicon (Jarvis M4 Pro + Mac Mini M4) Throughput Progression</text>',
    ]

    # Grid lines + Y labels
    for yv in range(0, top_y + 1, step_y):
        yy = sy(yv)
        svg.append(f'<line x1="{ML}" y1="{yy:.1f}" x2="{W - MR}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        svg.append(
            f'<text x="{ML - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" '
            f'font-family="ui-monospace,monospace" font-size="11">{yv}</text>'
        )

    # X axis labels
    for i, r in enumerate(rows):
        xx = sx(i)
        svg.append(f'<line x1="{xx:.1f}" y1="{MT}" x2="{xx:.1f}" y2="{MT + PH}" stroke="#1e293b" stroke-dasharray="3,4" stroke-width="1"/>')
        svg.append(
            f'<text x="{xx:.1f}" y="{MT + PH + 20}" text-anchor="middle" fill="#e2e8f0" '
            f'font-family="ui-monospace,monospace" font-size="12" font-weight="600">{r["ver"]}</text>'
        )
        svg.append(
            f'<text x="{xx:.1f}" y="{MT + PH + 36}" text-anchor="middle" fill="#94a3b8" '
            f'font-family="ui-sans-serif,system-ui,sans-serif" font-size="10">{r["label"]}</text>'
        )

    # Legend
    lx = ML
    for key, name, color in series:
        svg.append(f'<rect x="{lx}" y="44" width="12" height="4" fill="{color}" rx="2"/>')
        svg.append(
            f'<text x="{lx + 18}" y="50" fill="#cbd5e1" font-family="ui-sans-serif,system-ui,sans-serif" font-size="11">{name}</text>'
        )
        lx += 265

    # Curves + data points + value labels
    for key, name, color in series:
        pts = [(sx(i), sy(r[key]), r[key]) for i, r in enumerate(rows)]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round" points="{poly}"/>')
        for x, y, val in pts:
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#0f172a" stroke-width="1.5"/>')
            dy = -9 if key != "spec_b1" else 15
            svg.append(
                f'<text x="{x:.1f}" y="{y + dy:.1f}" text-anchor="middle" fill="{color}" '
                f'font-family="ui-monospace,monospace" font-size="11" font-weight="700">{val:.0f}</text>'
            )

    svg.append("</svg>")
    OUT_SVG.write_text("\n".join(svg) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_SVG} ({len(rows)} milestones, top_y={top_y})")


if __name__ == "__main__":
    main()
