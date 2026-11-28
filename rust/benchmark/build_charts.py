# Part of the unofficial Rust port's benchmark (rust/benchmark); Apache-2.0, as the repository.
"""Draws the charts of the comparison with the original, from results.jsonl.

    python build_charts.py

Writes ``assets/speed-{light,dark}.svg`` and ``assets/memory-{light,dark}.svg``
beside this file. The charts take their look from the repository's own board
charts (``docs/build_figures.py``): the same canvases, type, bar geometry and
the same two bar colours, the highlighted one for this port and the gray one
for the original. Every number comes from ``results.jsonl``, the raw lines of
the runs; none is typed here.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "docs"))
import build_figures as figures  # pylint: disable=wrong-import-position

CLIP = 10.77
WIDTH, LEFT, RIGHT = 1040.0, 330.0, 150.0
SYSTEMS = (  # label, what the result line's "system" starts with, this port's?
    ("original, PyTorch on the CPU", "original", False),
    ("port, CPU", "Rust port, cpu", True),
    ("port, Radeon RX 7900 XT", "Rust port, rocm:0", True),
)


def results():
    with open(os.path.join(HERE, "results.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def pick(rows, mode, prefix):
    """The run of ``mode`` on the 10.77 s clip by the system named ``prefix``."""
    found = [
        r for r in rows if not r.get("before_cpu_optimisation") and
        r.get("run") in ("orig_render", "bench_speed") and
        r.get("mode") == mode and abs(r.get("clip_s", 0) - CLIP) < 0.01 and
        r["system"].startswith(prefix)
    ]
    if len(found) != 1:
        raise ValueError(f"{len(found)} runs for {mode} / {prefix}")
    return found[0]


def bar(palette, y, value, scale, ours, label, note):
    """One row: its name, its bar, the value at the bar's tip."""
    plot = WIDTH - LEFT - RIGHT
    width = max(plot * value / scale, 4.0)
    fill = palette["ours"] if ours else palette["others"]
    size = figures.BAR
    return [
        # square at the baseline, 4 px rounded at the data end
        f'<path d="M{LEFT:.1f},{y:.1f} h{width - 4:.1f} a4,4 0 0 1 4,4'
        f' v{size - 8} a4,4 0 0 1 -4,4 h-{width - 4:.1f} z" fill="{fill}"/>',
        figures._text(LEFT - 14, y + size - 5, label, 16, palette["text"], anchor="end"),
        # the value, on a halo of the canvas colour so the dashed mark does
        # not run through its digits
        figures._text(LEFT + width + 8, y + size - 5, note, 15, palette["text"], "600",
                      mono=True).replace(
                          "<text ", f'<text stroke="{palette["surface"]}" stroke-width="6"'
                          ' stroke-linejoin="round" paint-order="stroke" ', 1),
    ]


def chart(mode, title, panels, ticks, unit, footer, mark=None):
    """Panels of horizontal bars on one scale.

    ``panels`` is [(heading, [(label, value, ours, note)])]; ``mark`` is a
    (value, text) drawn as a dashed line across every panel.
    """
    palette = figures.PALETTES[mode]
    scale = ticks[-1]
    plot = WIDTH - LEFT - RIGHT
    slot = figures.SLOT
    top = 74.0
    heights = [30 + slot * len(rows) + 22 for _, rows in panels]
    height = top + sum(heights) + 44
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH:.0f}" height="{height:.0f}"'
        f' viewBox="0 0 {WIDTH:.0f} {height:.0f}" role="img" aria-label="{figures._e(title)}">',
        f'<rect width="100%" height="100%" fill="{palette["surface"]}"/>',
        figures._text(28, 36, title, 16, palette["body"]),
    ]
    bottom = top + sum(heights) - 22
    for tick in ticks:
        x = LEFT + plot * tick / scale
        out.append(f'<line x1="{x:.1f}" y1="{top + 14:.1f}" x2="{x:.1f}" y2="{bottom:.1f}"'
                   f' stroke="{palette["rule"]}" stroke-width="1"/>')
        out.append(
            figures._text(x, bottom + 18, f"{tick:g}{unit}", 13.5, palette["muted"],
                          anchor="middle", mono=True))
    if mark:
        x = LEFT + plot * mark[0] / scale
        out.append(f'<line x1="{x:.1f}" y1="{top + 14:.1f}" x2="{x:.1f}" y2="{bottom:.1f}"'
                   f' stroke="{palette["muted"]}" stroke-width="1.5" stroke-dasharray="5 4"/>')
        out.append(figures._text(x + 6, top + 10, mark[1], 13.5, palette["muted"]))
    y = top
    for (heading, rows), panel_height in zip(panels, heights):
        out.append(figures._text(28, y + 20, heading, 15, palette["body"], "600"))
        for i, (label, value, ours, note) in enumerate(rows):
            out.extend(
                bar(palette, y + 30 + slot * i + (slot - figures.BAR) / 2, value, scale, ours,
                    label, note))
        y += panel_height
    out.append(
        figures._text(WIDTH - 28, height - 18, footer, 13, palette["muted"], anchor="end",
                      mono=True))
    out.append("</svg>")
    return "\n".join(out)


def main():
    rows = results()
    speed = []
    for heading, mode in (("Offline model", "offline"),
                          ("Realtime model, streaming in 500 ms pushes", "streaming")):
        panel = []
        for label, prefix, ours in SYSTEMS:
            seconds = pick(rows, mode, prefix)["warm_p50_s"]
            shown = f"{seconds:.2f}" if seconds < 10 else f"{seconds:.1f}"
            panel.append((label, seconds, ours, f"{shown} s  ({CLIP / seconds:.2g}x)"))
        speed.append((heading, panel))
    memory = []
    for label, prefix, ours in SYSTEMS:
        run = pick(rows, "offline", prefix)
        gigabytes = run.get("peak_memory_gb", run.get("peak_working_set_gb"))
        memory.append((label, gigabytes, ours, f"{gigabytes:.1f} GB"))
    footer = "Ryzen 7 7800X3D, Radeon RX 7900 XT - rust/benchmark/results.jsonl"
    os.makedirs(os.path.join(HERE, "assets"), exist_ok=True)
    for mode in ("light", "dark"):
        figures.write(
            os.path.join(HERE, "assets", f"speed-{mode}.svg"),
            chart(mode,
                  f"Seconds to process {CLIP:g} s of speech, lower is better. In brackets: "
                  "times real time.",
                  speed, (0, 10, 20, 30, 40, 50),
                  " s",
                  footer,
                  mark=(CLIP, "real time")))
        figures.write(
            os.path.join(HERE, "assets", f"memory-{mode}.svg"),
            chart(mode,
                  f"Peak memory of the process, offline, {CLIP:g} s of speech. Lower is better.",
                  [("Offline model", memory)], (0, 2, 4, 6, 8), " GB", footer))
    print("wrote assets/speed-{light,dark}.svg and assets/memory-{light,dark}.svg")


if __name__ == "__main__":
    main()
