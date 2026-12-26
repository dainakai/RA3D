"""Recreate the first-plane comparison from the aggregate recording audit."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure


def plot(record):
    """Compare strict matches on either side of the historical depth limit."""
    audit = record["recordings"]["260745"]["first_plane_contrast"]
    selection = audit["by_depth"]["budget_2000"]["strict"]
    cutoff = audit["shared_through_um"] / 1000
    methods = ["published", "control", "aligned"]
    labels = ["Published tracks", "Updated, original range", "Updated, shifted range"]
    colors = ["#52647d", "#167572", "#1254a2"]
    ink = "#14243c"
    fig = Figure(figsize=(10.1, 3.85), facecolor="white")
    fig.text(0.025, 0.91, "Which mergers did the detector recover?", fontsize=16, weight="bold", color=ink)
    fig.text(
        0.025,
        0.83,
        "Recording 260745  /  Same ranked triplet model  /  2,000 reviews per run  /  Strict 3D matching",
        fontsize=10,
        color="#41546b",
    )
    for j, (region, title) in enumerate(
        (("shared", f"Depth up to {cutoff:g} mm"), ("beyond", f"Beyond {cutoff:g} mm"))
    ):
        counts = selection[region]
        n = counts["truth"]
        values = [counts["matched"][key] for key in methods]
        ax = fig.add_axes([0.253 + 0.39 * j, 0.15, 0.265, 0.485])
        ax.set_title(f"{title} · {n:,} mergers", fontsize=11, weight="bold", loc="left", color=ink, pad=11)
        ax.set(xlim=(0, 1), ylim=(2.55, -0.55))
        ax.set_yticks(range(3), labels=labels if j == 0 else [""] * 3)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=10, pad=8, colors=ink)
        ax.tick_params(axis="x", labelsize=9, colors="#52647d")
        ax.barh(range(3), [1] * 3, height=0.44, color="#e6ecf2")
        ax.barh(range(3), [v / n for v in values], height=0.44, color=colors)
        for k, value in enumerate(values):
            ax.text(1.04, k, f"{value:,} / {n:,}", color=ink, va="center", fontsize=10)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New SVG or PNG file")
    args = parser.parse_args()
    ext = args.output.suffix.lower()[1:]
    if ext not in ("svg", "png"):
        parser.error("Use a .svg or .png extension")
    source = Path(__file__).resolve().parents[1] / "docs/validation-records.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    with mpl.rc_context({"svg.hashsalt": "ra3d-depth", "font.family": "DejaVu Sans"}):
        fig = plot(data)
        metadata = {"Date": None, "Title": "Strict 3D matches by contact depth"} if ext == "svg" else None
        buffer = BytesIO()
        fig.savefig(buffer, format=ext, dpi=150, metadata=metadata)
    payload = buffer.getvalue()
    if ext == "svg":
        payload = b"\n".join(line.rstrip() for line in payload.splitlines()) + b"\n"
    with args.output.open("xb") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
