"""Plot collision recovery and three reconstruction intervals from the paired optical audit."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np


def plot(report):
    bins = report["combined_by_truth_depth"]
    edges = np.array(bins["edges_um"]) / 1000
    x = (edges[1:] + edges[:-1]) / 2
    truth = np.array(bins["truth"])
    blue, ink, muted = "#165d91", "#132f49", "#425c71"
    fig = Figure(figsize=(11.0, 5.3), facecolor="white")
    fig.text(
        0.02,
        0.927,
        "Which contacts fall outside the reconstructed depth range?",
        fontsize=16,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.02,
        0.865,
        "Same 2,048 synthetic image pairs   /   Combined detector   /   444 reviews per run",
        fontsize=10.5,
        color=muted,
    )
    fig.text(0.02, 0.782, "Truth events", color=muted, fontsize=10)
    ax = fig.add_axes([0.196, 0.127, 0.79, 0.69])
    for center, count in zip(x, truth, strict=True):
        ax.text(center, 3.24, str(count), ha="center", va="center", color=muted, fontsize=10)
    ax.axvspan(20, 82.3, color="#f0f7f6", zorder=-1)
    rows = [("reference", "Reference"), ("short", "Shorter range"), ("wide", "Wider range")]
    for i, (key, label) in enumerate(rows):
        bottom = 2.24 - i
        data = report["arms"][key]
        hits = np.array(bins[key])
        if hits.sum() != data["detection"]["combined"]["matched"] or np.any(hits > truth):
            raise ValueError("Counts disagree with the paired audit")
        optics = data["optics"]
        start = (optics["reconstruction_start_um"] - data["render"]["primary_front_um"]) / 1000
        stop = start + (optics["slice_count"] - 1) * optics["slice_spacing_um"] / 1000
        fig.text(0.02, 0.655 - i * 0.202, label, fontsize=11, weight="bold", color=ink)
        fig.text(0.02, 0.603 - i * 0.202, f"{hits.sum()} of {truth.sum()} matched", fontsize=9.5, color=muted)
        ax.bar(x, 0.58, 0.90 * np.diff(edges), bottom=bottom, color="#dce6ed")
        ax.bar(x, 0.58 * hits / truth, 0.90 * np.diff(edges), bottom=bottom, color=blue)
        for center, n, total in zip(x, hits, truth, strict=True):
            ax.text(
                center,
                bottom + 0.29,
                str(n),
                va="center",
                ha="center",
                color="white" if n / total > 0.7 else ink,
                fontsize=10,
                weight="bold",
            )
        ax.plot([start, stop], [bottom - 0.075] * 2, lw=2.2, color="#167566", marker="|", ms=8, mew=1.8)
    ax.set(xlim=(-21.5, 123.8), ylim=(-0.05, 3.43), yticks=[])
    ax.set_xticks(
        [-20, 0, 20, 40, 60, 82.3, 102.3, 122.3], ["−20", "0", "20", "40", "60", "82.3", "102.3", "122.3"]
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=muted)
    ax.set_xlabel("Labeled depth from the front of the volume (mm)", color=ink, labelpad=9)
    fig.text(0.02, 0.106, "Bar height = recall", color=blue, fontsize=9.5)
    fig.text(0.02, 0.059, "Line = depth range", color="#167566", fontsize=9.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    path = parser.parse_args().output
    ext = path.suffix.lower().lstrip(".")
    if ext not in ("png", "svg"):
        parser.error("Use a new .png or .svg file")
    source = Path(__file__).resolve().parents[1] / "docs/optical-benchmark.json"
    with mpl.rc_context(
        {"svg.hashsalt": "ra3d-optics", "svg.fonttype": "none", "font.family": "DejaVu Sans"}
    ):
        fig = plot(json.loads(source.read_text(encoding="utf-8")))
        out = BytesIO()
        metadata = {"Date": None, "Title": "Paired collision matches by true depth"} if ext == "svg" else None
        fig.savefig(out, format=ext, dpi=125, metadata=metadata)
    data = out.getvalue()
    if ext == "svg":
        data = b"\n".join(s.rstrip() for s in data.splitlines()) + b"\n"
    with path.open("xb") as stream:
        stream.write(data)


if __name__ == "__main__":
    main()
