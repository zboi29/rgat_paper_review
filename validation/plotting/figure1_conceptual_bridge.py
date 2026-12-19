#!/usr/bin/env python3
"""Figure 1. A common rotor section and its generator chart, with exact row transfer.

See docs/tex/rgat_paper.tex, equations (defect, adjustment) and Exact bridge,
and docs/tex/si_rgat_paper.tex, S1–S4 and §3, Exact finite-angle transfer.
In the basis (i,j,1), unit quaternions with zero k component form a great
2-sphere in S³. Viewing its positive-real hemisphere along the real axis
makes the first two projected components visible without distorting labels.
All distances and probabilities use the original unit vectors.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle


def rotor(u):
    """Evaluate R on planar generators of shape (...,2), including the origin."""
    r = np.linalg.norm(u, axis=-1, keepdims=True)
    return np.concatenate((np.sinc(r / np.pi) * u, np.cos(r)), axis=-1)


def short_arc(a, b):
    """Sample the shortest great-circle arc to the nearer lift (SI S1)."""
    if a @ b < 0:
        b = -b
    t = np.linspace(0, 1, 101)[:, None]
    ray = (1 - t) * a + t * b
    return ray / np.linalg.norm(ray, axis=1, keepdims=True)


def probabilities(scores):
    weights = np.exp(scores - np.max(scores))
    return weights / weights.sum()


def bridge(query, keys, tau):
    """Return geometric, dot-product and corrected probabilities at T = 4τ."""
    temperature = 4 * tau
    cosine = np.abs(rotor(keys) @ rotor(query))
    distance = 2 * np.arccos(np.clip(cosine, 0, 1))
    defect = distance**2 - 4 * np.sum((query - keys) ** 2, axis=1)
    x = keys @ query / tau
    b = -(np.sum(keys**2, axis=1) + defect / 4) / (2 * tau)
    g = -(distance**2) / (2 * temperature)
    np.testing.assert_allclose(g - g[0], (x + b) - (x + b)[0], atol=1e-14, rtol=1e-14)
    return np.array([probabilities(z) for z in (g, x, x + b)])


def generate_figure_1(output_dir):
    """Render the fixed, finite-angle experiment as vector PDF and preview."""
    folder = Path(output_dir)
    folder.mkdir(exist_ok=True, parents=True)
    q = np.array([0.56, 0.08])
    angles = np.deg2rad([55, 145, 215, 305])
    keys = 0.92 * np.column_stack((np.cos(angles), np.sin(angles)))
    rows = bridge(q, keys, 0.30)
    points = rotor(np.vstack((q, keys)))
    # This view must show the actual minimizing representative of every key.
    if np.min(points[1:] @ points[0]) <= 0:
        raise ValueError("The illustrated section requires a common nearest lift")
    ink, blue, red, grid = "#122b43", "#146390", "#be392f", "#b8ced7"
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "mathtext.fontset": "dejavusans",
        }
    ):
        fig = plt.figure(figsize=(4.9, 3.07))
        for panel in range(2):
            ax = fig.add_axes([0.025 + panel * 0.50, 0.295, 0.45, 0.615])
            ax.set(aspect="equal", xlim=(-1.17, 1.17), ylim=(-1.12, 1.12))
            ax.set_axis_off()
            ax.set_title(
                ("a   Rotor section", "b   Generator plane")[panel],
                color=ink,
                fontweight="bold",
                pad=1,
                fontsize=10,
            )
            if panel == 0:
                ax.add_patch(Circle((0, 0), 1, fc="#eef6fa", ec="#8faab8", lw=0.8))
                t = np.linspace(-np.pi / 2, np.pi / 2, 160)
                for c in np.sin(np.arange(-3, 4) * np.pi / 8):
                    ax.plot(c * np.cos(t), np.sin(t), color=grid, lw=0.52)
                    ax.plot(np.sin(t), c * np.cos(t), color=grid, lw=0.52)
                xy = points[:, :2]
            else:
                ax.add_patch(Circle((0, 0), 0.92, fc="#f8fafb", ec="#8faab8", lw=0.8, ls="--"))
                ax.axhline(0, color=grid, lw=0.65)
                ax.axvline(0, ymin=0.06, ymax=0.94, color=grid, lw=0.65)
                xy = np.vstack((q, keys))
            for j, k in enumerate(xy[1:], 1):
                if panel == 0:
                    arc = short_arc(points[0], points[j])
                    ax.plot(*arc[:, :2].T, color=blue, lw=0.65 + 5 * rows[0, j - 1])
                else:
                    ax.plot(*np.stack((q, k)).T, color=blue, lw=1, ls="--")
                ax.scatter(*k, s=29, c=blue, ec="white", lw=0.6, zorder=3)
                ax.annotate(
                    str(j),
                    k,
                    xytext=np.sign(k) * (14 if panel == 0 else 8),
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    weight="bold",
                    color=ink,
                )
            ax.scatter(*xy[0], s=132, c=red, marker="*", ec="white", lw=0.65, zorder=4)
            ax.annotate(
                (r"$\mu$", r"$q$")[panel],
                xy[0],
                xytext=(9, -3),
                textcoords="offset points",
                color=red,
                fontsize=11,
            )
        for j, name in enumerate(("Key", "1", "2", "3", "4")):
            x = 0.135 + 0.184 * j
            fig.text(x, 0.278, name, ha="center", weight="bold", color=ink)
            for i, label in enumerate(("Rotor", "Dot", "Corrected")):
                fig.text(
                    x,
                    0.195 - i * 0.084,
                    label if j == 0 else f"{rows[i, j - 1]:.4f}",
                    ha="center",
                    color=ink if i == 1 else blue,
                )
        pdf, png = (folder / f"figure_1_conceptual_bridge.{s}" for s in ("pdf", "png"))
        fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(png, dpi=200)
        plt.close(fig)
    return str(pdf), str(png)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default="results/figures")
    parser.add_argument(
        "--seed", type=int, help="Accepted for v1 commands. The v2 construction is deterministic."
    )
    args = parser.parse_args()
    for path in generate_figure_1(args.output_dir):
        print(path)
