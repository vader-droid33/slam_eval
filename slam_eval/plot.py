"""
Visualisation: trajectory plots and APE error heatmaps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, TYPE_CHECKING

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.gridspec import GridSpec
from matplotlib.colors import Normalize

if TYPE_CHECKING:
    from .metrics import EvalResult


def plot_trajectories(
    result: "EvalResult",
    output_path: Optional[str | Path] = None,
    show: bool = False,
    title: Optional[str] = None,
) -> plt.Figure:
    if result.aligned_positions is None or result.gt_positions is None:
        raise ValueError("result must contain aligned_positions. Use compute_rpe().")

    est = result.aligned_positions
    gt = result.gt_positions
    ape_errors = result.ape_translation.errors
    rpe_errors = result.rpe_translation.errors

    fig = plt.figure(figsize=(14, 10))
    fig.patch.set_facecolor("#0f1117")
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)

    ax_traj = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[0, 1])
    ax_ape  = fig.add_subplot(gs[1, 0])
    ax_rpe  = fig.add_subplot(gs[1, 1])

    _style_axes(ax_traj, ax_heat, ax_ape, ax_rpe)

    # Panel 1: XY overlay
    ax_traj.plot(gt[:, 0], gt[:, 1], color="#4caf93", linewidth=1.8,
                 label=result.ground_truth_name, zorder=2)
    ax_traj.plot(est[:, 0], est[:, 1], color="#e07b54", linewidth=1.4,
                 linestyle="--", label=result.estimated_name, zorder=3)
    ax_traj.scatter(*gt[0, :2], color="#4caf93", s=60, zorder=4, marker="o")
    ax_traj.scatter(*gt[-1, :2], color="#4caf93", s=60, zorder=4, marker="s")
    ax_traj.set_xlabel("X (m)", color="#aaaaaa")
    ax_traj.set_ylabel("Y (m)", color="#aaaaaa")
    ax_traj.set_title("Trajectory Overlay (XY)", color="white", pad=8)
    ax_traj.legend(fontsize=8, facecolor="#1a1d27", labelcolor="white", framealpha=0.7)
    ax_traj.set_aspect("equal")

    # Panel 2: APE heatmap on path
    norm = Normalize(vmin=0, vmax=max(np.percentile(ape_errors, 95), 1e-6))
    cmap = plt.get_cmap("plasma")
    for i in range(len(est) - 1):
        ax_heat.plot(est[i:i+2, 0], est[i:i+2, 1],
                     color=cmap(norm(ape_errors[i])), linewidth=2.0)
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_heat, pad=0.02)
    cbar.set_label("APE (m)", color="#aaaaaa", fontsize=8)
    cbar.ax.yaxis.set_tick_params(color="#aaaaaa")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#aaaaaa", fontsize=7)
    ax_heat.set_xlabel("X (m)", color="#aaaaaa")
    ax_heat.set_ylabel("Y (m)", color="#aaaaaa")
    ax_heat.set_title("APE Error Heatmap", color="white", pad=8)
    ax_heat.set_aspect("equal")

    # Panel 3: APE over time
    t = np.linspace(0, 1, len(ape_errors))
    ax_ape.fill_between(t, 0, ape_errors, alpha=0.25, color="#e07b54")
    ax_ape.plot(t, ape_errors, color="#e07b54", linewidth=1.0)
    ax_ape.axhline(result.ape_translation.rmse, color="#ffcc44", linewidth=1.2,
                   linestyle="--", label=f"RMSE {result.ape_translation.rmse:.3f} m")
    ax_ape.set_xlabel("Normalised time", color="#aaaaaa")
    ax_ape.set_ylabel("Error (m)", color="#aaaaaa")
    ax_ape.set_title("APE Translation over Time", color="white", pad=8)
    ax_ape.legend(fontsize=8, facecolor="#1a1d27", labelcolor="white", framealpha=0.7)

    # Panel 4: RPE over time
    t_rpe = np.linspace(0, 1, len(rpe_errors))
    ax_rpe.fill_between(t_rpe, 0, rpe_errors, alpha=0.25, color="#7c9fe0")
    ax_rpe.plot(t_rpe, rpe_errors, color="#7c9fe0", linewidth=1.0)
    ax_rpe.axhline(result.rpe_translation.rmse, color="#ffcc44", linewidth=1.2,
                   linestyle="--", label=f"RMSE {result.rpe_translation.rmse:.3f} m")
    ax_rpe.set_xlabel("Normalised time", color="#aaaaaa")
    ax_rpe.set_ylabel("Error (m)", color="#aaaaaa")
    ax_rpe.set_title("RPE Translation over Time", color="white", pad=8)
    ax_rpe.legend(fontsize=8, facecolor="#1a1d27", labelcolor="white", framealpha=0.7)

    fig_title = title or f"{result.estimated_name}  vs  {result.ground_truth_name}"
    fig.suptitle(fig_title, color="white", fontsize=13, y=0.98)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"Plot saved -> {output_path}")

    if show:
        plt.show()

    return fig


def plot_error_heatmap(
    result: "EvalResult",
    output_path: Optional[str | Path] = None,
    show: bool = False,
) -> plt.Figure:
    if result.aligned_positions is None:
        raise ValueError("result must contain aligned_positions. Use compute_rpe().")

    est = result.aligned_positions
    ape_errors = result.ape_translation.errors

    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor("#0f1117")
    _style_axes(ax)

    norm = Normalize(vmin=0, vmax=max(np.percentile(ape_errors, 95), 1e-6))
    cmap = plt.get_cmap("plasma")
    for i in range(len(est) - 1):
        ax.plot(est[i:i+2, 0], est[i:i+2, 1],
                color=cmap(norm(ape_errors[i])), linewidth=2.5)

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("APE translation error (m)", color="#aaaaaa")
    cbar.ax.yaxis.set_tick_params(color="#aaaaaa")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#aaaaaa")

    ax.set_xlabel("X (m)", color="#aaaaaa")
    ax.set_ylabel("Y (m)", color="#aaaaaa")
    ax.set_title(
        f"APE Heatmap - {result.estimated_name}\nRMSE: {result.ape_translation.rmse:.4f} m",
        color="white", pad=10
    )
    ax.set_aspect("equal")

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"Heatmap saved -> {output_path}")

    if show:
        plt.show()

    return fig


def _style_axes(*axes: plt.Axes) -> None:
    for ax in axes:
        ax.set_facecolor("#1a1d27")
        ax.tick_params(colors="#aaaaaa", labelsize=8)
        ax.spines[:].set_color("#333344")
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_color("#aaaaaa")
