"""slam-eval: Lightweight SLAM trajectory evaluation."""

from .trajectory import load_tum, Trajectory
from .metrics import compute_ape, compute_rpe, AlignmentMethod
from .plot import plot_trajectories, plot_error_heatmap

__version__ = "0.1.0"
__all__ = ["load_tum", "Trajectory", "compute_ape", "compute_rpe",
           "AlignmentMethod", "plot_trajectories", "plot_error_heatmap"]
