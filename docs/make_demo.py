"""Regenerate docs/demo.png from synthetic data (a circle with drift and noise)."""

from pathlib import Path

import numpy as np

from slam_eval import AlignmentMethod, Trajectory, compute_rpe, plot_trajectories

rng = np.random.default_rng(0)
n = 300
t = np.linspace(0.0, 30.0, n)
angle = np.linspace(0.0, 2 * np.pi, n)
yaw = angle + np.pi / 2
quats = np.column_stack([np.zeros(n), np.zeros(n), np.sin(yaw / 2), np.cos(yaw / 2)])
truth = np.column_stack([3 * np.cos(angle), 3 * np.sin(angle), np.zeros(n)])
drift = np.column_stack([np.linspace(0.0, 0.3, n), np.zeros(n), np.zeros(n)])
noisy = truth + drift + rng.normal(0.0, 0.02, truth.shape)

result = compute_rpe(
    Trajectory(t, noisy, quats, "Synthetic estimate"),
    Trajectory(t, truth, quats, "Synthetic ground truth"),
    alignment=AlignmentMethod.SE3,
)
plot_trajectories(result, Path(__file__).with_name("demo.png"), title="slam-eval demo (synthetic data)")
