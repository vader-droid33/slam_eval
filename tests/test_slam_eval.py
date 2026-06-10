"""Tests for slam_eval."""

import numpy as np
import pytest
import tempfile
from pathlib import Path

from slam_eval import load_tum, compute_ape, compute_rpe, AlignmentMethod
from slam_eval.trajectory import Trajectory


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_circle_tum(n=200, radius=2.0, noise=0.0, t_start=0.0, dt=0.05):
    """Synthetic circular trajectory as a TUM string."""
    lines = []
    for i in range(n):
        t = t_start + i * dt
        angle = 2 * np.pi * i / n
        x = radius * np.cos(angle) + np.random.randn() * noise
        y = radius * np.sin(angle) + np.random.randn() * noise
        z = 0.0
        # Identity quaternion
        lines.append(f"{t:.6f} {x:.6f} {y:.6f} {z:.6f} 0.0 0.0 0.0 1.0")
    return "\n".join(lines)


def _write_tum(content: str) -> Path:
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".tum", delete=False)
    f.write(content)
    f.flush()
    return Path(f.name)


# ── load_tum ──────────────────────────────────────────────────────────────────

def test_load_tum_basic():
    p = _write_tum(_make_circle_tum(50))
    traj = load_tum(p)
    assert len(traj) == 50
    assert traj.positions.shape == (50, 3)
    assert traj.orientations.shape == (50, 4)


def test_load_tum_name_override():
    p = _write_tum(_make_circle_tum(10))
    traj = load_tum(p, name="my_algo")
    assert traj.name == "my_algo"


def test_load_tum_comments_skipped():
    content = "# header\n" + _make_circle_tum(5)
    p = _write_tum(content)
    traj = load_tum(p)
    assert len(traj) == 5


def test_load_tum_missing_file():
    with pytest.raises(FileNotFoundError):
        load_tum("/nonexistent/path/traj.tum")


def test_load_tum_bad_columns():
    p = _write_tum("1.0 0.0 0.0\n")  # only 3 columns
    with pytest.raises(ValueError, match="8 columns"):
        load_tum(p)


def test_load_tum_empty():
    p = _write_tum("# just a comment\n")
    with pytest.raises(ValueError, match="no valid pose data"):
        load_tum(p)


# ── Trajectory ────────────────────────────────────────────────────────────────

def test_trajectory_path_length():
    # Straight line of 10m
    n = 11
    ts = np.linspace(0, 1, n)
    pos = np.column_stack([np.linspace(0, 10, n), np.zeros(n), np.zeros(n)])
    ori = np.tile([0, 0, 0, 1], (n, 1)).astype(float)
    traj = Trajectory(ts, pos, ori)
    assert abs(traj.path_length - 10.0) < 1e-9


def test_trajectory_duration():
    ts = np.array([100.0, 101.0, 105.0])
    pos = np.zeros((3, 3))
    ori = np.tile([0, 0, 0, 1.0], (3, 1))
    traj = Trajectory(ts, pos, ori)
    assert traj.duration == 5.0


# ── APE ───────────────────────────────────────────────────────────────────────

def test_ape_perfect_trajectory():
    """APE should be near zero when estimated == ground truth."""
    p = _write_tum(_make_circle_tum(100))
    est = load_tum(p, name="estimated")
    gt  = load_tum(p, name="ground_truth")
    result = compute_ape(est, gt, alignment=AlignmentMethod.NONE)
    assert result.ape_translation.rmse < 1e-6


def test_ape_with_noise():
    """APE should roughly equal injected noise level."""
    np.random.seed(42)
    noise = 0.05
    gt_content  = _make_circle_tum(200, noise=0.0)
    est_content = _make_circle_tum(200, noise=noise)
    gt  = load_tum(_write_tum(gt_content),  name="gt")
    est = load_tum(_write_tum(est_content), name="est")
    result = compute_ape(est, gt, alignment=AlignmentMethod.NONE)
    # RMSE should be in the same order of magnitude as noise
    assert 0.0 < result.ape_translation.rmse < noise * 5


def test_ape_alignment_se3():
    """SE3 alignment should produce lower APE than no alignment for offset trajectory."""
    np.random.seed(0)
    gt_str  = _make_circle_tum(100, noise=0.0)
    # Offset the estimated trajectory by 1m in X
    lines = _make_circle_tum(100, noise=0.0).split("\n")
    offset_lines = []
    for line in lines:
        parts = line.split()
        parts[1] = str(float(parts[1]) + 1.0)
        offset_lines.append(" ".join(parts))
    est_str = "\n".join(offset_lines)

    gt  = load_tum(_write_tum(gt_str),  name="gt")
    est = load_tum(_write_tum(est_str), name="est")

    result_none = compute_ape(est, gt, alignment=AlignmentMethod.NONE)
    result_se3  = compute_ape(est, gt, alignment=AlignmentMethod.SE3)
    assert result_se3.ape_translation.rmse < result_none.ape_translation.rmse


# ── RPE ───────────────────────────────────────────────────────────────────────

def test_rpe_populated():
    p = _write_tum(_make_circle_tum(100))
    est = load_tum(p, name="est")
    gt  = load_tum(p, name="gt")
    result = compute_rpe(est, gt, alignment=AlignmentMethod.NONE)
    assert result.rpe_translation.rmse >= 0
    assert len(result.rpe_translation.errors) == len(est) - 1


def test_rpe_delta():
    p = _write_tum(_make_circle_tum(100))
    est = load_tum(p, name="est")
    gt  = load_tum(p, name="gt")
    result = compute_rpe(est, gt, delta=5, alignment=AlignmentMethod.NONE)
    assert len(result.rpe_translation.errors) == len(est) - 5


# ── MetricResult ──────────────────────────────────────────────────────────────

def test_metric_result_str():
    p = _write_tum(_make_circle_tum(50))
    est = load_tum(p)
    gt  = load_tum(p)
    result = compute_ape(est, gt, alignment=AlignmentMethod.NONE)
    s = str(result.ape_translation)
    assert "RMSE" in s
    assert "Mean" in s


def test_metric_result_to_dict():
    p = _write_tum(_make_circle_tum(50))
    est = load_tum(p)
    gt  = load_tum(p)
    result = compute_ape(est, gt, alignment=AlignmentMethod.NONE)
    d = result.ape_translation.to_dict()
    assert set(d.keys()) >= {"rmse", "mean", "median", "std", "min", "max", "unit"}
