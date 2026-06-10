"""Tests for slam_eval.evaluate using synthetic TUM trajectories."""

import math
import tempfile
from pathlib import Path

import pytest

from slam_eval.evaluate import (
    _count_poses,
    _path_length,
    find_matches,
    TrajectoryResult,
)


def write_tum(path: Path, poses: list[tuple]):
    """Write a minimal TUM file. poses = list of (t, x, y, z)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for t, x, y, z in poses:
            f.write(f"{t:.6f} {x:.6f} {y:.6f} {z:.6f} 0.0 0.0 0.0 1.0\n")


def straight_line(n=100, length=10.0, t0=0.0, dt=0.1):
    return [(t0 + i * dt, i * length / n, 0.0, 0.0) for i in range(n)]


def noisy_line(n=100, length=10.0, noise=0.02, t0=0.0, dt=0.1):
    import random
    random.seed(42)
    return [
        (t0 + i * dt, i * length / n + random.gauss(0, noise), random.gauss(0, noise), 0.0)
        for i in range(n)
    ]


# ──────────────────────────────────────────────
# Unit tests for helper functions
# ──────────────────────────────────────────────

def test_count_poses():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "traj.tum"
        write_tum(p, straight_line(50))
        assert _count_poses(p) == 50


def test_path_length_straight():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "traj.tum"
        poses = straight_line(n=100, length=10.0)
        write_tum(p, poses)
        length = _path_length(p)
        assert abs(length - 10.0) < 0.1, f"Expected ~10.0m, got {length}"


def test_path_length_circle():
    """Circle of radius r should have circumference 2πr."""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "circle.tum"
        n = 360
        r = 5.0
        poses = [
            (i * 0.01, r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), 0.0)
            for i in range(n + 1)
        ]
        write_tum(p, poses)
        length = _path_length(p)
        expected = 2 * math.pi * r
        assert abs(length - expected) < 0.2, f"Expected ~{expected:.2f}m, got {length}"


def test_count_poses_ignores_comments():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "traj.tum"
        with open(p, "w") as f:
            f.write("# this is a comment\n")
            f.write("# another comment\n")
            f.write("\n")
            for t, x, y, z in straight_line(10):
                f.write(f"{t:.6f} {x:.6f} {y:.6f} {z:.6f} 0 0 0 1\n")
        assert _count_poses(p) == 10


# ──────────────────────────────────────────────
# File matching tests
# ──────────────────────────────────────────────

def test_find_matches_exact():
    with tempfile.TemporaryDirectory() as tmp:
        est_dir = Path(tmp) / "est"
        gt_dir = Path(tmp) / "gt"
        write_tum(est_dir / "run_01.tum", straight_line())
        write_tum(gt_dir / "run_01.tum", straight_line())

        matches = find_matches(est_dir, gt_dir)
        assert len(matches) == 1
        est, gt, algo, run = matches[0]
        assert run == "run_01"
        assert gt is not None


def test_find_matches_nested_by_algo():
    with tempfile.TemporaryDirectory() as tmp:
        est_dir = Path(tmp) / "est"
        gt_dir = Path(tmp) / "gt"

        write_tum(est_dir / "fast_lio" / "run_01.tum", straight_line())
        write_tum(est_dir / "kiss_icp" / "run_01.tum", noisy_line())
        write_tum(gt_dir / "run_01.tum", straight_line())

        matches = find_matches(est_dir, gt_dir)
        assert len(matches) == 2
        algos = {m[2] for m in matches}
        assert algos == {"fast_lio", "kiss_icp"}
        # All matched
        assert all(m[1] is not None for m in matches)


def test_find_matches_no_gt():
    with tempfile.TemporaryDirectory() as tmp:
        est_dir = Path(tmp) / "est"
        gt_dir = Path(tmp) / "gt"
        gt_dir.mkdir()

        write_tum(est_dir / "run_99.tum", straight_line())

        matches = find_matches(est_dir, gt_dir)
        assert len(matches) == 1
        _, gt, _, _ = matches[0]
        assert gt is None  # No matching GT → should still appear with gt=None


def test_find_matches_prefix_strip():
    """fast_lio_run_01.tum should match run_01.tum in gt."""
    with tempfile.TemporaryDirectory() as tmp:
        est_dir = Path(tmp) / "est"
        gt_dir = Path(tmp) / "gt"

        write_tum(est_dir / "fast_lio_run_01.tum", noisy_line())
        write_tum(gt_dir / "run_01.tum", straight_line())

        matches = find_matches(est_dir, gt_dir)
        assert len(matches) == 1
        _, gt, _, run = matches[0]
        assert gt is not None
        assert run == "run_01"


# ──────────────────────────────────────────────
# Integration test (requires evo installed)
# ──────────────────────────────────────────────

def test_evaluate_pair_no_evo_graceful(monkeypatch):
    """If evo is not installed, evaluate_pair should return an error result, not crash."""
    import slam_eval.evaluate as ev

    def fake_run_ape(est, gt, align=True):
        return {}, "evo_ape not found — install with: pip install evo"

    monkeypatch.setattr(ev, "run_ape", fake_run_ape)

    with tempfile.TemporaryDirectory() as tmp:
        est = Path(tmp) / "est.tum"
        gt = Path(tmp) / "gt.tum"
        write_tum(est, noisy_line())
        write_tum(gt, straight_line())

        result = ev.evaluate_pair(est, gt, algo="test_algo", run="run_01")
        assert isinstance(result, TrajectoryResult)
        assert result.error is not None
        assert result.ape_rmse is None


def test_save_csv():
    from slam_eval.evaluate import save_csv
    results = [
        TrajectoryResult(algorithm="fast_lio", run="run_01", ape_rmse=0.031, ape_mean=0.027,
                         ape_max=0.089, rpe_rmse=0.009, n_poses=100, path_length_m=10.0),
        TrajectoryResult(algorithm="kiss_icp", run="run_01", ape_rmse=None, error="no GT"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "summary.csv"
        save_csv(results, out)
        assert out.exists()
        content = out.read_text()
        assert "fast_lio" in content
        assert "kiss_icp" in content
        assert "0.031" in content
