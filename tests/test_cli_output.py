"""Regression tests for the CLI: plotting works and the RPE step size is reported."""

import numpy as np

from slam_eval.cli import main


def _write_circle(path, noise=0.0):
    rng = np.random.default_rng(0)
    t = np.arange(50) * 0.1
    xyz = np.column_stack([np.cos(t), np.sin(t), 0 * t]) + rng.normal(0, noise, (50, 3))
    path.write_text("\n".join(f"{a} {x} {y} {z} 0 0 0 1" for a, (x, y, z) in zip(t, xyz)))
    return str(path)


def test_plot_and_heatmap_are_written(tmp_path):
    est = _write_circle(tmp_path / "est.tum", noise=0.01)
    gt = _write_circle(tmp_path / "gt.tum")
    plot, heatmap = tmp_path / "plot.png", tmp_path / "heatmap.png"
    assert main([est, gt, "--plot", str(plot), "--heatmap", str(heatmap)]) == 0
    assert plot.stat().st_size > 0
    assert heatmap.stat().st_size > 0


def test_summary_reports_requested_delta(tmp_path, capsys):
    est = _write_circle(tmp_path / "est.tum", noise=0.01)
    gt = _write_circle(tmp_path / "gt.tum")
    assert main([est, gt, "--delta", "5"]) == 0
    out = capsys.readouterr().out
    assert "RPE (translation, delta=5)" in out
    assert "delta=1" not in out
