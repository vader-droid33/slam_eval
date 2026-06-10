"""Core evaluation logic: match TUM files, run evo APE/RPE, collect results."""

import csv
import subprocess
import json
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrajectoryResult:
    algorithm: str
    run: str
    ape_rmse: Optional[float] = None
    ape_mean: Optional[float] = None
    ape_max: Optional[float] = None
    rpe_rmse: Optional[float] = None
    rpe_mean: Optional[float] = None
    n_poses: Optional[int] = None
    path_length_m: Optional[float] = None
    error: Optional[str] = None


def find_matches(est_dir: Path, gt_dir: Path) -> list[tuple[Path, Path, str, str]]:
    """
    Match estimated trajectory files to ground truth files.

    Matching strategy (in order):
    1. Exact filename match (e.g. layout_00_slow_run_01.tum)
    2. Stem match ignoring a leading algorithm prefix
       (e.g. fast_lio_layout_00.tum matches layout_00.tum)

    Returns list of (est_path, gt_path, algorithm_name, run_name).
    """
    gt_files = {f.stem: f for f in gt_dir.glob("*.tum")}
    matches = []

    for est_file in sorted(est_dir.rglob("*.tum")):
        # Derive algorithm name from the immediate parent folder name
        # (or the est_dir name if files are flat)
        if est_file.parent == est_dir:
            algo = est_dir.name
        else:
            algo = est_file.parent.name

        stem = est_file.stem

        # Strategy 1: exact
        if stem in gt_files:
            matches.append((est_file, gt_files[stem], algo, stem))
            continue

        # Strategy 2: strip algorithm prefix
        # e.g. "fast_lio_layout_00_slow_run_01" → try "layout_00_slow_run_01"
        for gt_stem, gt_path in gt_files.items():
            if stem.endswith(gt_stem) or stem.endswith(f"_{gt_stem}"):
                matches.append((est_file, gt_path, algo, gt_stem))
                break
        else:
            # No match found — include as error entry
            matches.append((est_file, None, algo, stem))

    return matches


def _parse_evo_stats(output: str) -> dict:
    """Extract stats from evo stdout."""
    stats = {}
    for line in output.splitlines():
        line = line.strip()
        for key in ("rmse", "mean", "max", "min", "median", "std"):
            m = re.match(rf"^{key}\s+([\d.eE+\-]+)", line)
            if m:
                stats[key] = float(m.group(1))
    return stats


def _count_poses(tum_path: Path) -> int:
    count = 0
    with open(tum_path) as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                count += 1
    return count


def _path_length(tum_path: Path) -> float:
    """Compute cumulative Euclidean path length from TUM file."""
    import math
    poses = []
    with open(tum_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 4:
                poses.append((float(parts[1]), float(parts[2]), float(parts[3])))
    total = 0.0
    for i in range(1, len(poses)):
        dx = poses[i][0] - poses[i-1][0]
        dy = poses[i][1] - poses[i-1][1]
        dz = poses[i][2] - poses[i-1][2]
        total += math.sqrt(dx*dx + dy*dy + dz*dz)
    return round(total, 3)


def run_ape(est: Path, gt: Path, align: bool = True) -> tuple[dict, str]:
    """Run evo_ape tum and return parsed stats + raw output."""
    cmd = ["evo_ape", "tum", str(gt), str(est), "--no_warnings"]
    if align:
        cmd.append("--align")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        output = result.stdout + result.stderr
        stats = _parse_evo_stats(output)
        return stats, output
    except subprocess.TimeoutExpired:
        return {}, "TIMEOUT"
    except FileNotFoundError:
        return {}, "evo_ape not found — install with: pip install evo"


def run_rpe(est: Path, gt: Path, align: bool = True) -> tuple[dict, str]:
    """Run evo_rpe tum and return parsed stats."""
    cmd = ["evo_rpe", "tum", str(gt), str(est), "--no_warnings"]
    if align:
        cmd.append("--align")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        output = result.stdout + result.stderr
        stats = _parse_evo_stats(output)
        return stats, output
    except subprocess.TimeoutExpired:
        return {}, "TIMEOUT"
    except FileNotFoundError:
        return {}, "evo_rpe not found"


def evaluate_pair(
    est: Path,
    gt: Path,
    algo: str,
    run: str,
    compute_rpe: bool = True,
    align: bool = True,
) -> TrajectoryResult:
    """Evaluate a single estimated vs ground truth trajectory pair."""
    res = TrajectoryResult(algorithm=algo, run=run)

    if gt is None:
        res.error = "No matching ground truth found"
        return res

    try:
        res.n_poses = _count_poses(est)
        res.path_length_m = _path_length(est)
    except Exception as e:
        res.error = f"Could not read trajectory: {e}"
        return res

    ape_stats, ape_out = run_ape(est, gt, align=align)
    if not ape_stats:
        res.error = ape_out.strip()[:200]
        return res

    res.ape_rmse = ape_stats.get("rmse")
    res.ape_mean = ape_stats.get("mean")
    res.ape_max = ape_stats.get("max")

    if compute_rpe:
        rpe_stats, _ = run_rpe(est, gt, align=align)
        res.rpe_rmse = rpe_stats.get("rmse")
        res.rpe_mean = rpe_stats.get("mean")

    return res


def evaluate_all(
    est_dir: Path,
    gt_dir: Path,
    compute_rpe: bool = True,
    align: bool = True,
    progress_callback=None,
) -> list[TrajectoryResult]:
    """Evaluate all matched trajectory pairs in est_dir against gt_dir."""
    matches = find_matches(est_dir, gt_dir)
    results = []
    for i, (est, gt, algo, run) in enumerate(matches):
        if progress_callback:
            progress_callback(i, len(matches), algo, run)
        result = evaluate_pair(est, gt, algo, run, compute_rpe=compute_rpe, align=align)
        results.append(result)
    return results


def save_csv(results: list[TrajectoryResult], output_path: Path):
    """Save results to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "algorithm", "run",
        "ape_rmse_m", "ape_mean_m", "ape_max_m",
        "rpe_rmse_m", "rpe_mean_m",
        "n_poses", "path_length_m", "error"
    ]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "algorithm": r.algorithm,
                "run": r.run,
                "ape_rmse_m": r.ape_rmse,
                "ape_mean_m": r.ape_mean,
                "ape_max_m": r.ape_max,
                "rpe_rmse_m": r.rpe_rmse,
                "rpe_mean_m": r.rpe_mean,
                "n_poses": r.n_poses,
                "path_length_m": r.path_length_m,
                "error": r.error,
            })
