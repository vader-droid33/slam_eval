"""Pretty-print results table and summary statistics to the terminal."""

from slam_eval.evaluate import TrajectoryResult


def _fmt(val, decimals=4):
    if val is None:
        return "—"
    return f"{val:.{decimals}f}"


def print_table(results: list[TrajectoryResult]):
    """Print a formatted results table."""
    col_w = {
        "algorithm": max(9, max(len(r.algorithm) for r in results) + 1),
        "run": max(4, max(len(r.run) for r in results) + 1),
    }

    header = (
        f"{'Algorithm':<{col_w['algorithm']}} "
        f"{'Run':<{col_w['run']}} "
        f"{'APE RMSE':>10} "
        f"{'APE Mean':>10} "
        f"{'APE Max':>10} "
        f"{'RPE RMSE':>10} "
        f"{'Poses':>7} "
        f"{'Path(m)':>9}  "
        f"Error"
    )
    sep = "─" * len(header)
    print(f"\n{sep}")
    print(header)
    print(sep)

    # Sort: errors last, then by APE RMSE ascending
    sorted_results = sorted(
        results,
        key=lambda r: (r.error is not None, r.ape_rmse if r.ape_rmse is not None else 9999)
    )

    for r in sorted_results:
        print(
            f"{r.algorithm:<{col_w['algorithm']}} "
            f"{r.run:<{col_w['run']}} "
            f"{_fmt(r.ape_rmse):>10} "
            f"{_fmt(r.ape_mean):>10} "
            f"{_fmt(r.ape_max):>10} "
            f"{_fmt(r.rpe_rmse):>10} "
            f"{str(r.n_poses or '—'):>7} "
            f"{_fmt(r.path_length_m, 2):>9}  "
            f"{r.error or ''}"
        )
    print(sep)


def print_summary(results: list[TrajectoryResult]):
    """Print per-algorithm mean APE RMSE summary."""
    algo_vals: dict[str, list[float]] = {}
    for r in results:
        if r.ape_rmse is not None:
            algo_vals.setdefault(r.algorithm, []).append(r.ape_rmse)

    if not algo_vals:
        return

    print("\n  📊 Algorithm Summary (mean APE RMSE across all runs, lower is better)\n")
    sorted_algos = sorted(algo_vals, key=lambda a: sum(algo_vals[a]) / len(algo_vals[a]))
    for rank, algo in enumerate(sorted_algos, 1):
        vals = algo_vals[algo]
        mean = sum(vals) / len(vals)
        best = min(vals)
        worst = max(vals)
        bar_len = int(mean * 40 / (max(sum(v) / len(v) for v in algo_vals.values()) + 1e-9))
        bar = "█" * bar_len
        print(f"  {rank}. {algo:<20} mean={mean:.4f}m  best={best:.4f}  worst={worst:.4f}  {bar}")

    print()
