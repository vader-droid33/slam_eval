"""CLI for slam-eval."""

from __future__ import annotations
import argparse
import sys
from .trajectory import load_tum
from .metrics import compute_rpe, AlignmentMethod


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="slam-eval",
        description="Evaluate SLAM trajectory accuracy against ground truth (TUM format).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  slam-eval estimated.tum ground_truth.tum
  slam-eval estimated.tum ground_truth.tum --plot eval.png
  slam-eval estimated.tum ground_truth.tum --align sim3 --delta 5

TUM format (one pose per line):
  timestamp tx ty tz qx qy qz qw
""",
    )
    parser.add_argument("estimated", help="Path to estimated trajectory (.tum)")
    parser.add_argument("ground_truth", help="Path to ground truth trajectory (.tum)")
    parser.add_argument("--align", choices=["none","se3","sim3","yaw_only"], default="se3",
                        help="Alignment method (default: se3)")
    parser.add_argument("--delta", type=int, default=1, help="RPE step size (default: 1)")
    parser.add_argument("--max-diff", type=float, default=0.02,
                        help="Max timestamp diff for association in seconds (default: 0.02)")
    parser.add_argument("--plot", metavar="PATH", help="Save 4-panel figure to this path")
    parser.add_argument("--heatmap", metavar="PATH", help="Save APE heatmap to this path")
    parser.add_argument("--est-name", metavar="NAME", help="Label for estimated trajectory")
    parser.add_argument("--gt-name", metavar="NAME", help="Label for ground truth trajectory")
    parser.add_argument("--version", action="version", version="slam-eval 0.1.0")

    args = parser.parse_args(argv)

    try:
        estimated = load_tum(args.estimated, name=args.est_name)
        ground_truth = load_tum(args.ground_truth, name=args.gt_name)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(f"Loaded '{estimated.name}': {len(estimated)} poses, {estimated.duration:.1f}s, {estimated.path_length:.2f}m")
    print(f"Loaded '{ground_truth.name}': {len(ground_truth)} poses, {ground_truth.duration:.1f}s, {ground_truth.path_length:.2f}m")

    alignment = AlignmentMethod(args.align)
    try:
        result = compute_rpe(estimated, ground_truth, alignment=alignment,
                              delta=args.delta, associate_max_diff=args.max_diff)
    except ValueError as e:
        print(f"Evaluation failed: {e}", file=sys.stderr)
        return 1

    print()
    print(result.summary())

    if args.plot or args.heatmap:
        from .plot import plot_trajectories, plot_error_heatmap
        if args.plot:
            plot_trajectories(result, output_path=args.plot)
        if args.heatmap:
            plot_error_heatmap(result, output_path=args.heatmap)

    return 0


if __name__ == "__main__":
    sys.exit(main())
