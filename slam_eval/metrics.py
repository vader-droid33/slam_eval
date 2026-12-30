"""
Trajectory error metrics: APE and RPE.

Alignment is performed via the Umeyama method (least-squares SE(3) fit),
which is the same approach used by evo and TUM tools.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .trajectory import Trajectory


class AlignmentMethod(str, Enum):
    """How to align the estimated trajectory to ground truth before computing errors."""
    NONE = "none"           # No alignment — use raw poses
    SE3 = "se3"             # Rigid body (rotation + translation), no scale
    SIM3 = "sim3"           # Similarity (rotation + translation + uniform scale)
    YAW_ONLY = "yaw_only"   # Align only yaw (useful for 2D ground robots)


@dataclass
class MetricResult:
    """Statistics for a single error metric (APE or RPE).

    All translation errors are in metres; rotation errors in degrees.
    """
    mean: float
    median: float
    std: float
    rmse: float
    min: float
    max: float
    errors: np.ndarray          # Per-pose error array
    unit: str = "m"

    def __str__(self) -> str:
        return (
            f"  RMSE:   {self.rmse:.4f} {self.unit}\n"
            f"  Mean:   {self.mean:.4f} {self.unit}\n"
            f"  Median: {self.median:.4f} {self.unit}\n"
            f"  Std:    {self.std:.4f} {self.unit}\n"
            f"  Min:    {self.min:.4f} {self.unit}\n"
            f"  Max:    {self.max:.4f} {self.unit}"
        )

    def to_dict(self) -> dict:
        return {
            "rmse": round(self.rmse, 6),
            "mean": round(self.mean, 6),
            "median": round(self.median, 6),
            "std": round(self.std, 6),
            "min": round(self.min, 6),
            "max": round(self.max, 6),
            "unit": self.unit,
        }


@dataclass
class EvalResult:
    """Combined APE + RPE result for one trajectory pair."""
    estimated_name: str
    ground_truth_name: str
    n_poses: int
    alignment: AlignmentMethod
    ape_translation: MetricResult
    ape_rotation: MetricResult
    rpe_translation: MetricResult
    rpe_rotation: MetricResult
    aligned_positions: Optional[np.ndarray] = None   # (N, 3) after alignment
    gt_positions: Optional[np.ndarray] = None        # (N, 3)
    delta: int = 1                                   # RPE step size in poses

    def summary(self) -> str:
        lines = [
            f"slam-eval results",
            f"  Estimated : {self.estimated_name}",
            f"  Ground truth: {self.ground_truth_name}",
            f"  Poses     : {self.n_poses}",
            f"  Alignment : {self.alignment.value}",
            "",
            "APE (translation):",
            str(self.ape_translation),
            "",
            "APE (rotation):",
            str(self.ape_rotation),
            "",
            f"RPE (translation, delta={self.delta}):",
            str(self.rpe_translation),
            "",
            f"RPE (rotation, delta={self.delta}):",
            str(self.rpe_rotation),
        ]
        return "\n".join(lines)


def compute_ape(
    estimated: Trajectory,
    ground_truth: Trajectory,
    alignment: AlignmentMethod = AlignmentMethod.SE3,
    associate_max_diff: float = 0.02,
) -> EvalResult:
    """Compute Absolute Pose Error between estimated and ground truth trajectories.

    Parameters
    ----------
    estimated : Trajectory
        SLAM-estimated trajectory.
    ground_truth : Trajectory
        Reference trajectory (e.g. from motion capture).
    alignment : AlignmentMethod
        How to align estimated to ground truth before computing errors.
    associate_max_diff : float
        Maximum timestamp difference (seconds) for associating poses.

    Returns
    -------
    EvalResult
    """
    est_idx, gt_idx = _associate_timestamps(
        estimated.timestamps, ground_truth.timestamps, associate_max_diff
    )
    est_poses = estimated.poses_as_matrices()[est_idx]
    gt_poses = ground_truth.poses_as_matrices()[gt_idx]

    est_pos = est_poses[:, :3, 3]
    gt_pos = gt_poses[:, :3, 3]

    # Align
    R_align, t_align, s_align = _umeyama(est_pos, gt_pos, with_scale=(alignment == AlignmentMethod.SIM3))
    if alignment != AlignmentMethod.NONE:
        if alignment == AlignmentMethod.YAW_ONLY:
            R_align = _yaw_only_rotation(est_pos, gt_pos)
            s_align = 1.0
        est_pos_aligned = s_align * (est_pos @ R_align.T) + t_align
        # Apply same transform to full SE3 poses for rotation error
        est_poses_aligned = _apply_alignment(est_poses, R_align, t_align, s_align)
    else:
        est_pos_aligned = est_pos
        est_poses_aligned = est_poses

    # Translation error: Euclidean distance per pose
    trans_errors = np.linalg.norm(est_pos_aligned - gt_pos, axis=1)

    # Rotation error: geodesic distance in degrees
    rot_errors = _rotation_errors_deg(est_poses_aligned, gt_poses)

    return EvalResult(
        estimated_name=estimated.name,
        ground_truth_name=ground_truth.name,
        n_poses=len(est_idx),
        alignment=alignment,
        ape_translation=_stats(trans_errors, unit="m"),
        ape_rotation=_stats(rot_errors, unit="deg"),
        rpe_translation=_stats(np.array([0.0]), unit="m"),  # placeholder, filled by compute_rpe
        rpe_rotation=_stats(np.array([0.0]), unit="deg"),
        aligned_positions=est_pos_aligned,
        gt_positions=gt_pos,
    )


def compute_rpe(
    estimated: Trajectory,
    ground_truth: Trajectory,
    alignment: AlignmentMethod = AlignmentMethod.SE3,
    delta: int = 1,
    associate_max_diff: float = 0.02,
) -> EvalResult:
    """Compute both APE and RPE in a single pass.

    RPE measures the local consistency of the trajectory by comparing
    relative pose changes over a fixed number of steps (``delta``).

    Parameters
    ----------
    delta : int
        Step size for relative pose computation. delta=1 means consecutive poses.

    Returns
    -------
    EvalResult with both APE and RPE fields populated.
    """
    # First get APE (includes alignment and association)
    result = compute_ape(estimated, ground_truth, alignment, associate_max_diff)

    est_idx, gt_idx = _associate_timestamps(
        estimated.timestamps, ground_truth.timestamps, associate_max_diff
    )
    est_poses = estimated.poses_as_matrices()[est_idx]
    gt_poses = ground_truth.poses_as_matrices()[gt_idx]

    # Apply same alignment as APE
    est_pos = est_poses[:, :3, 3]
    gt_pos = gt_poses[:, :3, 3]
    R_align, t_align, s_align = _umeyama(est_pos, gt_pos, with_scale=(alignment == AlignmentMethod.SIM3))
    if alignment != AlignmentMethod.NONE:
        if alignment == AlignmentMethod.YAW_ONLY:
            R_align = _yaw_only_rotation(est_pos, gt_pos)
            s_align = 1.0
        est_poses = _apply_alignment(est_poses, R_align, t_align, s_align)

    n = len(est_poses)
    rpe_trans, rpe_rot = [], []
    for i in range(n - delta):
        Q_est = np.linalg.inv(est_poses[i]) @ est_poses[i + delta]
        Q_gt = np.linalg.inv(gt_poses[i]) @ gt_poses[i + delta]
        Q_err = np.linalg.inv(Q_gt) @ Q_est
        rpe_trans.append(np.linalg.norm(Q_err[:3, 3]))
        rpe_rot.append(_rotation_matrix_to_angle_deg(Q_err[:3, :3]))

    result.rpe_translation = _stats(np.array(rpe_trans), unit="m")
    result.rpe_rotation = _stats(np.array(rpe_rot), unit="deg")
    result.delta = delta
    return result


# ── internal helpers ──────────────────────────────────────────────────────────

def _associate_timestamps(
    ts_est: np.ndarray,
    ts_gt: np.ndarray,
    max_diff: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Match estimated timestamps to nearest ground truth timestamps."""
    est_indices, gt_indices = [], []
    for i, t in enumerate(ts_est):
        j = int(np.argmin(np.abs(ts_gt - t)))
        if abs(ts_gt[j] - t) <= max_diff:
            est_indices.append(i)
            gt_indices.append(j)
    if len(est_indices) < 3:
        raise ValueError(
            f"Only {len(est_indices)} pose(s) associated within {max_diff}s. "
            "Check that your trajectories overlap and timestamps are in the same epoch."
        )
    return np.array(est_indices), np.array(gt_indices)


def _umeyama(
    src: np.ndarray,
    dst: np.ndarray,
    with_scale: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Umeyama least-squares SE(3)/Sim(3) alignment.

    Aligns ``src`` to ``dst``. Returns (R, t, s) such that:
        dst ≈ s * R @ src.T + t
    """
    assert src.shape == dst.shape and src.ndim == 2
    n, m = src.shape

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)

    src_c = src - mu_src
    dst_c = dst - mu_dst

    var_src = np.mean(np.sum(src_c**2, axis=1))

    W = (dst_c.T @ src_c) / n
    U, sigma, Vt = np.linalg.svd(W)

    # Correct for reflection
    det = np.linalg.det(U @ Vt)
    S = np.eye(m)
    if det < 0:
        S[m - 1, m - 1] = -1

    R = U @ S @ Vt
    s = (np.sum(sigma * np.diag(S)) / var_src) if with_scale else 1.0
    t = mu_dst - s * R @ mu_src
    return R, t, s


def _yaw_only_rotation(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute a yaw-only rotation to align 2D projections of src/dst."""
    angle = np.arctan2(dst[:, 1].mean() - src[:, 1].mean(),
                       dst[:, 0].mean() - src[:, 0].mean())
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _apply_alignment(
    poses: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    s: float,
) -> np.ndarray:
    """Apply SE(3)/Sim(3) alignment to a batch of (N, 4, 4) pose matrices."""
    out = poses.copy()
    out[:, :3, 3] = s * (poses[:, :3, 3] @ R.T) + t
    out[:, :3, :3] = R @ poses[:, :3, :3]
    return out


def _rotation_errors_deg(est: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Geodesic rotation error in degrees for batches of (N, 4, 4) matrices."""
    errors = []
    for R_e, R_g in zip(est[:, :3, :3], gt[:, :3, :3]):
        errors.append(_rotation_matrix_to_angle_deg(R_g.T @ R_e))
    return np.array(errors)


def _rotation_matrix_to_angle_deg(R: np.ndarray) -> float:
    """Geodesic angle of a rotation matrix, in degrees."""
    trace = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    return float(np.degrees(np.arccos(trace)))


def _stats(errors: np.ndarray, unit: str = "m") -> MetricResult:
    return MetricResult(
        mean=float(np.mean(errors)),
        median=float(np.median(errors)),
        std=float(np.std(errors)),
        rmse=float(np.sqrt(np.mean(errors**2))),
        min=float(np.min(errors)),
        max=float(np.max(errors)),
        errors=errors,
        unit=unit,
    )
