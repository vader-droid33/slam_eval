"""
Trajectory loading and representation.

TUM format (one pose per line):
    timestamp tx ty tz qx qy qz qw
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Trajectory:
    """A timestamped sequence of 6-DOF poses.

    Attributes
    ----------
    timestamps : np.ndarray, shape (N,)
        UNIX timestamps in seconds.
    positions : np.ndarray, shape (N, 3)
        XYZ positions in metres.
    orientations : np.ndarray, shape (N, 4)
        Unit quaternions [qx, qy, qz, qw].
    name : str
        Human-readable label used in plots and reports.
    """

    timestamps: np.ndarray
    positions: np.ndarray
    orientations: np.ndarray
    name: str = "trajectory"

    def __post_init__(self) -> None:
        n = len(self.timestamps)
        if self.positions.shape != (n, 3):
            raise ValueError(f"positions must be (N, 3), got {self.positions.shape}")
        if self.orientations.shape != (n, 4):
            raise ValueError(f"orientations must be (N, 4), got {self.orientations.shape}")

    def __len__(self) -> int:
        return len(self.timestamps)

    @property
    def duration(self) -> float:
        """Total duration in seconds."""
        return float(self.timestamps[-1] - self.timestamps[0])

    @property
    def path_length(self) -> float:
        """Total Euclidean path length in metres."""
        diffs = np.diff(self.positions, axis=0)
        return float(np.sum(np.linalg.norm(diffs, axis=1)))

    def poses_as_matrices(self) -> np.ndarray:
        """Return (N, 4, 4) array of SE(3) transformation matrices."""
        n = len(self)
        matrices = np.tile(np.eye(4), (n, 1, 1))
        matrices[:, :3, 3] = self.positions
        matrices[:, :3, :3] = _quats_to_rotation_matrices(self.orientations)
        return matrices

    def trim_to_overlap(self, other: "Trajectory", tolerance: float = 0.05) -> tuple["Trajectory", "Trajectory"]:
        """Return copies of both trajectories trimmed to their overlapping time window."""
        t_start = max(self.timestamps[0], other.timestamps[0])
        t_end = min(self.timestamps[-1], other.timestamps[-1])
        if t_start >= t_end:
            raise ValueError(
                f"Trajectories have no temporal overlap. "
                f"self: [{self.timestamps[0]:.2f}, {self.timestamps[-1]:.2f}], "
                f"other: [{other.timestamps[0]:.2f}, {other.timestamps[-1]:.2f}]"
            )
        return _trim(self, t_start, t_end), _trim(other, t_start, t_end)


def load_tum(path: str | Path, name: Optional[str] = None) -> Trajectory:
    """Load a trajectory from a TUM-format file.

    TUM format::

        timestamp tx ty tz qx qy qz qw

    Lines starting with ``#`` are treated as comments and skipped.
    Empty lines are also skipped.

    Parameters
    ----------
    path : str or Path
        Path to the ``.tum`` file.
    name : str, optional
        Label for plots/reports. Defaults to the file stem.

    Returns
    -------
    Trajectory

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file is empty or malformed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"TUM file not found: {path}")

    rows = []
    with open(path, "r") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 8:
                raise ValueError(
                    f"{path}:{lineno}: expected 8 columns (ts tx ty tz qx qy qz qw), "
                    f"got {len(parts)}: {line!r}"
                )
            try:
                rows.append([float(p) for p in parts])
            except ValueError as e:
                raise ValueError(f"{path}:{lineno}: non-numeric value — {e}") from e

    if not rows:
        raise ValueError(f"{path}: file contains no valid pose data")

    data = np.array(rows, dtype=np.float64)
    # Normalise quaternions
    quats = data[:, 4:8]
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    zero_norm = (norms < 1e-9).flatten()
    if zero_norm.any():
        raise ValueError(f"{path}: zero-norm quaternion(s) at rows {np.where(zero_norm)[0].tolist()}")
    quats = quats / norms

    label = name if name is not None else path.stem
    return Trajectory(
        timestamps=data[:, 0],
        positions=data[:, 1:4],
        orientations=quats,
        name=label,
    )


# ── internal helpers ──────────────────────────────────────────────────────────

def _quats_to_rotation_matrices(quats: np.ndarray) -> np.ndarray:
    """Convert (N, 4) [qx qy qz qw] to (N, 3, 3) rotation matrices."""
    qx, qy, qz, qw = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    R = np.zeros((len(quats), 3, 3))
    R[:, 0, 0] = 1 - 2*(qy**2 + qz**2)
    R[:, 0, 1] = 2*(qx*qy - qz*qw)
    R[:, 0, 2] = 2*(qx*qz + qy*qw)
    R[:, 1, 0] = 2*(qx*qy + qz*qw)
    R[:, 1, 1] = 1 - 2*(qx**2 + qz**2)
    R[:, 1, 2] = 2*(qy*qz - qx*qw)
    R[:, 2, 0] = 2*(qx*qz - qy*qw)
    R[:, 2, 1] = 2*(qy*qz + qx*qw)
    R[:, 2, 2] = 1 - 2*(qx**2 + qy**2)
    return R


def _trim(traj: Trajectory, t_start: float, t_end: float) -> Trajectory:
    mask = (traj.timestamps >= t_start) & (traj.timestamps <= t_end)
    return Trajectory(
        timestamps=traj.timestamps[mask],
        positions=traj.positions[mask],
        orientations=traj.orientations[mask],
        name=traj.name,
    )
