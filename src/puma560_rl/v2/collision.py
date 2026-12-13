"""Geometric collision detection: link-vs-obstacle, end-effector, and self-collision."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SphereObstacle:
    """Spherical workspace obstacle defined by 3-D center (m) and radius (m)."""

    center: np.ndarray
    radius: float


def point_to_segment_distance(point: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> float:
    """Minimum Euclidean distance from a 3-D point to line segment [seg_a, seg_b]."""
    ab = seg_b - seg_a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(point - seg_a))
    t = float(np.clip(np.dot(point - seg_a, ab) / denom, 0.0, 1.0))
    closest = seg_a + t * ab
    return float(np.linalg.norm(point - closest))


def _closest_point_on_segment(point: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> np.ndarray:
    """Return closest point on segment [seg_a, seg_b] to ``point``."""
    ab = seg_b - seg_a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return seg_a.copy()
    t = float(np.clip(np.dot(point - seg_a, ab) / denom, 0.0, 1.0))
    return seg_a + t * ab


def segment_to_segment_distance(
    p1: np.ndarray,
    q1: np.ndarray,
    p2: np.ndarray,
    q2: np.ndarray,
) -> float:
    """Exact minimum Euclidean distance between two 3-D line segments [p1, q1] and [p2, q2]."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))

    if a <= 1e-12 and e <= 1e-12:
        return float(np.linalg.norm(p1 - p2))
    if a <= 1e-12:
        s = 0.0
        t = float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(np.dot(d1, r))
        if e <= 1e-12:
            t = 0.0
            s = float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if denom > 1e-12:
                s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0))
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0
                s = float(np.clip((b - c) / a, 0.0, 1.0))
    c1 = p1 + s * d1
    c2 = p2 + t * d2
    return float(np.linalg.norm(c1 - c2))


class CollisionChecker:
    """Checks capsule-vs-sphere obstacle collisions and non-adjacent self-collisions."""

    def __init__(
        self,
        obstacles: list[SphereObstacle] | None = None,
        link_radius: float = 0.03,
        check_self: bool = False,
    ) -> None:
        self.obstacles = obstacles or []
        self.link_radius = float(link_radius)
        self.check_self = bool(check_self)

    @classmethod
    def from_config(cls, env_cfg: dict) -> "CollisionChecker":
        obs_list = [
            SphereObstacle(center=np.asarray(o["center"], dtype=float).reshape(3), radius=float(o["radius"]))
            for o in env_cfg.get("obstacles", [])
        ]
        return cls(
            obstacles=obs_list,
            link_radius=float(env_cfg.get("link_radius_m", 0.03)),
            check_self=bool(env_cfg.get("enable_self_collision", False)),
        )

    def check_self_collision(self, joint_points: np.ndarray) -> tuple[bool, float]:
        """Check capsule-vs-capsule intersections between non-adjacent non-zero-length links."""
        # Collect non-degenerate link segments (ignoring zero-length DH offsets)
        segments: list[tuple[int, np.ndarray, np.ndarray]] = []
        for i in range(len(joint_points) - 1):
            if float(np.linalg.norm(joint_points[i + 1] - joint_points[i])) > 1e-4:
                segments.append((i, joint_points[i], joint_points[i + 1]))

        min_clearance = float("inf")
        colliding = False
        for idx_a in range(len(segments)):
            ia, pa, qa = segments[idx_a]
            for idx_b in range(idx_a + 1, len(segments)):
                ib, pb, qb = segments[idx_b]
                # Skip adjacent physical segments
                if abs(ib - ia) <= 1:
                    continue
                dist = segment_to_segment_distance(pa, qa, pb, qb)
                clearance = dist - 2.0 * self.link_radius
                if clearance < 0.0:
                    colliding = True
                min_clearance = min(min_clearance, clearance)
        return colliding, float(min_clearance)

    def nearest_obstacle_vector(self, joint_points: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (unit_vector_to_nearest_obstacle (3,), min_clearance_m) from closest link point."""
        if not self.obstacles:
            return np.zeros(3, dtype=float), float("inf")

        best_clr = float("inf")
        best_vec = np.zeros(3, dtype=float)
        for obs in self.obstacles:
            for i in range(len(joint_points) - 1):
                closest = _closest_point_on_segment(obs.center, joint_points[i], joint_points[i + 1])
                diff = obs.center - closest
                dist = float(np.linalg.norm(diff))
                clr = dist - (obs.radius + self.link_radius)
                if clr < best_clr:
                    best_clr = clr
                    best_vec = diff / dist if dist > 1e-9 else np.zeros(3, dtype=float)
        return best_vec, float(best_clr)

    def check(self, joint_points: np.ndarray) -> tuple[bool, float, bool]:
        """Check obstacle (and optional self) collisions for joint_points (7, 3).

        Returns:
            (is_colliding, min_clearance_m, ee_colliding)
        """
        min_clearance = float("inf")
        is_colliding = False
        ee_colliding = False
        ee_pos = joint_points[-1]

        for obs in self.obstacles:
            ee_clear = float(np.linalg.norm(ee_pos - obs.center)) - (obs.radius + self.link_radius)
            if ee_clear < 0.0:
                ee_colliding = True
                is_colliding = True
            min_clearance = min(min_clearance, ee_clear)

            for i in range(len(joint_points) - 1):
                dist = point_to_segment_distance(obs.center, joint_points[i], joint_points[i + 1])
                clearance = dist - (obs.radius + self.link_radius)
                if clearance < 0.0:
                    is_colliding = True
                min_clearance = min(min_clearance, clearance)

        if self.check_self:
            self_col, self_clr = self.check_self_collision(joint_points)
            if self_col:
                is_colliding = True
            min_clearance = min(min_clearance, self_clr)

        return is_colliding, float(min_clearance), ee_colliding
