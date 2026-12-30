"""Local Frenet coordinates on a lane centerline sampled at reset."""

import math

import numpy as np


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def body_velocity(vx_world, vy_world, heading):
    c, s = math.cos(heading), math.sin(heading)
    return c * vx_world + s * vy_world, -s * vx_world + c * vy_world


class Road:
    """Project onto nearby *route* segments, avoiding jumps to adjacent lanes."""

    def __init__(self, points, spacing):
        self.points = np.asarray(points, dtype=np.float64)
        self.spacing = spacing
        if self.points.ndim != 2 or self.points.shape[1] != 2 or len(self.points) < 2:
            raise ValueError("route requires at least two planar points")
        self.delta = np.diff(self.points, axis=0)
        self.length = np.linalg.norm(self.delta, axis=1)
        if not np.isfinite(self.points).all() or np.any(self.length < 1e-6):
            raise ValueError("invalid centerline")
        self.tangent = self.delta / self.length[:, None]
        self.distance = np.r_[0.0, np.cumsum(self.length)]
        self.segment = 0

    def observe(self, position, heading, velocity, yaw_rate, remaining):
        start = max(0, self.segment - 20)
        stop = min(len(self.length), self.segment + 41)
        segment = slice(start, stop)
        offset = np.asarray(position) - self.points[start:stop]
        along = np.sum(offset * self.tangent[segment], axis=1).clip(0, self.length[segment])
        errors = offset - along[:, None] * self.tangent[segment]
        local = int(np.argmin(np.sum(errors**2, axis=1)))
        i = self.segment = start + local
        progress = self.distance[i] + along[local]
        preview = progress + self.spacing * np.arange(1, 6)
        if preview[-1] > self.distance[-1]:
            raise RuntimeError("centerline too short for road preview")

        # Estimate tangent by a centered chord to smooth segment transitions.
        def at(d):
            return np.stack([np.interp(d, self.distance, axis) for axis in self.points.T], axis=-1)

        tangent = at(progress + 0.5) - at(progress - 0.5)
        tangent /= np.linalg.norm(tangent)
        normal = np.array([-tangent[1], tangent[0]])
        lateral = errors[local] @ normal
        psi = wrap(heading - math.atan2(tangent[1], tangent[0]))
        future = (at(preview) - at(progress)) @ np.column_stack((tangent, normal))
        vx, vy = body_velocity(velocity[0], velocity[1], heading)
        state = np.array(
            [vx, math.atan2(vy, vx), yaw_rate, lateral, psi, *future.ravel(), remaining],
            dtype=np.float32,
        )
        if not np.isfinite(state).all():
            raise FloatingPointError("nonfinite observation")
        return state
