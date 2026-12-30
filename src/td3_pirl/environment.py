"""Synchronous CARLA adapter. Importing this module never imports or connects to CARLA."""

import math
from pathlib import Path

import gymnasium as gym
import numpy as np

from .controls import action_space, command
from .physics import STATE_DIM, S
from .road import Road, wrap


def outcome(state, cfg):
    """First failure wins, including on the last tick."""
    if not np.isfinite(state).all():
        raise FloatingPointError("nonfinite observation")
    if abs(state[S.LATERAL]) >= cfg.lateral_limit:
        return 0.0, True, "lateral"
    if state[S.VX] <= cfg.min_speed:
        return 0.0, True, "speed"
    if state[S.TAU] <= 0:
        return 1.0, True, "survived"
    return 0.0, False, "running"


def control_args(control):
    return dict(
        steer=float(control[0]),
        throttle=float(control[1]),
        brake=0.0,
        hand_brake=False,
        reverse=False,
        manual_gear_shift=True,
        gear=4,
    )


def centerline(first, cfg):
    """Follow a single lane. Favor the eastbound exit at the Town02 corner."""
    points: list[tuple[float, float]] = []
    current = first
    length = cfg.dt * cfg.horizon_max * 60 + 5 * cfg.preview_spacing + 20
    for _ in range(math.ceil(length / 0.5)):
        p = current.transform.location
        if not points or math.dist(points[-1], (p.x, p.y)) > 1e-5:
            points.append((p.x, p.y))
        options = current.next(0.5)
        if not options:
            break
        if len(options) == 1:
            current = options[0]
            continue
        desired = 0.0 if cfg.scenario == "town02" else math.radians(current.transform.rotation.yaw)

        def score(wp, desired=desired):
            exits = wp.next(12.0) or [wp]
            error = min(
                abs(wrap(math.radians(out.transform.rotation.yaw) - desired)) for out in exits
            )
            return error, wp.road_id, wp.lane_id, wp.s

        current = min(options, key=score)
    return points


class CarlaEnv(gym.Env):
    """A dedicated world per run. Create a fresh Audi TT at every episode boundary."""

    def __init__(self, cfg, host="127.0.0.1", port=4000, timeout=60.0):
        super().__init__()
        self.cfg = cfg
        self.action_space = action_space(cfg.action_mode)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (STATE_DIM,), np.float32)
        self.vehicle = None
        self.original_settings = None
        self.remaining = 0
        self.timeout = timeout
        try:
            import carla
        except ImportError as error:
            raise RuntimeError(
                "Install a CARLA Python client matching the server. See docs/usage.md."
            ) from error
        self.api = carla
        self.client = carla.Client(host, port)
        self.client.set_timeout(timeout)
        self.client_version = self.client.get_client_version()
        self.server_version = self.client.get_server_version()
        if self.client_version != self.server_version:
            raise RuntimeError(
                f"CARLA version mismatch: {self.client_version} vs {self.server_version}"
            )
        if cfg.scenario == "mapc":
            params = carla.OpendriveGenerationParameters(
                vertex_distance=2.0,
                max_road_length=500.0,
                wall_height=1.0,
                additional_width=0.6,
                smooth_junctions=True,
                enable_mesh_visibility=True,
            )
            self.world = self.client.generate_opendrive_world(
                Path(cfg.map_file).read_text(encoding="utf-8"), params
            )
            x, y = -1005.518188, 203.016663
        else:
            self.world = self.client.load_world("Town02")
            x, y = -7.53, 270.72998
        try:
            self.original_settings = self.world.get_settings()
            settings = self.world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = cfg.dt
            self.world.apply_settings(settings)
            first = self.world.get_map().get_waypoint(
                carla.Location(x=x, y=y, z=0.5), project_to_road=True
            )
            if first is None:
                raise RuntimeError("scenario start has no driving lane")
            self.start = first.transform
            self.route = centerline(first, cfg)
            self.blueprint = self.world.get_blueprint_library().find("vehicle.audi.tt")
        except BaseException:
            self.close()
            raise

    def _observe(self):
        if self.vehicle is None:
            raise RuntimeError("reset before observing")
        t = self.vehicle.get_transform()
        v = self.vehicle.get_velocity()
        rate = self.vehicle.get_angular_velocity().z
        return self.road.observe(
            (t.location.x, t.location.y),
            math.radians(t.rotation.yaw),
            (v.x, v.y),
            math.radians(rate),
            self.remaining * self.cfg.dt,
        )

    def _destroy_vehicle(self):
        if self.vehicle is not None:
            self.vehicle.destroy()
            self.vehicle = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._destroy_vehicle()
        cfg = self.cfg
        self.road = Road(self.route, cfg.preview_spacing)
        carla = self.api
        origin = self.start.location
        yaw = self.start.rotation.yaw
        pose = carla.Transform(
            carla.Location(x=origin.x, y=origin.y, z=origin.z + 0.5), carla.Rotation(yaw=yaw)
        )
        self.vehicle = self.world.spawn_actor(self.blueprint, pose)
        if self.vehicle is None:
            raise RuntimeError("vehicle spawn failed")
        physics = self.vehicle.get_physics_control()
        wheels = physics.wheels
        for wheel in wheels:
            wheel.tire_friction = 2.75
            wheel.lat_stiff_value = 40.0
        physics.wheels = wheels
        curve = physics.steering_curve
        for point in curve:
            point.y = 1.0
        physics.steering_curve = curve
        center = physics.center_of_mass
        center.x = 0.0
        physics.center_of_mass = center
        self.vehicle.apply_physics_control(physics)
        # Settle vertically before assigning the initial velocity.
        for _ in range(math.ceil(0.5 / cfg.dt)):
            self.world.tick(self.timeout)
        rng = self.np_random
        self.remaining = int(rng.integers(cfg.horizon_min, cfg.horizon_max + 1))
        if cfg.scenario == "mapc":
            vx = 30.0
            vy = -vx * math.tan(math.radians(rng.uniform(20, 25)))
            rate_deg = rng.uniform(50, 70)
        else:
            vx, vy, rate_deg = rng.uniform(5, 15), 0.0, 0.0
        angle = math.radians(yaw)
        self.vehicle.set_target_velocity(
            carla.Vector3D(
                x=vx * math.cos(angle) - vy * math.sin(angle),
                y=vx * math.sin(angle) + vy * math.cos(angle),
                z=0.0,
            )
        )
        self.vehicle.set_target_angular_velocity(carla.Vector3D(z=rate_deg))
        self.world.tick(self.timeout)
        state = self._observe()
        if outcome(state, cfg)[1]:
            raise RuntimeError("invalid initial state, check the spawn and speed settings")
        return state, {"horizon_ticks": self.remaining}

    def step(self, action):
        if self.vehicle is None or self.remaining <= 0:
            raise RuntimeError("reset before stepping")
        applied = command(action, self.cfg.action_mode)
        self.vehicle.apply_control(self.api.VehicleControl(**control_args(applied)))
        self.world.tick(self.timeout)
        self.remaining -= 1
        state = self._observe()
        reward, terminated, reason = outcome(state, self.cfg)
        if terminated:
            self.remaining = 0
        return state, reward, terminated, False, {"control": applied, "reason": reason}

    def close(self):
        try:
            self._destroy_vehicle()
        finally:
            if self.world is not None and self.original_settings is not None:
                self.world.apply_settings(self.original_settings)
                self.original_settings = None
