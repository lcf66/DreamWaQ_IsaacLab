"""Original ``parkour`` observation terms (48 proprio + 231 height / 48 + 3072 depth).

These terms reproduce the observation layout used by /home/lcf/parkour (legged_gym):

    lin_vel(3) | ang_vel(3) | projected_gravity(3) | commands(3) |
    dof_pos(12) | dof_vel(12) | last_actions(12) | height_measurements(1,21,11)

with observation scales: lin_vel 1.0, ang_vel 0.25, projected_gravity 1.0,
commands (2.0, 2.0, 0.25), dof_pos 1.0, dof_vel 0.05, last_actions 1.0,
height_measurements 5.0, forward_depth 1.0.

``lin_vel`` is zeroed for the non-privileged (policy) observation, matching
``use_lin_vel = False`` in the original configuration; it keeps its real value
for the privileged (critic) observation.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn.functional as F

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

# observation scales
LIN_VEL_SCALE = 1.0
ANG_VEL_SCALE = 0.25
GRAVITY_SCALE = 1.0
COMMAND_SCALE = (2.0, 2.0, 0.25)
DOF_POS_SCALE = 1.0
DOF_VEL_SCALE = 0.05
LAST_ACTION_SCALE = 1.0
HEIGHT_SCALE = 5.0
DEPTH_SCALE = 1.0
# height = clip(root_z + offset - terrain_z, -1, 1) * HEIGHT_SCALE
HEIGHT_OFFSET = -0.2

# depth camera convention: clip(d, 0, 3) / 3
DEPTH_MAX = 3.0
DEPTH_OUT_HW = (48, 64)

CLIP = (-100.0, 100.0)


def lin_vel_obs(env, asset_cfg: SceneEntityCfg, privileged: bool = False) -> torch.Tensor:
    """Base linear velocity in base frame; zeroed when not privileged."""
    vel = env.scene[asset_cfg.name].data.root_lin_vel_b
    if privileged:
        return vel * LIN_VEL_SCALE
    return torch.zeros_like(vel)


def ang_vel_obs(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.root_ang_vel_b * ANG_VEL_SCALE


def projected_gravity_obs(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.projected_gravity_b * GRAVITY_SCALE


def commands_obs(env, command_name: str = "base_velocity") -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)[:, :3]
    scale = torch.tensor(COMMAND_SCALE, device=cmd.device, dtype=cmd.dtype)
    return cmd * scale


def dof_pos_rel_obs(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return (asset.data.joint_pos - asset.data.default_joint_pos) * DOF_POS_SCALE


def dof_vel_obs(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.joint_vel * DOF_VEL_SCALE


def last_action_obs(env) -> torch.Tensor:
    """Last action sent to the environment (matches ``last_actions`` in parkour)."""
    term = env.action_manager.get_term("joint_pos")
    if hasattr(term, "action_history_buf"):
        return term.action_history_buf[:, -1] * LAST_ACTION_SCALE
    return env.action_manager.action * LAST_ACTION_SCALE


def height_measurements_obs(
    env,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Terrain height scan -> (num_envs, H*W), flattened for the ObservationManager."""
    sensor = env.scene.sensors[sensor_cfg.name]
    terrain_z = sensor.data.ray_hits_w[..., 2]
    root_z = env.scene[asset_cfg.name].data.root_pos_w[:, 2:3]
    h = torch.clip(root_z + HEIGHT_OFFSET - terrain_z, -1.0, 1.0)
    h = torch.nan_to_num(h, nan=0.0, posinf=1.0, neginf=-1.0) * HEIGHT_SCALE
    return h.reshape(env.num_envs, -1)


def forward_depth_obs(env, sensor_cfg: SceneEntityCfg, debug_vis: bool = False) -> torch.Tensor:
    """Depth image -> clip(d, 0, 3) / 3, resized to 48x64, flattened."""
    sensor = env.scene.sensors[sensor_cfg.name]
    depth = sensor.data.output["distance_to_camera"]
    if depth.dim() == 4:
        depth = depth[..., 0]
    depth = torch.nan_to_num(depth, nan=DEPTH_MAX, posinf=DEPTH_MAX)
    depth = torch.clip(depth, 0.0, DEPTH_MAX) / DEPTH_MAX
    depth = F.interpolate(
        depth.unsqueeze(1), size=DEPTH_OUT_HW, mode="bilinear", align_corners=False
    )
    return depth.flatten(1) * DEPTH_SCALE


@configclass
class TeacherObservationsCfg:
    """Teacher observation: 48 proprio + 231 height = 279 (no privileged group)."""

    @configclass
    class PolicyCfg(ObsGroup):
        lin_vel = ObsTerm(
            func=lin_vel_obs,
            params={"asset_cfg": SceneEntityCfg("robot"), "privileged": False},
            clip=CLIP,
        )
        ang_vel = ObsTerm(
            func=ang_vel_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
            clip=CLIP,
        )
        projected_gravity = ObsTerm(
            func=projected_gravity_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
            clip=CLIP,
        )
        commands = ObsTerm(
            func=commands_obs,
            params={"command_name": "base_velocity"},
            clip=CLIP,
        )
        dof_pos = ObsTerm(
            func=dof_pos_rel_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
            clip=CLIP,
        )
        dof_vel = ObsTerm(
            func=dof_vel_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
            clip=CLIP,
        )
        last_actions = ObsTerm(func=last_action_obs, clip=CLIP)
        height_measurements = ObsTerm(
            func=height_measurements_obs,
            params={
                "sensor_cfg": SceneEntityCfg("height_scanner"),
                "asset_cfg": SceneEntityCfg("robot"),
            },
            clip=CLIP,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class StudentObservationsCfg:
    """Student observation: policy = 48 proprio + 3072 depth, critic = 48 prop + 231 height."""

    @configclass
    class PolicyCfg(ObsGroup):
        lin_vel = ObsTerm(
            func=lin_vel_obs,
            params={"asset_cfg": SceneEntityCfg("robot"), "privileged": False},
            clip=CLIP,
        )
        ang_vel = ObsTerm(
            func=ang_vel_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
            clip=CLIP,
        )
        projected_gravity = ObsTerm(
            func=projected_gravity_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
            clip=CLIP,
        )
        commands = ObsTerm(
            func=commands_obs,
            params={"command_name": "base_velocity"},
            clip=CLIP,
        )
        dof_pos = ObsTerm(
            func=dof_pos_rel_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
            clip=CLIP,
        )
        dof_vel = ObsTerm(
            func=dof_vel_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
            clip=CLIP,
        )
        last_actions = ObsTerm(func=last_action_obs, clip=CLIP)
        forward_depth = ObsTerm(
            func=forward_depth_obs,
            params={
                "sensor_cfg": SceneEntityCfg("depth_camera"),
                "debug_vis": False,
            },
            clip=CLIP,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        lin_vel = ObsTerm(
            func=lin_vel_obs,
            params={"asset_cfg": SceneEntityCfg("robot"), "privileged": True},
            clip=CLIP,
        )
        ang_vel = ObsTerm(
            func=ang_vel_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
            clip=CLIP,
        )
        projected_gravity = ObsTerm(
            func=projected_gravity_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
            clip=CLIP,
        )
        commands = ObsTerm(
            func=commands_obs,
            params={"command_name": "base_velocity"},
            clip=CLIP,
        )
        dof_pos = ObsTerm(
            func=dof_pos_rel_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
            clip=CLIP,
        )
        dof_vel = ObsTerm(
            func=dof_vel_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
            clip=CLIP,
        )
        last_actions = ObsTerm(func=last_action_obs, clip=CLIP)
        height_measurements = ObsTerm(
            func=height_measurements_obs,
            params={
                "sensor_cfg": SceneEntityCfg("height_scanner"),
                "asset_cfg": SceneEntityCfg("robot"),
            },
            clip=CLIP,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# ---------------------------------------------------------------------------
# Observation segments (shapes before flattening) used by the original rsl_rl
# encoder/estimator logic to slice the flattened observation vector.
# ---------------------------------------------------------------------------
PROP_SEGMENTS = OrderedDict([
    ("lin_vel", (3,)),
    ("ang_vel", (3,)),
    ("projected_gravity", (3,)),
    ("commands", (3,)),
    ("dof_pos", (12,)),
    ("dof_vel", (12,)),
    ("last_actions", (12,)),
])

TEACHER_OBS_SEGMENTS = OrderedDict([
    *PROP_SEGMENTS.items(),
    ("height_measurements", (1, 21, 11)),
])

STUDENT_OBS_SEGMENTS = OrderedDict([
    *PROP_SEGMENTS.items(),
    ("forward_depth", (1, *DEPTH_OUT_HW)),
])

TEACHER_PRIVILEGED_OBS_SEGMENTS = TEACHER_OBS_SEGMENTS
STUDENT_PRIVILEGED_OBS_SEGMENTS = TEACHER_OBS_SEGMENTS
