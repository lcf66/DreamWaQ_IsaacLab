"""DreamWaQ 事件与终止函数。

对齐参考 ``/home/lcf/workspace/DreamWaQ/legged_gym/legged_gym/envs/base/legged_robot.py``：

* ``_reset_root_states``：在格子中心基础上，xy 再均匀 ±1m，根速度 6 维均匀 ±0.5；
* ``_reset_dofs``：关节位置 = 默认值 × U(0.5,1.5)，关节速度 = 0（直接用
  ``isaaclab.envs.mdp.events.reset_joints_by_scale``）；
* ``_randomize_dof_props`` / ``_randomize_rigid_body_props``：motor strength、
  Kp/Kd、摩擦、质量、质心的 startup 随机化；
* ``check_termination``：base 接触力范数 > 1 终止 + ``episode_length_buf >
  max_episode_length`` 超时。

已知与参考的差异：参考中 motor_strength / Kp_factor / Kd_factor 虽被采样，
但 ``_compute_torques`` 未使用（dead code）。本移植按“意图”实现为对
``actuator.effort_limit`` / 刚度 / 阻尼的实际缩放（startup 执行一次）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
import isaaclab.utils.math as math_utils

from unitree_rl_lab.parkour_isaaclab.actuators import ParkourDCMotor

if TYPE_CHECKING:
    from unitree_rl_lab.parkour_isaaclab.envs import ParkourManagerBasedRLEnv


def reset_root_state_dreamwaq(
    env: "ParkourManagerBasedRLEnv",
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    offset: float = 3.0,
    apply_offset: bool = True,
    ignore_origin_z: bool = False,
):
    """重置根状态：位置（含格子偏移）+ xy ±1m，根速度 6 维 ±0.5。

    对齐参考 ``_reset_root_states``（``custom_origins=True`` 分支）。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    terrain_gen_cfg = env.scene.terrain.cfg.terrain_generator
    root_states = asset.data.default_root_state[env_ids].clone()
    origin = env.scene.env_origins[env_ids].clone()
    if ignore_origin_z:
        origin[:, -1] = 0
    positions = root_states[:, 0:3] + origin
    if apply_offset and terrain_gen_cfg is not None and terrain_gen_cfg.num_rows * terrain_gen_cfg.num_cols > 1:
        positions = positions - torch.tensor(
            (terrain_gen_cfg.size[1] + offset, 0, 0), device=positions.device, dtype=positions.dtype
        )
    # 参考：xy 在中心 ±1m 内随机
    positions[:, :2] += math_utils.sample_uniform(-1.0, 1.0, (len(env_ids), 2), device=positions.device)
    # 根速度 6 维（线速度 + 角速度）均匀 ±0.5，覆盖默认零速
    root_vel = math_utils.sample_uniform(-0.5, 0.5, (len(env_ids), 6), device=positions.device)
    asset.write_root_pose_to_sim(torch.cat([positions, root_states[:, 3:7]], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(root_vel, env_ids=env_ids)


def randomize_motor_strength(
    env: "ParkourManagerBasedRLEnv",
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    strength_range: tuple[float, float] = (0.9, 1.1),
):
    """按环境缩放执行器力矩上限（参考 ``motor_strength_range``）。"""
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(asset.num_instances, device=asset.device)
    for actuator in asset.actuators.values():
        strength = math_utils.sample_uniform(
            strength_range[0],
            strength_range[1],
            (len(env_ids), actuator.num_joints),
            device=asset.device,
        )
        actuator.effort_limit[env_ids] *= strength
        if isinstance(actuator, ParkourDCMotor) and isinstance(actuator._saturation_effort, torch.Tensor):
            actuator._saturation_effort[env_ids] *= strength


def terminate_on_base_contact(
    env: "ParkourManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names="base"),
) -> torch.Tensor:
    """base 接触力范数 > 1N 终止（参考 ``check_termination``）。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w[:, sensor_cfg.body_ids]
    return torch.any(torch.norm(forces, dim=-1) > 1.0, dim=1)


def dreamwaq_time_out(env: "ParkourManagerBasedRLEnv") -> torch.Tensor:
    """超时终止：``episode_length_buf > max_episode_length``（严格大于）。"""
    return env.episode_length_buf > env.max_episode_length
