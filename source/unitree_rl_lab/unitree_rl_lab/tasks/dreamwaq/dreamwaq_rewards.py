"""DreamWaQ (ICRA 2023) 奖励项：严格照搬 legged_gym 的 12 项奖励公式。

参考 ``/home/lcf/workspace/DreamWaQ/legged_gym/legged_gym/envs/base/legged_robot.py``
的 ``_reward_*`` 实现与 ``legged_robot_config.py`` 的权重。

约定（与参考一致）：

* 本文件函数返回 **未缩放** 的单步数值，``ParkourRewardManager`` 会统一乘以
  ``weight * dt``（参考在 ``_prepare_reward_function`` 中把 scale 乘过 ``dt``）。
* ``only_positive_rewards=True`` 时管理器会把每步总奖励裁剪到 ``>=0``。
* ``termination`` 权重为 ``-0.0``，参考会直接剔除，故这里不实现。

与参考的微小差异（已在此标注）：

* ``action_rate`` / ``smoothness`` 的原始动作取自 ``DelayedJointPositionAction``
  的 ``action_history_buf``（存的是裁剪前的动作），参考存的是裁剪后的动作；
  由于动作裁剪阈值为 ±100、``action_scale=0.25``，二者在实际训练中一致。
* ``base_height`` 的 ``measured_heights`` 用高度扫描射线命中点的世界 z 代替。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.sensors import ContactSensor
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from unitree_rl_lab.parkour_isaaclab.envs import ParkourManagerBasedRLEnv


# ---------------------------------------------------------------------------
# 无状态奖励
# ---------------------------------------------------------------------------
def reward_lin_vel_z(
    env: "ParkourManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """惩罚 z 轴线速度：``v_z^2``。"""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b[:, 2])


def reward_ang_vel_xy(
    env: "ParkourManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """惩罚 xy 轴角速度：``sum(w_xy^2)``。"""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)


def reward_orientation(
    env: "ParkourManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """惩罚非水平姿态：``sum(projected_gravity_xy^2)``。"""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)


def reward_tracking_lin_vel(
    env: "ParkourManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "base_velocity",
    sigma: float = 0.25,
) -> torch.Tensor:
    """xy 线速度跟踪：``exp(-|cmd_xy - v_xy|^2 / sigma)``。"""
    asset: Articulation = env.scene[asset_cfg.name]
    commands = env.command_manager.get_command(command_name)
    lin_vel_error = torch.sum(torch.square(commands[:, :2] - asset.data.root_lin_vel_b[:, :2]), dim=1)
    return torch.exp(-lin_vel_error / sigma)


def reward_tracking_ang_vel(
    env: "ParkourManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "base_velocity",
    sigma: float = 0.25,
) -> torch.Tensor:
    """yaw 角速度跟踪：``exp(-(cmd_yaw - w_z)^2 / sigma)``。"""
    asset: Articulation = env.scene[asset_cfg.name]
    commands = env.command_manager.get_command(command_name)
    ang_vel_error = torch.square(commands[:, 2] - asset.data.root_ang_vel_b[:, 2])
    return torch.exp(-ang_vel_error / sigma)


def reward_joint_power(
    env: "ParkourManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """关节功率：``sum(|dq| * |tau|)``。"""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.abs(asset.data.joint_vel) * torch.abs(asset.data.applied_torque), dim=1)


def reward_power_distribution(
    env: "ParkourManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """功率分布：``var(|tau * dq|, dim=joint)``（无偏方差，参考 ``torch.var``）。"""
    asset: Articulation = env.scene[asset_cfg.name]
    power = asset.data.applied_torque * asset.data.joint_vel
    return torch.var(torch.abs(power), dim=1)


def reward_base_height(
    env: "ParkourManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_height: float = 0.38,
) -> torch.Tensor:
    """机身高度跟踪：``(mean(root_z - terrain_z) - target)^2``。

    参考 ``_reward_base_height`` 使用 ``measured_heights``（地形高度采样）；
    这里用高度扫描射线命中点的世界 z 代替。未命中（nan/inf）的射线不参与
    平均；若某环境整帧全部未命中，则该步高度项返回 0（既不惩罚也不给错误梯度）。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    terrain_z = sensor.data.ray_hits_w[..., 2]
    root_z = asset.data.root_pos_w[:, 2:3]
    # 射线未命中时 ray_hits_w 为 nan/inf：用有限值掩码只对命中射线求平均。
    # 旧实现用 root_z 兜底会让 base_height 恒为 0，高度项退化成常数 0.38²，
    # 策略收不到高度梯度；同时未过滤 inf 会产生 -inf 奖励，污染 PPO。
    valid = torch.isfinite(terrain_z)
    valid_f = valid.float()
    height = root_z - torch.where(valid, terrain_z, torch.zeros_like(terrain_z))
    count = valid_f.sum(dim=1).clamp(min=1.0)
    base_height = (height * valid_f).sum(dim=1) / count
    reward = torch.square(base_height - target_height)
    # 整帧全部 miss 的环境不施加高度惩罚，避免给出错误的“高度为 0”梯度
    return torch.where(valid.any(dim=1), reward, torch.zeros_like(reward))


# ---------------------------------------------------------------------------
# 有状态奖励（需要跨步缓冲，reset 时清零）
# ---------------------------------------------------------------------------
class RewardDofAcc(ManagerTermBase):
    """关节加速度惩罚：``sum(((qvel_{t-1} - qvel_t) / dt)^2)``。"""

    def __init__(self, cfg: RewardTermCfg, env: "ParkourManagerBasedRLEnv"):
        super().__init__(cfg, env)
        asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        self._last_joint_vel = torch.zeros_like(asset.data.joint_vel)
        self._dt = env.step_dt

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        # 对齐参考 ``reset_idx`` 的 ``self.last_dof_vel[env_ids] = 0.``
        # （legged_robot.py 第 199 行）：reset 后首步的加速度从 0 开始算。
        if env_ids is None:
            self._last_joint_vel[:] = 0.0
        else:
            self._last_joint_vel[env_ids] = 0.0

    def __call__(
        self,
        env: "ParkourManagerBasedRLEnv",
        asset_cfg: SceneEntityCfg,
    ) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        joint_vel = asset.data.joint_vel
        acc = (self._last_joint_vel - joint_vel) / self._dt
        self._last_joint_vel[:] = joint_vel
        return torch.sum(torch.square(acc), dim=1)


class RewardActionRate(ManagerTermBase):
    """动作变化率惩罚：``sum((a_{t-1} - a_t)^2)``。"""

    def __init__(self, cfg: RewardTermCfg, env: "ParkourManagerBasedRLEnv"):
        super().__init__(cfg, env)
        self._action_name = cfg.params.get("action_name", "joint_pos")

    def __call__(
        self,
        env: "ParkourManagerBasedRLEnv",
        action_name: str = "joint_pos",
    ) -> torch.Tensor:
        buf = env.action_manager.get_term(action_name).action_history_buf
        diff = buf[:, -1, :] - buf[:, -2, :]
        return torch.sum(torch.square(diff), dim=1)


class RewardSmoothness(ManagerTermBase):
    """动作二阶差分惩罚：``sum((t_t - 2 t_{t-1} + t_{t-2})^2 * mask)``。

    ``t`` 为关节位置目标（``processed_actions``），二阶差分等价于
    ``action_scale * (a_t - 2 a_{t-1} + a_{t-2})``（默认偏置会相互抵消）。
    ``mask`` 要求上两步动作均非零（忽略 reset 后的头两步）。
    """

    def __init__(self, cfg: RewardTermCfg, env: "ParkourManagerBasedRLEnv"):
        super().__init__(cfg, env)
        term = env.action_manager.get_term(cfg.params.get("action_name", "joint_pos"))
        self._action_scale = term._scale
        self._action_name = cfg.params.get("action_name", "joint_pos")

    def __call__(
        self,
        env: "ParkourManagerBasedRLEnv",
        action_name: str = "joint_pos",
    ) -> torch.Tensor:
        term = env.action_manager.get_term(action_name)
        buf = term.action_history_buf
        a_t = buf[:, -1, :]
        a_t1 = buf[:, -2, :]
        a_t2 = buf[:, -3, :]
        # 关节位置目标的二阶差分 = action_scale * 原始动作的二阶差分
        diff = self._action_scale * (a_t - 2.0 * a_t1 + a_t2)
        mask = (a_t1 != 0.0) & (a_t2 != 0.0)
        return torch.sum(torch.square(diff) * mask, dim=1)


class RewardFeetAirTime(ManagerTermBase):
    """鼓励较长步幅：首次触地时 ``(feet_air_time - 0.5)`` 求和。"""

    def __init__(self, cfg: RewardTermCfg, env: "ParkourManagerBasedRLEnv"):
        super().__init__(cfg, env)
        self._sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        self._sensor_cfg = cfg.params["sensor_cfg"]
        self._command_name = cfg.params.get("command_name", "base_velocity")
        num_feet = len(self._sensor_cfg.body_ids)
        self._feet_air_time = torch.zeros(env.num_envs, num_feet, device=self.device)
        self._last_contacts = torch.zeros(env.num_envs, num_feet, dtype=torch.bool, device=self.device)
        self._dt = env.step_dt

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        # 参考 ``reset_idx`` 只清 ``feet_air_time``，不清 ``last_contacts``；
        # 这里保持一致（注意：启动时 last_contacts 初值为 False）。
        if env_ids is None:
            self._feet_air_time[:] = 0.0
        else:
            self._feet_air_time[env_ids] = 0.0

    def __call__(
        self,
        env: "ParkourManagerBasedRLEnv",
        sensor_cfg: SceneEntityCfg,
        command_name: str = "base_velocity",
    ) -> torch.Tensor:
        forces = self._sensor.data.net_forces_w[:, sensor_cfg.body_ids]  # (N, 4, 3)
        contact = forces[:, :, 2] > 1.0
        contact_filt = torch.logical_or(contact, self._last_contacts)
        self._last_contacts = contact
        first_contact = (self._feet_air_time > 0.0) * contact_filt
        self._feet_air_time += self._dt
        rew = torch.sum((self._feet_air_time - 0.5) * first_contact, dim=1)
        commands = env.command_manager.get_command(command_name)
        rew *= torch.norm(commands[:, :2], dim=1) > 0.1
        self._feet_air_time *= ~contact_filt
        return rew


@configclass
class DreamWaQRewardsCfg:
    """12 项奖励，权重严格照搬参考 ``legacy legged_robot_config.rewards.scales``。"""

    reward_tracking_lin_vel = RewTerm(
        func=reward_tracking_lin_vel,
        weight=1.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "sigma": 0.25},
    )
    reward_tracking_ang_vel = RewTerm(
        func=reward_tracking_ang_vel,
        weight=0.5,
        params={"asset_cfg": SceneEntityCfg("robot"), "sigma": 0.25},
    )
    reward_lin_vel_z = RewTerm(
        func=reward_lin_vel_z,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    reward_ang_vel_xy = RewTerm(
        func=reward_ang_vel_xy,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    reward_orientation = RewTerm(
        func=reward_orientation,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    reward_dof_acc = RewTerm(
        func=RewardDofAcc,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    reward_base_height = RewTerm(
        func=reward_base_height,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "asset_cfg": SceneEntityCfg("robot"),
            "target_height": 0.38,
        },
    )
    reward_feet_air_time = RewTerm(
        func=RewardFeetAirTime,
        weight=0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },
    )
    reward_action_rate = RewTerm(
        func=RewardActionRate,
        weight=-0.01,
        params={"action_name": "joint_pos"},
    )
    reward_joint_power = RewTerm(
        func=reward_joint_power,
        weight=-2e-5,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    reward_smoothness = RewTerm(
        func=RewardSmoothness,
        weight=-0.01,
        params={"action_name": "joint_pos"},
    )
    reward_power_distribution = RewTerm(
        func=reward_power_distribution,
        weight=-10e-6,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
