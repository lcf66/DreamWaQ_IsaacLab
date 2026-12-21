"""DreamWaQ (ICRA 2023) 观测项：当前 45 维本体感知 + 5 帧历史 + 特权观测。

严格对齐参考实现 ``/home/lcf/workspace/DreamWaQ/legged_gym``：

policy（actor 输入，270 维）
    ``cat(current_45, history_flat_225)``，其中单帧 45 维顺序为::

        ang_vel(3)*0.25 | projected_gravity(3) | commands(3)*[2,2,0.25] |
        (dof_pos-default)(12) | dof_vel(12)*0.05 | actions(12)

    历史缓冲区为**过去** 5 帧（最旧在前，**不含当前帧**）：返回
    ``[o_{t-5},...,o_{t-1}]``，与当前帧 ``o_t`` 分开。观测噪声只加在
    当前帧上，历史帧保存的是加噪后的观测（对齐
    ``legged_robot.py::_get_noise_scale_vec`` 的实际行为）。

critic（286 维左右，随机器人 body 数变化）
    ``current_45 | base_lin_vel*2 | (contact_forces-25)*0.04 | heights``

    * ``base_lin_vel``：机体系真值线速度，缩放 2.0（``obs_scales.lin_vel``）。
    * ``contact_forces``：所有刚体 net contact force 展平，按
      ``normalization.contact_force_range=[0,50]`` 归一化为 ``(f-25)*0.04``。
    * ``heights``：17×11=187 点高度扫描，
      ``clip(root_z - 0.5 - terrain_z, -1, 1) * 5``（注意参考用常量 0.5，
      而不是 ``base_height_target``）。

与参考实现的一致性说明：

1. 参考 ``HistoryWrapper.reset_idx`` / ``reset`` 会把 ``obs_history`` 清零；
   本实现同样在 reset 时清空对应环境的缓冲区，因此 reset 后前几帧历史为 0。
2. 参考 ``legged_robot.step`` 在模拟前先对 ``obs_hist_buf`` 左移并追加**上一步**
   的 ``obs_buf``，随后才更新出当前帧；因此 actor 拿到的历史是
   ``[o_{t-5},...,o_{t-1}]``（**不含当前帧**），decoder 用它预测当前帧。
   本实现同样先返回旧缓冲区、再把当前帧写入缓冲区，语义一致。

与参考实现的已知差异（均在此显式标注）：无。
"""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Sequence

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.parkour.aliengo.parkour_observations import (
    ang_vel_obs,
    commands_obs,
    dof_pos_rel_obs,
    dof_vel_obs,
    last_action_obs,
    projected_gravity_obs,
)

if TYPE_CHECKING:
    from unitree_rl_lab.parkour_isaaclab.envs import ParkourManagerBasedRLEnv

CLIP = (-100.0, 100.0)

# 参考 legged_gym（Isaac Gym）的关节顺序：leg-major。
# 本地 IsaacLab 由 URDF 转 USD 后是 hip-major（FL_hip, FR_hip, RL_hip, RR_hip,
# FL_thigh, ...），两者不同，必须显式重排才能与参考策略/参考网络通道一致。
DREAMWAQ_JOINT_ORDER = [
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
]


def reference_joint_perm(env: "ParkourManagerBasedRLEnv") -> torch.Tensor:
    """本地关节顺序 -> 参考（leg-major）顺序的索引。

    用法：``x_local[:, perm]`` 得到参考顺序的 12 维向量。
    """
    order = list(env.scene["robot"].joint_names)
    return torch.tensor(
        [order.index(name) for name in DREAMWAQ_JOINT_ORDER],
        device=env.device,
        dtype=torch.long,
    )


# 单帧本体感知维度：ang_vel(3) + gravity(3) + commands(3)
#                    + dof_pos(12) + dof_vel(12) + actions(12)
PROPRIO_DIM = 45
HISTORY_LEN = 5
# policy 总维度：当前帧(45) + 5 帧历史
POLICY_DIM = (HISTORY_LEN + 1) * PROPRIO_DIM

# 参考 height scan：x∈[-0.8,0.8] 共 17 点，y∈[-0.5,0.5] 共 11 点
HEIGHT_GRID = (17, 11)
HEIGHT_SCALE = 5.0
# 参考 ``compute_observations`` 中的常量偏移（不是 base_height_target）
HEIGHT_OFFSET = 0.5

# 参考 normalization.contact_force_range = [0.0, 50.0]
CONTACT_FORCE_RANGE = (0.0, 50.0)

LIN_VEL_SCALE = 2.0

# 参考 ``_get_noise_scale_vec`` 在 45 维观测上按 48 维槽位赋值得到的真实噪声尺度：
#   [0:3]  = lin_vel 噪声 0.1 * lin_vel 缩放 2.0      = 0.2
#   [3:6]  = gravity 噪声 0.05                       = 0.05
#   [6:9]  = ang_vel 噪声 0.2 * ang_vel 缩放 0.25     = 0.05
#   [9:12] = 0（参考注释该槽位是 commands）
#   [12:24]= dof_pos 噪声 0.01                       = 0.01
#   [24:36]= dof_vel 噪声 1.5 * dof_vel 缩放 0.05     = 0.075
#   [36:45]= 0（参考注释该槽位是 previous actions）
NOISE_SCALE_VEC = (
    [0.2] * 3
    + [0.05] * 3
    + [0.05] * 3
    + [0.0] * 3
    + [0.01] * 12
    + [0.075] * 12
    + [0.0] * 9
)


def current_proprio_obs(
    env: "ParkourManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """当前帧 45 维本体感知（无噪声）。

    顺序与参考 ``legged_robot.py::compute_observations`` 完全一致。
    ``dof_pos``/``dof_vel`` 两个 12 维块会从本地 hip-major 关节顺序重排到参考的
    leg-major 顺序；``last_action`` 来自动作项（已按参考顺序配置）。
    """
    perm = reference_joint_perm(env)
    return torch.cat(
        [
            ang_vel_obs(env, asset_cfg),
            projected_gravity_obs(env, asset_cfg),
            commands_obs(env, command_name),
            dof_pos_rel_obs(env, asset_cfg)[:, perm],
            dof_vel_obs(env, asset_cfg)[:, perm],
            last_action_obs(env),
        ],
        dim=-1,
    )


class DreamWaQProprioHistoryObs(ManagerTermBase):
    """policy 观测：当前帧(45) + 过去 5 帧历史(225) = 270。

    历史缓冲区保存「加噪后」的观测；每次调用先返回旧缓冲区
    ``[o_{t-5},...,o_{t-1}]``，再把当前帧压入缓冲区供下一步使用（与参考
    ``legged_robot.step`` 一致）。reset 时清空对应环境的缓冲区。
    """

    def __init__(self, cfg: ObsTerm, env: "ParkourManagerBasedRLEnv"):
        super().__init__(cfg, env)
        self.history_length = int(cfg.params["history_length"])
        self.add_noise = bool(cfg.params.get("add_noise", True))
        self._noise_vec = torch.tensor(NOISE_SCALE_VEC, device=env.device, dtype=torch.float32)
        assert self._noise_vec.numel() == PROPRIO_DIM, "noise vector must match proprio dim"
        self._buffer = torch.zeros(
            env.num_envs, self.history_length, PROPRIO_DIM, device=env.device
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self._buffer[:] = 0.0
        else:
            self._buffer[env_ids] = 0.0

    def __call__(
        self,
        env: "ParkourManagerBasedRLEnv",
        asset_cfg: SceneEntityCfg,
        history_length: int,
        add_noise: bool = True,
    ) -> torch.Tensor:
        current = current_proprio_obs(env, asset_cfg)
        if add_noise:
            current = current + (2.0 * torch.rand_like(current) - 1.0) * self._noise_vec
        # 参考 legged_robot.step：先返回旧缓冲区（上一时刻的历史），
        # 再把当前帧追加进缓冲区供下一步使用，因此返回的历史是
        # [o_{t-5}, ..., o_{t-1}]，不含当前帧 o_t。
        history = self._buffer
        self._buffer = torch.cat([self._buffer[:, 1:], current.unsqueeze(1)], dim=1)
        return torch.cat([current, history.reshape(env.num_envs, -1)], dim=-1)


def priv_lin_vel_obs(
    env: "ParkourManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """真值基座线速度（机体系），缩放 2.0（``obs_scales.lin_vel``）。"""
    vel = env.scene[asset_cfg.name].data.root_lin_vel_b
    return vel * LIN_VEL_SCALE


def contact_force_obs(
    env: "ParkourManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg,
    force_range: tuple[float, float] = CONTACT_FORCE_RANGE,
) -> torch.Tensor:
    """全部刚体 net contact force，归一化 ``(f - shift) * scale`` 后展平。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w
    if not isinstance(sensor_cfg.body_ids, slice):
        forces = forces[:, sensor_cfg.body_ids]
    forces = forces.reshape(env.num_envs, -1)
    scale = 2.0 / (force_range[1] - force_range[0])
    shift = 0.5 * (force_range[1] + force_range[0])
    return (forces - shift) * scale


def height_measurements_obs(
    env: "ParkourManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """17×11 高度扫描，``clip(root_z - 0.5 - terrain_z, -1, 1) * 5``。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    terrain_z = sensor.data.ray_hits_w[..., 2]
    root_z = env.scene[asset_cfg.name].data.root_pos_w[:, 2:3]
    h = torch.clip(root_z - HEIGHT_OFFSET - terrain_z, -1.0, 1.0)
    h = torch.nan_to_num(h, nan=0.0, posinf=1.0, neginf=-1.0) * HEIGHT_SCALE
    return h.reshape(env.num_envs, -1)


@configclass
class DreamWaQObservationsCfg:
    """policy = 270（当前 45 + 5×45 历史）；critic = 45 + 3 + 3N + 187。"""

    @configclass
    class PolicyCfg(ObsGroup):
        proprio_current_history = ObsTerm(
            func=DreamWaQProprioHistoryObs,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "history_length": HISTORY_LEN,
                "add_noise": True,
            },
            clip=CLIP,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        current_proprio = ObsTerm(
            func=current_proprio_obs,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "command_name": "base_velocity",
            },
            clip=CLIP,
        )
        lin_vel = ObsTerm(
            func=priv_lin_vel_obs,
            params={"asset_cfg": SceneEntityCfg("robot")},
            clip=CLIP,
        )
        contact_forces = ObsTerm(
            func=contact_force_obs,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces"),
                "force_range": CONTACT_FORCE_RANGE,
            },
            clip=CLIP,
        )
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


# policy 观测分段（未展平时的形状）；critic 的 body 数依赖实际机器人，运行时推导
DREAMWAQ_OBS_SEGMENTS = OrderedDict([
    ("proprio_current_history", (HISTORY_LEN + 1, PROPRIO_DIM)),
])

DREAMWAQ_PRIVILEGED_OBS_SEGMENTS = OrderedDict([
    ("current_proprio", (PROPRIO_DIM,)),
    ("lin_vel", (3,)),
    # 参考 Go1 为 17 个刚体；Aliengo 实际 body 数在训练脚本中按观测维度推导
    ("contact_forces", (17 * 3,)),
    ("height_measurements", (1, *HEIGHT_GRID)),
])
