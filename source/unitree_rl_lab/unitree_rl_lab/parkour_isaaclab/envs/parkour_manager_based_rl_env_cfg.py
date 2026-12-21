# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

from isaaclab.utils import configclass

from isaaclab.envs.manager_based_rl_env_cfg import ManagerBasedRLEnvCfg
from unitree_rl_lab.parkour_isaaclab.envs.parkour_ui import ParkourManagerBasedRLEnvWindow

@configclass
class ParkourManagerBasedRLEnvCfg(ManagerBasedRLEnvCfg):
    ui_window_class_type: type | None = ParkourManagerBasedRLEnvWindow
    parkours: object = MISSING

    # 奖励聚合方式（默认线性求和，保持既有任务行为不变）：
    # use_ji22_reward=True 时使用 walk 任务同款的 ji22 指数聚合，
    #   reward = pos * exp(neg / sigma_rew_neg)，恒 >= 0。
    use_ji22_reward: bool = False
    sigma_rew_neg: float = 0.05