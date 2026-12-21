# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to activate certain terminations.

The functions can be passed to the :class:`isaaclab.managers.TerminationTermCfg` object to enable
the termination introduced by the function.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math  import euler_xyz_from_quat, wrap_to_pi
from unitree_rl_lab.parkour_isaaclab.envs.mdp import ParkourEvent
 
if TYPE_CHECKING:
    from unitree_rl_lab.parkour_isaaclab.envs import ParkourManagerBasedRLEnv

def terminate_episode(
    env: ParkourManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):  
    reset_buf = torch.zeros((env.num_envs, ), dtype=torch.bool, device=env.device)
    asset: Articulation = env.scene[asset_cfg.name]
    roll, pitch, _ = euler_xyz_from_quat(asset.data.root_state_w[:,3:7])
    roll_cutoff = torch.abs(wrap_to_pi(roll)) > 1.5
    pitch_cutoff = torch.abs(wrap_to_pi(pitch)) > 1.5
    time_out_buf = env.episode_length_buf >= env.max_episode_length
    parkour_event: ParkourEvent =  env.parkour_manager.get_term('base_parkour')    
    reach_goal_cutoff = parkour_event.cur_goal_idx >= env.scene.terrain.cfg.terrain_generator.num_goals
    height_cutoff = asset.data.root_state_w[:, 2] < -0.25
    time_out_buf |= reach_goal_cutoff
    reset_buf |= time_out_buf
    reset_buf |= roll_cutoff
    reset_buf |= pitch_cutoff
    reset_buf |= height_cutoff
    return reset_buf

def terminate_outside_flat_terrain(
    env: ParkourManagerBasedRLEnv,
    parkour_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """随机命令地形（平地）越界即终止。

    平地上取消导航、只做速度跟踪，不再建物理墙；机器人一旦走出平地连续地形带
    （横向超出该带、或纵向超出地形前后边界）就结束 episode，避免它跑到相邻的
    障碍地形上继续刷速度跟踪奖励。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    parkour_event: ParkourEvent = env.parkour_manager.get_term(parkour_name)
    # 只有平地（随机命令地形）环境参与越界判定
    in_flat = parkour_event.is_random_cmd_terrain
    reset_buf = torch.zeros((env.num_envs, ), dtype=torch.bool, device=env.device)
    if not bool(in_flat.any()):
        return reset_buf
    bounds = getattr(env, "_flat_terrain_bounds", None)
    if bounds is None:
        # 平地在课程模式下是一条连续列带：从生成器的地形名矩阵取出其列范围，
        # 课程只改行不改列，范围固定，只需算一次。
        generator = env.scene.terrain.terrain_generator_class
        gen_cfg = generator.cfg
        size_x, size_y = gen_cfg.size[0], gen_cfg.size[1]
        random_names = tuple(parkour_event.cfg.random_terrain_names)
        row_names = generator.terrain_names[0, :, 0]
        flat_cols = [i for i in range(gen_cfg.num_cols) if str(row_names[i]) in random_names]
        if len(flat_cols) == 0:
            env._flat_terrain_bounds = None
            return reset_buf
        # 地形生成器最后会把整张地形平移到以世界原点为中心（见 TerrainGenerator.generate），
        # 因此格子列范围需要减去半幅偏移，否则边界会落在错误的位置。
        x_half = 0.5 * float(gen_cfg.num_rows) * size_x
        y_half = 0.5 * float(gen_cfg.num_cols) * size_y
        bounds = (
            -x_half,
            x_half,
            float(min(flat_cols)) * size_y - y_half,
            float(max(flat_cols) + 1) * size_y - y_half,
        )
        env._flat_terrain_bounds = bounds
    x_min, x_max, y_min, y_max = bounds
    pos = asset.data.root_state_w[:, :2]
    out_of_band = (
        (pos[:, 0] < x_min)
        | (pos[:, 0] > x_max)
        | (pos[:, 1] < y_min)
        | (pos[:, 1] > y_max)
    )
    return out_of_band & in_flat

def walk_terminate_episode(
    env: ParkourManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):  
    reset_buf = torch.zeros((env.num_envs, ), dtype=torch.bool, device=env.device)
    asset: Articulation = env.scene[asset_cfg.name]
    roll, pitch, _ = euler_xyz_from_quat(asset.data.root_state_w[:,3:7])
    roll_cutoff = torch.abs(wrap_to_pi(roll)) > 0.8
    pitch_cutoff = torch.abs(wrap_to_pi(pitch)) > 0.8
    time_out_buf = env.episode_length_buf >= env.max_episode_length
    height_cutoff = asset.data.root_state_w[:, 2] < -0.25
    reset_buf |= time_out_buf
    reset_buf |= roll_cutoff
    reset_buf |= pitch_cutoff
    reset_buf |= height_cutoff
    return reset_buf