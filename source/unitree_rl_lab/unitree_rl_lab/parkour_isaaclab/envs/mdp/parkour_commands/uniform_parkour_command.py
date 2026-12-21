
from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import omni.log

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm 
from isaaclab.markers import VisualizationMarkers

if TYPE_CHECKING:
    from unitree_rl_lab.parkour_isaaclab.envs import ParkourManagerBasedEnv
    from .parkour_command_cfg import ParkourCommandCfg

class UniformParkourCommand(CommandTerm):
    cfg: ParkourCommandCfg

    def __init__(self, cfg: ParkourCommandCfg, env: ParkourManagerBasedEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_target = torch.zeros(self.num_envs, device=self.device)
        # goal-based 模式：缓存采样到的 x 速度，并引用地形目标点 term
        self.sampled_x_cmd_buffer = torch.zeros(self.num_envs, device=self.device)
        # 注意：command_manager 先于 parkour_manager 创建，这里延迟查找目标点 term
        self.parkour_event = None
        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        """Return a string representation of the command generator."""
        msg = "UniformVelocityCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time: {self.cfg.resampling_time_range}\n"
        if self.cfg.is_goal_based:
            msg += f"\tGoal-based, goal term: {self.cfg.goal_term_name}\n"
            msg += f"\tGoal ratios: {self.cfg.goal_based}"
        else:
            msg += f"\tSmall command to zero: {self.cfg.small_commands_to_zero}"
        return msg

    @property
    def command(self) -> torch.Tensor:
        """The desired base velocity command in the base frame. Shape is (num_envs, 3)."""
        return self.vel_command_b


    def _update_metrics(self):
        # time for which the command was executed
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt
        # logs data
        self.metrics["error_vel_xy"] += (
            torch.norm(self.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b[:, :2], dim=-1) / max_command_step
        )
        self.metrics["error_vel_yaw"] += (
            torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_ang_vel_b[:, 2]) / max_command_step
        )

    def _resample_command(self, env_ids: Sequence[int]):
        r = torch.empty(len(env_ids), device=self.device)
        if self.cfg.is_goal_based:
            parkour_event = self._get_parkour_event()
            # 对齐 /home/lcf/parkour 的 _resample_commands：
            # 采样 x/y/yaw，先做幅值截止，再缓存 x 供目标点逻辑使用。
            # 注意：每个分量单独分配张量，避免 uniform_ 原地复用导致别名覆盖。
            lin_x = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.ranges.lin_vel_x)
            lin_y = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.ranges.lin_vel_y)
            yaw = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.ranges.ang_vel_yaw)
            # 随机命令地形（如平地）使用完整随机范围；
            # 其余地形只采样正向速度，楼梯地形的返程在 _update_goal_based_command 中取负。
            if parkour_event is not None:
                forward_x = torch.empty(len(env_ids), device=self.device).uniform_(
                    *self.cfg.forward_lin_vel_x
                )
                is_random = parkour_event.is_random_cmd_terrain[env_ids]
                lin_x = torch.where(is_random, lin_x, forward_x)
            mask = torch.norm(torch.stack([lin_x, lin_y], dim=-1), dim=-1) > self.cfg.lin_cmd_cutoff
            lin_x = lin_x * mask
            lin_y = lin_y * mask
            yaw = yaw * (torch.abs(yaw) > self.cfg.ang_cmd_cutoff)
            self.vel_command_b[env_ids, 0] = lin_x
            self.vel_command_b[env_ids, 1] = lin_y
            self.vel_command_b[env_ids, 2] = yaw
            self.sampled_x_cmd_buffer[env_ids] = lin_x
            return
        if getattr(self.cfg.ranges, "ang_vel_yaw", None) is not None:
            # -- 纯速度模式（rough 阶段）：x/y/yaw 独立均匀采样，
            # 对齐 legged_gym 的 _resample_commands（heading_command=False）
            lin_x = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.ranges.lin_vel_x)
            lin_y = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.ranges.lin_vel_y)
            yaw = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.ranges.ang_vel_yaw)
            lin_cmd_cutoff = getattr(self.cfg, "lin_cmd_cutoff", 0.2)
            ang_cmd_cutoff = getattr(self.cfg, "ang_cmd_cutoff", 0.2)
            mask = torch.norm(torch.stack([lin_x, lin_y], dim=-1), dim=-1) > lin_cmd_cutoff
            lin_x = lin_x * mask
            lin_y = lin_y * mask
            yaw = yaw * (torch.abs(yaw) > ang_cmd_cutoff)
            self.vel_command_b[env_ids, 0] = lin_x
            self.vel_command_b[env_ids, 1] = lin_y
            self.vel_command_b[env_ids, 2] = yaw
            return
        # -- heading 模式（parkour_pro 原始行为）
        # -- linear velocity - x direction
        self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
        # heading target
        self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
        # update standing envs
        if self.cfg.small_commands_to_zero:
            self.vel_command_b[env_ids, :2] *= torch.abs(self.vel_command_b[env_ids, 0:1]) \
                                            > self.cfg.clips.lin_vel_clip

    def _update_command(self):
        if self.cfg.is_goal_based:
            self._update_goal_based_command()
            return
        if getattr(self.cfg.ranges, "ang_vel_yaw", None) is not None:
            # -- 纯速度模式：yaw 由采样直接给出，不做 heading P 控制
            return
        # -- heading 模式（parkour_pro 原始行为）
        heading_error = math_utils.wrap_to_pi(self.heading_target  - \
                                            self.robot.data.heading_w) * self.cfg.heading_control_stiffness
        self.vel_command_b[:, 2] = torch.clip(heading_error,
                    min= -1,
                    max= 1,
                    )
        self.vel_command_b[:, 2] *= torch.abs(self.vel_command_b[:, 2]) > self.cfg.clips.ang_vel_clip

    def _get_parkour_event(self):
        """延迟获取目标点 term（command_manager 先于 parkour_manager 创建）。"""
        if self.parkour_event is None:
            parkour_manager = getattr(self._env, "parkour_manager", None)
            if parkour_manager is not None:
                self.parkour_event = parkour_manager.get_term(self.cfg.goal_term_name)
        return self.parkour_event

    def _update_goal_based_command(self):
        """基于地形目标点生成命令，复刻 legged_robot_field._update_command_by_terrain_goal。"""
        parkour_event = self._get_parkour_event()
        if parkour_event is None:
            return
        goal = self.cfg.goal_based
        # 地形相关命令模式：
        #   random  —— 平地等地形：保留 _resample_command 采样的随机速度命令
        #   reverse —— 楼梯地形中本回合判定为“倒着爬”的环境：机头转向目标反方向，负向 x 速度
        #   其余地形 —— 按目标点生成正向前进命令
        is_random_cmd = parkour_event.is_random_cmd_terrain
        is_reverse = parkour_event.reverse_direction
        follow_goal = ~(is_random_cmd | is_reverse)
        # ParkourEvent 每步更新的机器人 -> 当前目标点向量（地形/世界对齐系，单位 m）
        target_pos_rel = parkour_event.target_pos_rel
        # 旋转到机器人坐标系（仅偏航）
        heading = self.robot.data.heading_w
        cos_h, sin_h = torch.cos(heading), torch.sin(heading)
        goal_x = cos_h * target_pos_rel[:, 0] + sin_h * target_pos_rel[:, 1]
        goal_y = -sin_h * target_pos_rel[:, 0] + cos_h * target_pos_rel[:, 1]
        # 目标方向相对机头的偏航角
        goal_yaw = torch.atan2(goal_y, goal_x)

        # -- x / y 线速度命令
        x_cmd = torch.clip(
            goal_x * (1.0 if goal.x_ratio is None else goal.x_ratio),
            min=self.cfg.ranges.lin_vel_x[0], max=self.cfg.ranges.lin_vel_x[1],
        )
        if goal.follow_cmd_cutoff:
            x_cmd = x_cmd * (torch.abs(x_cmd) >= self.cfg.lin_cmd_cutoff)
        y_cmd = torch.clip(
            goal_y * goal.y_ratio,
            min=self.cfg.ranges.lin_vel_y[0], max=self.cfg.ranges.lin_vel_y[1],
        )
        if goal.follow_cmd_cutoff:
            y_cmd = y_cmd * (torch.abs(y_cmd) >= self.cfg.lin_cmd_cutoff)
        # -- 偏航角速度命令
        yaw_cmd = torch.clip(
            goal_yaw * goal.yaw_ratio,
            min=self.cfg.ranges.ang_vel_yaw[0], max=self.cfg.ranges.ang_vel_yaw[1],
        )
        if goal.follow_cmd_cutoff:
            yaw_cmd = yaw_cmd * (torch.abs(yaw_cmd) >= self.cfg.ang_cmd_cutoff)

        # 只覆盖“跟随目标点”的环境；平地随机命令保持 _resample_command 的结果
        if goal.x_ratio is not None:
            self.vel_command_b[follow_goal, 0] = x_cmd[follow_goal]
        self.vel_command_b[follow_goal, 1] = y_cmd[follow_goal]
        self.vel_command_b[follow_goal, 2] = yaw_cmd[follow_goal]
        # 目标方向偏差过大时停止前进，否则恢复采样的 x 速度
        stop = (torch.abs(goal_yaw) > goal.x_stop_by_yaw_threshold) & follow_goal
        self.vel_command_b[stop, 0] = 0.0
        keep = follow_goal & ~stop
        self.vel_command_b[keep, 0] = self.sampled_x_cmd_buffer[keep]
        # 初始采样 x 为 0（站立命令）则整体置零
        self.vel_command_b[follow_goal & (self.sampled_x_cmd_buffer == 0.0)] = 0.0

        # 倒着走：先把机头转向目标的反方向，朝向足够接近后才输出负 x 速度，
        # 使机器人在世界系仍朝目标点前进。
        reverse_yaw_err = math_utils.wrap_to_pi(goal_yaw + torch.pi)
        aligned = torch.abs(reverse_yaw_err) <= goal.x_stop_by_yaw_threshold
        # 起转方向由每个 episode 采样（+1 左转 / -1 右转）：
        # 未对齐时把就近误差改写成“绕行方向”的大角度误差（可超过 ±π），
        # 保证从任何初始朝向都按指定方向掉头；对齐后换回就近误差做小幅修正。
        turn_sign = parkour_event.reverse_turn_sign
        forced_yaw_err = torch.where(
            turn_sign > 0.0,
            torch.where(reverse_yaw_err < 0.0, reverse_yaw_err + 2.0 * torch.pi, reverse_yaw_err),
            torch.where(reverse_yaw_err > 0.0, reverse_yaw_err - 2.0 * torch.pi, reverse_yaw_err),
        )
        yaw_err_used = torch.where(aligned, reverse_yaw_err, forced_yaw_err)
        reverse_yaw_cmd = torch.clip(
            yaw_err_used * goal.yaw_ratio,
            min=self.cfg.ranges.ang_vel_yaw[0], max=self.cfg.ranges.ang_vel_yaw[1],
        )
        if goal.follow_cmd_cutoff:
            reverse_yaw_cmd = reverse_yaw_cmd * (torch.abs(reverse_yaw_cmd) >= self.cfg.ang_cmd_cutoff)
        self.vel_command_b[is_reverse, 0] = 0.0
        self.vel_command_b[is_reverse, 1] = 0.0
        self.vel_command_b[is_reverse, 2] = reverse_yaw_cmd[is_reverse]
        aligned_mask = is_reverse & aligned
        self.vel_command_b[aligned_mask, 0] = -torch.abs(self.sampled_x_cmd_buffer[aligned_mask])

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_vel_visualizer"):
                # -- goal
                self.goal_vel_visualizer = VisualizationMarkers(self.cfg.goal_vel_visualizer_cfg)
                # -- current
                self.current_vel_visualizer = VisualizationMarkers(self.cfg.current_vel_visualizer_cfg)
            # set their visibility to true
            self.goal_vel_visualizer.set_visibility(True)
            self.current_vel_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_vel_visualizer"):
                self.goal_vel_visualizer.set_visibility(False)
                self.current_vel_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        # get marker location
        # -- base state
        base_pos_w = self.robot.data.root_pos_w.clone()
        base_pos_w[:, 2] += 0.5
        # -- resolve the scales and quaternions
        vel_des_arrow_scale, vel_des_arrow_quat = self._resolve_xy_velocity_to_arrow(self.command[:, :2])
        vel_arrow_scale, vel_arrow_quat = self._resolve_xy_velocity_to_arrow(self.robot.data.root_lin_vel_b[:, :2])
        # display markers
        self.goal_vel_visualizer.visualize(base_pos_w, vel_des_arrow_quat, vel_des_arrow_scale)
        self.current_vel_visualizer.visualize(base_pos_w, vel_arrow_quat, vel_arrow_scale)

    def _resolve_xy_velocity_to_arrow(self, xy_velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # obtain default scale of the marker
        default_scale = self.goal_vel_visualizer.cfg.markers["arrow"].scale
        # arrow-scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(xy_velocity.shape[0], 1)
        arrow_scale[:, 0] *= torch.linalg.norm(xy_velocity, dim=1) * 3.0
        # arrow-direction
        heading_angle = torch.atan2(xy_velocity[:, 1], xy_velocity[:, 0])
        zeros = torch.zeros_like(heading_angle)
        arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, heading_angle)
        # convert everything back from base to world frame
        base_quat_w = self.robot.data.root_quat_w
        arrow_quat = math_utils.quat_mul(base_quat_w, arrow_quat)

        return arrow_scale, arrow_quat

