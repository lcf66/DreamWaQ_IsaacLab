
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
    from .walk_command_cfg import WalkCommandCfg

class UniformWalkCommand(CommandTerm):
    cfg: WalkCommandCfg

    def __init__(self, cfg: WalkCommandCfg, env: ParkourManagerBasedEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.commands = torch.zeros(self.num_envs, 14, device=self.device)

        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_ang"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        """Return a string representation of the command generator."""
        msg = "UniformVelocityCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time: {self.cfg.resampling_time_range}\n"
        msg += f"\tSmall command to zero: {self.cfg.small_commands_to_zero}"
        return msg

    @property
    def command(self) -> torch.Tensor:
        """The desired base velocity command in the base frame. Shape is (num_envs, 3)."""
        return self.commands


    def _update_metrics(self):
        # time for which the command was executed
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt
        # logs data
        self.metrics["error_vel_xy"] += (
            torch.norm(self.commands[:, :2] - self.robot.data.root_lin_vel_b[:, :2], dim=-1) / max_command_step
        )
        self.metrics["error_vel_ang"] += (
            torch.abs(self.commands[:, 2] - self.robot.data.root_ang_vel_b[:, 2]) / max_command_step
        )

    def _resample_command(self, env_ids: Sequence[int]):
        # sample velocity commands
        # r = torch.empty(len(env_ids), device=self.device)
        # -- linear velocity - x direction
        
        random_env_floats = torch.rand(len(env_ids), device=self.device)
        stand_still = env_ids[random_env_floats <= 0.1]
        motion = env_ids[random_env_floats > 0.1]

        self.command[stand_still, 0] = 0
        self.command[stand_still, 1] = 0
        self.command[stand_still, 2] = 0
        self.command[stand_still, 4] = 0
        self.command[stand_still, 5] = 0

        r = torch.empty(len(motion), device=self.device)
        self.command[motion, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
        self.command[motion, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
        self.command[motion, 2] = r.uniform_(*self.cfg.ranges.ang_vel)
        self.command[motion, 4] = r.uniform_(*self.cfg.ranges.gait_frequency)
        #gait_frequency 随速度自适应：速度越快步频越高
        # vel_max = torch.max(torch.abs(self.command[motion, 0:3]), dim=1).values   # 速度命令的绝对值最大值
        # vel_scale = vel_max / self.cfg.ranges.lin_vel_x[1]                         # 归一化到 [0, 1]
        # freq_range = self.cfg.ranges.gait_frequency[1] - self.cfg.ranges.gait_frequency[0]  # 范围 2~4 -> 2
        # self.command[motion, 4] = vel_scale * freq_range + self.cfg.ranges.gait_frequency[0]
        self.command[motion, 5] = r.uniform_(*self.cfg.ranges.footswing_height)

        r = torch.empty(len(env_ids), device=self.device)

        # self.command[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
        # self.command[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
        # self.command[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel)
        # self.command[env_ids, 4] = r.uniform_(*self.cfg.ranges.gait_frequency)
        # self.command[env_ids, 5] = r.uniform_(*self.cfg.ranges.footswing_height)

        self.command[env_ids, 3] = r.uniform_(*self.cfg.ranges.height)
        self.command[env_ids, 6] =r.uniform_(*self.cfg.ranges.roll)
        self.command[env_ids, 7] =r.uniform_(*self.cfg.ranges.pitch)

        # random_env_floats = torch.rand(len(env_ids), device=self.device)
        # height_control = env_ids[random_env_floats <= 0.5]
        # no_height_control = env_ids[random_env_floats > 0.5]

        # r = torch.empty(len(height_control), device=self.device)
        # self.command[height_control, 3] = r.uniform_(*self.cfg.ranges.height)
        # self.command[height_control, 6] =0
        # self.command[height_control, 7] =0

        # r = torch.empty(len(no_height_control), device=self.device)
        # self.command[no_height_control, 3] = 0.35
        # self.command[no_height_control, 6] =r.uniform_(*self.cfg.ranges.roll)
        # self.command[no_height_control, 7] =r.uniform_(*self.cfg.ranges.pitch)

        # self.command[env_ids, 3] =self.command[env_ids, 3]*(torch.norm(self.command[env_ids, 6:8])<0.1)+0.35*(torch.norm(self.command[env_ids, 6:8])>=0.1)
        # self.command[motion, 5]=self.command[motion, 5]*(torch.norm(self.command[motion, 6:8])<0.1)+0.08*(torch.norm(self.command[motion, 6:8])>=0.1)
        # self.command[motion, 2] =self.command[motion, 2]*(torch.norm(self.command[motion, 6:8])<0.15)

        self.command[env_ids, 8] = 0.5 #r.uniform_(*self.cfg.ranges.gait_phase)
        self.command[env_ids, 9] = 0 #r.uniform_(*self.cfg.ranges.gait_offset)
        self.command[env_ids, 10] = 0 #r.uniform_(*self.cfg.ranges.gait_bound)
        self.command[env_ids, 11] = 0.5 #r.uniform_(*self.cfg.ranges.gait_duration)

        # self.command[env_ids, 12] = 0.3 #r.uniform_(*self.cfg.ranges.stance_width)
        # self.command[env_ids, 13] = 0.4 #r.uniform_(*self.cfg.ranges.stance_length)
        self.command[env_ids, 12] = r.uniform_(*self.cfg.ranges.stance_width)
        self.command[env_ids, 13] = r.uniform_(*self.cfg.ranges.stance_length)

        # update standing envs
        if self.cfg.small_commands_to_zero:
            self.command[motion, :2] *= torch.abs(self.command[motion, 0:2]) > self.cfg.clips.lin_vel_clip
            # self.command[motion, :2] += (torch.abs(self.command[motion, 0:2]) < self.cfg.clips.lin_vel_clip)*self.cfg.clips.lin_vel_clip

            # self.command[motion, 2] *= torch.abs(self.command[motion, 2]) > self.cfg.clips.ang_vel_clip
            # self.command[motion, 2] += (torch.abs(self.command[motion, 2]) < self.cfg.clips.ang_vel_clip)*self.cfg.clips.ang_vel_clip

            # self.command[env_ids, 6] *= torch.abs(self.command[env_ids, 6]) > self.cfg.clips.roll_clip
            # self.command[env_ids, 7] *= torch.abs(self.command[env_ids, 7]) > self.cfg.clips.pitch_clip
            
    def _update_command(self):
        pass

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

