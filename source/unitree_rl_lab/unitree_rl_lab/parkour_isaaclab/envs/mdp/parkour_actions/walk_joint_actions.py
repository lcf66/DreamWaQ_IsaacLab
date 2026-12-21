
from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import omni.log
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from .walk_actions_cfg import WalkDelayedJointPositionActionCfg

class WalkDelayedJointPositionAction(JointPositionAction):
    """Joint action term that applies the processed actions to the articulation's joints as position commands."""

    cfg: WalkDelayedJointPositionActionCfg
    """The configuration of the action term."""

    def __init__(self, cfg: WalkDelayedJointPositionActionCfg, env: ManagerBasedEnv):
        # initialize the action term
        super().__init__(cfg, env)
        # use default joint positions as offset
        if cfg.use_default_offset:
            self._offset = self._asset.data.default_joint_pos[:, self._joint_ids].clone()
        # import pdb; pdb.set_trace()
        self._action_history_buf = torch.zeros(self.num_envs, cfg.history_length, self._num_joints, device=self.device, dtype=torch.float)
        self._delay_update_global_steps = cfg.delay_update_global_steps
        self._action_delay_steps = cfg.action_delay_steps
        self._use_delay = cfg.use_delay
        self.env = env 

        self.simulation_time = env.step_dt

        # import pdb; pdb.set_trace()

        self.gait_indices = torch.zeros(env.num_envs, dtype=torch.float, device=env.device,requires_grad=False)
        self.clock_inputs = torch.zeros(env.num_envs, 4, dtype=torch.float, device=env.device,requires_grad=False)
        self.foot_indices= torch.zeros(env.num_envs, 4, dtype=torch.float, device=env.device,requires_grad=False)
        self.desired_contact_states = torch.zeros(env.num_envs, 4, dtype=torch.float, device=env.device,requires_grad=False, )

        self.joint_pos_target = torch.zeros(env.num_envs, 12, dtype=torch.float,device=env.device,requires_grad=False)+self._offset
        self.last_joint_pos_target = torch.zeros(env.num_envs, 12, dtype=torch.float, device=env.device,requires_grad=False)+self._offset
        self.last_last_joint_pos_target = torch.zeros(self.num_envs, 12, dtype=torch.float,device=self.device,requires_grad=False)+self._offset

    def apply_actions(self):
        # set position targets
        #self._asset.body_names
        #['base', 'FL_hip', 'FR_hip', 'RL_hip', 'RR_hip', 'FL_thigh', 'FR_thigh', 'RL_thigh', 'RR_thigh', 'FL_calf', 'FR_calf', 'RL_calf', 'RR_calf', 'FL_foot', 'FR_foot', 'RL_foot', 'RR_foot']
        # import pdb; pdb.set_trace()
        self._asset.set_joint_position_target(self.processed_actions, joint_ids=self._joint_ids)

    def process_actions(self, actions: torch.Tensor):
        
        # store the raw actions
        if self.env.common_step_counter % self._delay_update_global_steps == 0:
            if len(self._action_delay_steps) != 0:
                self.delay = torch.tensor(self._action_delay_steps.pop(0), device=self.device, dtype=torch.float)
        self._action_history_buf = torch.cat([self._action_history_buf[:, 1:].clone(), actions[:, None, :].clone()], dim=1)
        indices = -1 - self.delay 
        if self._use_delay:
            self._raw_actions[:] = self._action_history_buf[:, indices.long()]
        else:
            self._raw_actions[:] = actions
        # apply the affine transformations

        if self.cfg.clip is not None:
            self._raw_actions = torch.clamp(
                self._raw_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
            )
        self._processed_actions = self._raw_actions * self._scale + self._offset

        
        self.last_last_joint_pos_target[:] = self.last_joint_pos_target[:]
        self.last_joint_pos_target[:] = self.joint_pos_target[:]
        self.joint_pos_target = self._processed_actions

        # clip actions

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._raw_actions[env_ids] = 0.0
        self._action_history_buf[env_ids, :, :] = 0.

        self.gait_indices[env_ids] = 0.
        self.clock_inputs [env_ids, :] = 0.
        self.foot_indices[env_ids, :] = 0.
        self.desired_contact_states[env_ids, :] = 0.
        
        self.joint_pos_target [env_ids, :] = 0
        self.last_joint_pos_target [env_ids, :] = 0
        self.last_last_joint_pos_target[env_ids, :] = 0

    def _step_contact_targets(self):

        commands = self.env.command_manager.get_command('base_velocity')
        frequencies=commands[:, 4] # 步态频率，从命令中获取
        phases = commands[:, 8] # 相位偏移
        offsets = commands[:, 9]# 脚部偏移
        bounds = commands[:, 10]# 支撑/摆动相边界
        durations = commands[:, 11]# 支撑相持续时间比例

        # frequencies=3
        # phases = 0.5 # 相位偏移
        # offsets = 0# 脚部偏移
        # bounds = 0# 支撑/摆动相边界
        # durations = 0.5# 支撑相持续时间比例

        # import pdb; pdb.set_trace()
        self.gait_indices = torch.remainder(self.gait_indices + self.simulation_time * frequencies, 1.0)# 更新全局步态相位 # 归一化到[0,1)范围

        
        foot_indices = [self.gait_indices + phases + offsets + bounds,
                        self.gait_indices + offsets,
                        self.gait_indices + bounds,
                        self.gait_indices + phases]
                
        #为四只脚(FL, FR, RL, RR)计算不同的运动索引，通过相位偏移实现交替步态。

        self.foot_indices = torch.remainder(torch.cat([foot_indices[i].unsqueeze(1) for i in range(4)], dim=1), 1.0)

        for idxs in foot_indices:
            stance_idxs = torch.remainder(idxs, 1) < durations # 支撑相区域
            swing_idxs = torch.remainder(idxs, 1) > durations # 摆动相区域

            # 支撑相：映射到[0, 0.5]区间
            idxs[stance_idxs] = torch.remainder(idxs[stance_idxs], 1) * (0.5 / durations[stance_idxs])
            # 摆动相：映射到[0.5, 1]区间
            idxs[swing_idxs] = 0.5 + (torch.remainder(idxs[swing_idxs], 1) - durations[swing_idxs]) * (
                        0.5 / (1 - durations[swing_idxs]))
            
        # for idxs in foot_indices:
        #     stance_idxs = torch.remainder(idxs, 1) < durations # 支撑相区域
        #     swing_idxs = torch.remainder(idxs, 1) > durations # 摆动相区域

        #     # 支撑相：映射到[0, 0.5]区间
        #     idxs[stance_idxs] = torch.remainder(idxs[stance_idxs], 1) * (0.5 / durations)
        #     # 摆动相：映射到[0.5, 1]区间
        #     idxs[swing_idxs] = 0.5 + (torch.remainder(idxs[swing_idxs], 1) - durations) * (
        #                 0.5 / (1 - durations))
                
        # 基础时钟信号 (正弦波)
        self.clock_inputs[:, 0] = torch.sin(2 * torch.pi * foot_indices[0])
        self.clock_inputs[:, 1] = torch.sin(2 * torch.pi * foot_indices[1])
        self.clock_inputs[:, 2] = torch.sin(2 * torch.pi * foot_indices[2])
        self.clock_inputs[:, 3] = torch.sin(2 * torch.pi * foot_indices[3])

        """使用冯·米塞斯分布平滑计算期望接触状态
        通过正态分布CDF在步态周期相位上创建平滑过渡，避免接触状态的突变
        Args:
            foot_indices: 足端相位索引，形状为(4,)的张量，每个元素在[0,1]区间
        """
        # 1. 获取冯·米塞斯分布参数（控制平滑程度）
        kappa = 0.07 # 使用冯·米塞斯分布生成平滑过渡
        # 2. 创建标准正态分布CDF用于平滑过渡
        smoothing_cdf_start = torch.distributions.normal.Normal(0,kappa).cdf  # (x) + torch.distributions.normal.Normal(1, kappa).cdf(x)) / 2
        
        # 3. 初始化四个足端的平滑乘子
        smoothing_multipliers = []
        
        # 4. 为每个足端计算平滑过渡因子
        for foot_idx in range(4):
            # 获取当前足端的相位（取模确保在[0,1)区间）
            phase = torch.remainder(foot_indices[foot_idx], 1.0)
            
            # 计算平滑乘子：使用两个CDF分量叠加创建平滑的钟形曲线
            smoothing_multiplier = (
                # 第一分量：主周期内的平滑
                smoothing_cdf_start(phase) * (1 - smoothing_cdf_start(phase - 0.5)) +
                # 第二分量：跨周期边界的平滑（处理相位环绕）
                smoothing_cdf_start(phase - 1) * (1 - smoothing_cdf_start(phase - 0.5 - 1))
            )
            smoothing_multipliers.append(smoothing_multiplier)
        
        # 5. 将平滑后的接触状态赋值到对应足端
        self.desired_contact_states[:, 0] = smoothing_multipliers[0]  # 左前足
        self.desired_contact_states[:, 1] = smoothing_multipliers[1]  # 右前足  
        self.desired_contact_states[:, 2] = smoothing_multipliers[2]  # 左后足
        self.desired_contact_states[:, 3] = smoothing_multipliers[3]  # 右后足

        # self.desired_footswing_height = self.commands[:, 9] # 从命令读取摆动高度

    @property
    def action_history_buf(self):
        return self._action_history_buf
