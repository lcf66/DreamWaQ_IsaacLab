
from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import omni.log
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.assets import Articulation

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from .aliengo_actions_cfg import AliengoDelayedJointPositionActionCfg

class AliengoDelayedJointPositionAction(JointPositionAction):
    """Joint action term that applies the processed actions to the articulation's joints as position commands."""

    cfg: AliengoDelayedJointPositionActionCfg
    """The configuration of the action term."""

    def __init__(self, cfg: AliengoDelayedJointPositionActionCfg, env: ManagerBasedEnv):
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

        self.asset: Articulation = env.scene[cfg.params["asset_cfg"].name]

        import pdb; pdb.set_trace()

        self.last_dof_vel = torch.zeros(env.num_envs, self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        # 初始化子步骤缓冲区，用于记录每个控制子步骤的详细数据
        self.substep_torques = torch.zeros(env.num_envs, env.cfg.decimation, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.substep_dof_vel = torch.zeros(env.num_envs, env.cfg.decimation, self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        self.substep_exceed_dof_pos_limits = torch.zeros(env.num_envs, env.cfg.decimation, self.num_dof, dtype=torch.bool, device=self.device, requires_grad=False)
        self.substep_exceed_dof_pos_limit_abs = torch.zeros(env.num_envs, env.cfg.decimation, self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        
        self.max_power_per_timestep = torch.zeros(env.num_envs, dtype= torch.float32, device= self.device)

        self.dof_error_named_indices = torch.tensor(
                [self.asset.find_bodies(name) for name in self.cfg.dof_error_names],
                dtype=torch.long,
                device=self.device,
                requires_grad=False,
            )

    def apply_actions(self):
        # set position targets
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

        

        # clip actions

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._raw_actions[env_ids] = 0.0
        self._action_history_buf[env_ids, :, :] = 0.

        self.last_dof_vel[env_ids] = 0.# 重置上一时刻的关节速度

    def pre_decimation_step(self, dec_i):
        """ 在每个解算子步骤之前调用，记录上一子步骤的关节速度。 """
        self.last_dof_vel[:] = self.asset.data.joint_vel
    
    def post_decimation_step(self, dec_i):
        """ 在每个解算子步骤之后调用，记录该子步骤的力矩、速度等信息。 """
        import pdb; pdb.set_trace()
        self.substep_torques[:, dec_i, :] = self.asset.data.applied_torque
        self.substep_dof_vel[:, dec_i, :] = self.asset.data.joint_vel
        # 记录关节位置是否超出限制
        self.substep_exceed_dof_pos_limits[:, dec_i, :] = (self.asset.data.joint_pos < self.asset.data.joint_limits[:,:, 0]) | (self.asset.data.joint_pos > self.asset.data.joint_limits[:,:, 1])
        # 记录关节位置超出限制的绝对值
        self.substep_exceed_dof_pos_limit_abs[:, dec_i, :] = torch.clip(torch.maximum(
            self.asset.data.joint_limits[:,:, 0] - self.asset.data.joint_pos,
            self.asset.data.joint_pos - self.asset.data.joint_limits[:,:, 1],
        ), min= 0) # make sure the value is non-negative # 确保值为非负

    @property
    def action_history_buf(self):
        return self._action_history_buf
