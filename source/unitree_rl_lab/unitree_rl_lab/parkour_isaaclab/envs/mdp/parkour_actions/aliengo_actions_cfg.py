from dataclasses import MISSING

from isaaclab.controllers import DifferentialIKControllerCfg, OperationalSpaceControllerCfg
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from .aliengo_joint_actions import AliengoDelayedJointPositionAction

@configclass
class AliengoDelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type[ActionTerm] = AliengoDelayedJointPositionAction
    delay_update_global_steps: int  =  24 * 8000
    history_length: int = 30
    action_delay_steps: list[int]| int = [1, 1]
    use_delay: bool = False 

    dof_error_names = ["FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint"]
    soft_dof_vel_limit = 0.9
    soft_dof_pos_limit = 0.9
    soft_torque_limit = 0.9
