from dataclasses import MISSING

from isaaclab.controllers import DifferentialIKControllerCfg, OperationalSpaceControllerCfg
from isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from .walk_joint_actions import WalkDelayedJointPositionAction

@configclass
class WalkDelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type[ActionTerm] = WalkDelayedJointPositionAction
    delay_update_global_steps: int  =  24 * 8000
    history_length: int = 30
    action_delay_steps: list[int]| int = [1, 1]
    use_delay: bool = False 
