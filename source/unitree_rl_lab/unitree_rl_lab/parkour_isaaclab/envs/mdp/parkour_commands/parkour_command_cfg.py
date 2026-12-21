from isaaclab.managers import CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, FRAME_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.utils import configclass

import math
from dataclasses import MISSING
from .uniform_parkour_command import UniformParkourCommand

@configclass
class ParkourCommandCfg(CommandTermCfg):
    class_type: type = UniformParkourCommand
    asset_name: str = MISSING

    # -- heading 模式（parkour_pro 原始行为）
    heading_control_stiffness: float = 1.0
    small_commands_to_zero: bool = True 

    # -- goal-based 模式（对齐 /home/lcf/parkour 的 legged_robot_field）
    is_goal_based: bool = False
    goal_term_name: str = "base_parkour"
    lin_cmd_cutoff: float = 0.2
    ang_cmd_cutoff: float = 0.2
    # 非“随机命令地形”的前进速度范围（楼梯等地形；反向地形的负向速度由该值取负得到）
    forward_lin_vel_x: tuple[float, float] = (0.3, 0.8)

    @configclass
    class Ranges:
        lin_vel_x: tuple[float, float] = MISSING
        lin_vel_y: tuple[float, float] | None = None
        ang_vel_yaw: tuple[float, float] | None = None
        heading: tuple[float, float] | None = None

    @configclass 
    class Clips:
        lin_vel_clip: float = 0.1 
        ang_vel_clip: float = 0.1 

    @configclass
    class GoalBasedCfg:
        # 目标点比例系数：None 表示沿用采样的 x 速度
        x_ratio: float | None = None
        y_ratio: float = 1.2
        yaw_ratio: float = 1.0
        # 小于截止值的命令置零
        follow_cmd_cutoff: bool = True
        # 目标方向与机头夹角超过该阈值时停止 x 方向移动
        x_stop_by_yaw_threshold: float = 1.0

    ranges: Ranges = MISSING
    clips: Clips = Clips()
    goal_based: GoalBasedCfg = GoalBasedCfg()

    goal_vel_visualizer_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_goal"
    )

    current_vel_visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_current"
    )
    goal_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
    current_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)

@configclass
class AliengoCommandCfg(CommandTermCfg):
    class_type: type = UniformParkourCommand
    asset_name: str = MISSING
    heading_control_stiffness: float = 1.0
    small_commands_to_zero: bool = True 

    @configclass
    class Ranges:
        lin_vel_x: tuple[float, float] = MISSING
        lin_vel_y: tuple[float, float] = MISSING
        ang_vel: tuple[float, float] | None = MISSING

    @configclass 
    class Clips:
        lin_vel_clip: float = MISSING 
        ang_vel_clip: float = MISSING 

    ranges: Ranges = MISSING
    clips: Clips = MISSING

    goal_vel_visualizer_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_goal"
    )

    current_vel_visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_current"
    )
    goal_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)
    current_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)