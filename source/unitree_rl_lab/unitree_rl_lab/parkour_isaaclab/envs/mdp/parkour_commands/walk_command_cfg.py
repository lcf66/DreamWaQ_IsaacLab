from isaaclab.managers import CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, FRAME_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.utils import configclass

import math
from dataclasses import MISSING
from .uniform_walk_command import UniformWalkCommand

@configclass
class WalkCommandCfg(CommandTermCfg):
    class_type: type = UniformWalkCommand
    asset_name: str = MISSING
    small_commands_to_zero: bool = True 

    @configclass
    class Ranges:
        lin_vel_x: tuple[float, float] = MISSING
        lin_vel_y: tuple[float, float] = MISSING
        ang_vel: tuple[float, float] | None = MISSING
        height: tuple[float, float] | None = MISSING

        gait_frequency: tuple[float, float] | None = MISSING
        footswing_height: tuple[float, float] | None = MISSING
        roll: tuple[float, float] | None = MISSING
        pitch: tuple[float, float] | None = MISSING

        gait_phase: tuple[float, float] | None = MISSING
        gait_offset: tuple[float, float] | None = MISSING
        gait_bound: tuple[float, float] | None = MISSING
        gait_duration: tuple[float, float] | None = MISSING

        stance_width: tuple[float, float] | None = MISSING
        stance_length: tuple[float, float] | None = MISSING

    @configclass
    class Limit_ranges:
        lin_vel_x: tuple[float, float] = MISSING
        lin_vel_y: tuple[float, float] = MISSING
        ang_vel: tuple[float, float] | None = MISSING
        height: tuple[float, float] | None = MISSING

        gait_frequency: tuple[float, float] | None = MISSING
        footswing_height: tuple[float, float] | None = MISSING
        roll: tuple[float, float] | None = MISSING
        pitch: tuple[float, float] | None = MISSING

        gait_phase: tuple[float, float] | None = MISSING
        gait_offset: tuple[float, float] | None = MISSING
        gait_bound: tuple[float, float] | None = MISSING
        gait_duration: tuple[float, float] | None = MISSING

        stance_width: tuple[float, float] | None = MISSING
        stance_length: tuple[float, float] | None = MISSING

    @configclass 
    class Clips:
        lin_vel_clip: float = MISSING 
        ang_vel_clip: float = MISSING 
        roll_clip: float = MISSING
        pitch_clip: float = MISSING

    ranges: Ranges = MISSING
    limit_ranges: Limit_ranges = MISSING
    clips: Clips = MISSING

    current_vel_visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/velocity_current"
    )
    current_vel_visualizer_cfg.markers["arrow"].scale = (0.5, 0.5, 0.5)