import math
from dataclasses import MISSING

from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils import configclass

import isaaclab.sim as sim_utils

from unitree_rl_lab.parkour_isaaclab.managers import ParkourTermCfg
from .parkour_event import ParkourEvent

CURRENT_GOAL_MARKER_CFG = VisualizationMarkersCfg(
    markers = {
        'frame': sim_utils.SphereCfg(            
            radius=0.15,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
        ),
    }
)

FUTURE_GOAL_MARKER_CFG = VisualizationMarkersCfg(
    markers = {
        'frame': sim_utils.SphereCfg(            
            radius=0.15,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
        ),
    }
)

CURRENT_ARROW_MARKER_CFG = VisualizationMarkersCfg(
    markers = {
        'frame': sim_utils.SphereCfg(            
            radius=0.05,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
        ),
    }
)

FUTURE_ARROWS_MARKER_CFG = VisualizationMarkersCfg(
    markers = {
        'frame': sim_utils.SphereCfg(            
            radius=0.05,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
        ),
    }
)

@configclass
class ParkourEventsCfg(ParkourTermCfg):
    
    class_type: type = ParkourEvent

    asset_name: str = MISSING

    num_future_goal_obs: int = 2
    
    arrow_num: int = 8  

    reach_goal_delay: float = 0.1
    next_goal_threshold: float = 0.2
    # 是否在重采样时按前进距离升降地形等级（rough 阶段关闭）
    update_terrain_levels: bool = True
    # 地形升降级参考的单个障碍块长度，需与 BarrierTrack 的 track_block_length 一致
    # （对齐原版 legged_robot_field：前进 > 1.5 块长升级，< 1 块长且仍有速度指令降级）
    curriculum_block_length: float = 2.4
    # 摔倒（非超时终止）时不升级地形
    no_moveup_when_fall: bool = True
    # 地形课程升级模式：
    #   "legged_gym" —— 原版 legged_gym：前进 > 半块地形升级，
    #                   前进 < ||cmd_xy|| * episode_length_s * 0.5 降级
    #   "block"      —— BarrierTrack：按障碍块前进距离判断（前进 >1.5 块长升级，<1 块长且仍有速度指令降级）
    #   "command"    —— extreme-parkour：按 cmd_vx * episode_length_s 判断（>0.8 倍升级，<0.4 倍降级）
    curriculum_mode: str = "block"
    # 地形相关的命令模式（按地形名匹配，名字为地形生成器 sub_terrains 的 key）：
    #   random_terrain_names  —— 该地形使用随机速度命令，不跟随目标点
    #   reverse_terrain_names —— 该地形每个 episode 按 reverse_prob 概率决定正向/反向（倒着）爬
    random_terrain_names: tuple[str, ...] = ()
    reverse_terrain_names: tuple[str, ...] = ()
    reverse_prob: float = 0.5
    # 反向（倒着走）回合开始时掉头的方向概率：左转（逆时针）概率，其余为右转
    reverse_left_turn_prob: float = 0.5

    future_goal_poses_visualizer_cfg: VisualizationMarkersCfg \
        = FUTURE_GOAL_MARKER_CFG.replace(prim_path="/Visuals/Command/future_goal_poses")

    current_goal_pose_visualizer_cfg: VisualizationMarkersCfg \
        = CURRENT_GOAL_MARKER_CFG.replace(prim_path="/Visuals/Command/current_goal_pose")

    future_goal_poses_visualizer_cfg.markers["frame"].scale = (1.1, 1.1, 1.1)
    current_goal_pose_visualizer_cfg.markers["frame"].scale = (1.1, 1.1, 1.1)

    future_arrow_visualizer_cfg: VisualizationMarkersCfg \
        = FUTURE_ARROWS_MARKER_CFG.replace(prim_path="/Visuals/Command/future_arrow")

    current_arrow_visualizer_cfg: VisualizationMarkersCfg \
        = CURRENT_ARROW_MARKER_CFG.replace(prim_path="/Visuals/Command/current_arrow")

    future_arrow_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
    current_arrow_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)