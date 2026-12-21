"""BarrierTrack 赛道地形的整体配置（对齐原版 Go2FieldCfg / AliengoFieldCfg 的 terrain 段）。

原版 ``BarrierTrack_kwargs``：``num_rows=10``、``num_cols=40``、``max_init_terrain_level=2``、
``curriculum=True``、``track_width=3.2``、``track_block_length=2.4``、``n_obstacles_per_track=1``，
10 类障碍按列均匀分配（每类 10%）。
"""

from unitree_rl_lab.parkour_isaaclab.terrains.parkour_terrain_generator_cfg import ParkourTerrainGeneratorCfg

from ..barrier_track_terrains_cfg import (
    BarrierTrackDiscreteRectTerrainCfg,
    BarrierTrackDownTerrainCfg,
    BarrierTrackHurdleTerrainCfg,
    BarrierTrackJumpTerrainCfg,
    BarrierTrackLeapTerrainCfg,
    BarrierTrackSlopeTerrainCfg,
    BarrierTrackStairsDownTerrainCfg,
    BarrierTrackStairsUpTerrainCfg,
    BarrierTrackTiltedRampTerrainCfg,
    BarrierTrackWaveTerrainCfg,
)

# 每个格子 = 2 个 block（起点块 + 1 个障碍块），x 方向 4.8 m、y 方向 3.2 m
BARRIER_TRACK_TERRAINS_CFG = ParkourTerrainGeneratorCfg(
    size=(4.8, 3.2),
    border_width=5.0,
    num_rows=10,
    num_cols=40,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=1.5,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    curriculum=True,
    # 每格只有起点块和障碍块两个目标点
    num_goals=2,
    sub_terrains={
        "jump": BarrierTrackJumpTerrainCfg(proportion=0.1),
        "leap": BarrierTrackLeapTerrainCfg(proportion=0.1),
        "hurdle": BarrierTrackHurdleTerrainCfg(proportion=0.1),
        "down": BarrierTrackDownTerrainCfg(proportion=0.1),
        "tilted_ramp": BarrierTrackTiltedRampTerrainCfg(proportion=0.1),
        "slope": BarrierTrackSlopeTerrainCfg(proportion=0.1),
        "stairsup": BarrierTrackStairsUpTerrainCfg(proportion=0.1),
        "stairsdown": BarrierTrackStairsDownTerrainCfg(proportion=0.1),
        "discrete_rect": BarrierTrackDiscreteRectTerrainCfg(proportion=0.1),
        "wave": BarrierTrackWaveTerrainCfg(proportion=0.1),
    },
)
