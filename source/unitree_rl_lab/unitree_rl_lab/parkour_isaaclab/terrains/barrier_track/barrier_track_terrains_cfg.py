"""BarrierTrack 单障碍赛道地形配置（默认值来自原版 Go2FieldCfg.BarrierTrack_kwargs）。"""

from __future__ import annotations

from isaaclab.utils import configclass

from ..extreme_parkour.extreme_parkour_terrains_cfg import ExtremeParkourRoughTerrainCfg
from . import barrier_track_terrains


@configclass
class BarrierTrackRoughTerrainCfg(ExtremeParkourRoughTerrainCfg):
    """赛道地形基类：x 方向 2 个 block（起点块 + 障碍块），y 方向一个 track 宽度。"""

    # 赛道尺寸，需满足 size == (2 * track_block_length, track_width)
    size: tuple[float, float] = (4.8, 3.2)
    track_block_length: float = 2.4
    track_width: float = 3.2
    # 墙厚 / 墙高（tuple 表示每次随机采样；墙高可以为负，表示向下挖）
    wall_thickness: tuple[float, float] = (0.01, 0.6)
    wall_height: tuple[float, float] = (-0.5, 2.0)
    apply_roughness: bool = True
    noise_range: tuple[float, float] = (0.02, 0.06)
    noise_step: float = 0.005
    downsampled_scale: float | None = None
    # 原版 add_perlin_noise 本次未实现，仅保留字段
    add_perlin_noise: bool = False

    def __post_init__(self):
        # 赛道尺寸固定为 x 方向 2 个 block（起点块 + 障碍块）、y 方向一个 track 宽度
        self.size = (2.0 * self.track_block_length, self.track_width)


@configclass
class BarrierTrackJumpTerrainCfg(BarrierTrackRoughTerrainCfg):
    function = barrier_track_terrains.barrier_jump_terrain
    height: tuple[float, float] = (0.05, 0.5)
    depth: tuple[float, float] = (0.1, 0.3)


@configclass
class BarrierTrackLeapTerrainCfg(BarrierTrackRoughTerrainCfg):
    function = barrier_track_terrains.barrier_leap_terrain
    length: tuple[float, float] = (0.05, 0.8)
    depth: tuple[float, float] = (0.5, 0.8)
    # 期望的腾跃高度，原版仅用于 oracle 计算，几何不使用
    height: float = 0.2


@configclass
class BarrierTrackHurdleTerrainCfg(BarrierTrackRoughTerrainCfg):
    function = barrier_track_terrains.barrier_hurdle_terrain
    height: tuple[float, float] = (0.05, 0.5)
    depth: tuple[float, float] = (0.2, 0.5)
    curved_top_rate: float = 0.1


@configclass
class BarrierTrackDownTerrainCfg(BarrierTrackRoughTerrainCfg):
    function = barrier_track_terrains.barrier_down_terrain
    height: tuple[float, float] = (0.1, 0.6)
    depth: tuple[float, float] = (0.3, 0.5)


@configclass
class BarrierTrackTiltedRampTerrainCfg(BarrierTrackRoughTerrainCfg):
    function = barrier_track_terrains.barrier_tilted_ramp_terrain
    tilt_angle: tuple[float, float] = (0.15, 0.5)
    switch_spacing: float = 0.0
    overlap_size: float = 0.1
    depth: float = 0.2
    length: float = 0.0


@configclass
class BarrierTrackSlopeTerrainCfg(BarrierTrackRoughTerrainCfg):
    function = barrier_track_terrains.barrier_slope_terrain
    slope_angle: tuple[float, float] = (0.2, 0.5)
    face_angle: tuple[float, float] = (-0.2, 0.2)
    length: tuple[float, float] = (1.2, 2.0)
    no_perlin_rate: float = 0.2
    length_curriculum: bool = True


@configclass
class BarrierTrackStairsUpTerrainCfg(BarrierTrackRoughTerrainCfg):
    function = barrier_track_terrains.barrier_stairsup_terrain
    height: tuple[float, float] = (0.1, 0.3)
    length: tuple[float, float] = (0.3, 0.5)
    num_steps: tuple[int, int] = (3, 19)
    residual_distance: float = 0.05
    num_steps_curriculum: bool = True
    length_curriculum: bool = False


@configclass
class BarrierTrackStairsDownTerrainCfg(BarrierTrackRoughTerrainCfg):
    function = barrier_track_terrains.barrier_stairsdown_terrain
    height: tuple[float, float] = (0.1, 0.3)
    length: tuple[float, float] = (0.3, 0.5)
    num_steps: tuple[int, int] = (3, 19)
    residual_distance: float = 0.05
    num_steps_curriculum: bool = True
    length_curriculum: bool = False


@configclass
class BarrierTrackDiscreteRectTerrainCfg(BarrierTrackRoughTerrainCfg):
    function = barrier_track_terrains.barrier_discrete_rect_terrain
    max_height: tuple[float, float] = (0.05, 0.2)
    max_size: float = 0.6
    min_size: float = 0.2
    num_rects: int = 10


@configclass
class BarrierTrackWaveTerrainCfg(BarrierTrackRoughTerrainCfg):
    function = barrier_track_terrains.barrier_wave_terrain
    amplitude: tuple[float, float] = (0.1, 0.15)
    frequency: tuple[float, float] = (0.6, 1.0)  # [1/m]
