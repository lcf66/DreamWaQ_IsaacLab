"""DreamWaQ (ICRA 2023) 混合地形：严格照搬 legged_gym ``terrain.py::make_terrain``。

参考 ``/home/lcf/workspace/DreamWaQ/legged_gym/legged_gym/utils/terrain.py``：

* 沿列方向按比例分配 6 类子地形，列内难度随行号从 0 线性升到 0.9；
* 类型与比例：``smooth_slope_down 0.05 / smooth_slope_up 0.05 / rough_slope 0.1 /
  stairs_down 0.35 / stairs_up 0.35 / discrete 0.1``；
* ``smooth_slope_*`` 为无噪声金字塔斜坡（下坡斜率为负）；
* ``rough_slope`` 为上行金字塔斜坡 + ±5cm 均匀噪声（step 0.005m，下采样 0.2m）；
* ``stairs_*`` 为同心方环台阶（单级 0.05+0.18*d，踏面宽 0.31m，中心平台 3m）；
* ``discrete`` 为 20 个随机离散方块（高 0.05+0.2*d，矩形 1~2m，中心平台 3m）。

地形函数复用 ``tasks/dreamwaq_pp/dreamwaq_std_terrains.py`` 中的高度场生成器，
并直接套 ``parkour_field_to_mesh``（不再调用 ``padding_height_field_raw``）。
"""

from __future__ import annotations

import numpy as np

from isaaclab.utils import configclass

from unitree_rl_lab.parkour_isaaclab.terrains.extreme_parkour.extreme_parkour_terrains_cfg import (
    ExtremeParkourRoughTerrainCfg,
)
from unitree_rl_lab.parkour_isaaclab.terrains.parkour_terrain_generator_cfg import (
    ParkourTerrainGeneratorCfg,
)
from unitree_rl_lab.parkour_isaaclab.terrains.utils import parkour_field_to_mesh

from ..dreamwaq_pp.dreamwaq_std_terrains import (
    _discrete_obstacles_height_field,
    _goal_heights_from_field,
    _line_goals,
    _pyramid_slope_height_field,
    _pyramid_stairs_height_field,
    _random_uniform_noise,
)


@parkour_field_to_mesh
def smooth_slope_down_terrain(
    difficulty: float,
    cfg: ExtremeParkourRoughTerrainCfg,
    num_goals: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """下行平滑斜坡（中心低、四周高，无噪声）。"""
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    height_field_raw = _pyramid_slope_height_field(difficulty, cfg, inverted=True)
    goals = _line_goals(width_pixels, length_pixels, num_goals)
    goal_heights = _goal_heights_from_field(height_field_raw, goals)
    return height_field_raw, goals * cfg.horizontal_scale, goal_heights * cfg.vertical_scale


@parkour_field_to_mesh
def smooth_slope_up_terrain(
    difficulty: float,
    cfg: ExtremeParkourRoughTerrainCfg,
    num_goals: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """上行平滑斜坡（中心高、四周低，无噪声）。"""
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    height_field_raw = _pyramid_slope_height_field(difficulty, cfg, inverted=False)
    goals = _line_goals(width_pixels, length_pixels, num_goals)
    goal_heights = _goal_heights_from_field(height_field_raw, goals)
    return height_field_raw, goals * cfg.horizontal_scale, goal_heights * cfg.vertical_scale


@parkour_field_to_mesh
def rough_slope_terrain(
    difficulty: float,
    cfg: ExtremeParkourRoughTerrainCfg,
    num_goals: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """上行金字塔斜坡 + ±5cm 随机均匀噪声。"""
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    height_field_raw = _pyramid_slope_height_field(difficulty, cfg, inverted=False)
    height_field_raw = _random_uniform_noise(
        height_field_raw,
        cfg,
        cfg.noise_min,
        cfg.noise_max,
        cfg.noise_step,
        cfg.noise_downsampled_scale,
    )
    goals = _line_goals(width_pixels, length_pixels, num_goals)
    goal_heights = _goal_heights_from_field(height_field_raw, goals)
    return height_field_raw, goals * cfg.horizontal_scale, goal_heights * cfg.vertical_scale


def _add_stair_roughness(
    height_field_raw: np.ndarray,
    difficulty: float,
    cfg: ExtremeParkourRoughTerrainCfg,
) -> np.ndarray:
    """按 parkour 楼梯做法叠加随机均匀噪声，幅度随难度从下限线性升到上限。

    ``stair_noise_range`` 为 None 时不加噪声；中心平台整块保持原始高度，
    避免噪声把出生面变成斜坡（对应 barrier_track 里对墙顶的还原处理）。
    """
    noise_range = getattr(cfg, "stair_noise_range", None)
    if noise_range is None:
        return height_field_raw
    amp = noise_range[0] + difficulty * (noise_range[1] - noise_range[0])
    downsampled_scale = cfg.downsampled_scale
    if downsampled_scale is None:
        downsampled_scale = cfg.horizontal_scale
    base = height_field_raw
    noisy = _random_uniform_noise(
        height_field_raw, cfg, -amp, amp, cfg.noise_step, downsampled_scale
    )
    # 双三次插值会在下采样网格之间轻微过冲，这里裁剪回 ±amp，保证噪声幅度可控
    amp_px = int(round(amp / cfg.vertical_scale))
    noisy = np.clip(noisy, base - amp_px, base + amp_px)
    center = (noisy.shape[0] // 2, noisy.shape[1] // 2)
    platform_mask = base == base[center]
    noisy[platform_mask] = base[platform_mask]
    return noisy


@parkour_field_to_mesh
def stairs_down_terrain(
    difficulty: float,
    cfg: ExtremeParkourRoughTerrainCfg,
    num_goals: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """下行同心方环台阶（中心低）。"""
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    height_field_raw = _pyramid_stairs_height_field(difficulty, cfg, inverted=True)
    height_field_raw = _add_stair_roughness(height_field_raw, difficulty, cfg)
    goals = _line_goals(width_pixels, length_pixels, num_goals)
    goal_heights = _goal_heights_from_field(height_field_raw, goals)
    return height_field_raw, goals * cfg.horizontal_scale, goal_heights * cfg.vertical_scale


@parkour_field_to_mesh
def stairs_up_terrain(
    difficulty: float,
    cfg: ExtremeParkourRoughTerrainCfg,
    num_goals: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """上行同心方环台阶（中心高）。"""
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    height_field_raw = _pyramid_stairs_height_field(difficulty, cfg, inverted=False)
    height_field_raw = _add_stair_roughness(height_field_raw, difficulty, cfg)
    goals = _line_goals(width_pixels, length_pixels, num_goals)
    goal_heights = _goal_heights_from_field(height_field_raw, goals)
    return height_field_raw, goals * cfg.horizontal_scale, goal_heights * cfg.vertical_scale


@parkour_field_to_mesh
def discrete_dreamwaq_terrain(
    difficulty: float,
    cfg: ExtremeParkourRoughTerrainCfg,
    num_goals: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """中心平台 + 随机离散方块。"""
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    height_field_raw = _discrete_obstacles_height_field(difficulty, cfg)
    goals = _line_goals(width_pixels, length_pixels, num_goals)
    goal_heights = _goal_heights_from_field(height_field_raw, goals)
    return height_field_raw, goals * cfg.horizontal_scale, goal_heights * cfg.vertical_scale


@configclass
class SmoothSlopeDownTerrainCfg(ExtremeParkourRoughTerrainCfg):
    function = smooth_slope_down_terrain
    slope_range: tuple[float, float] = (0.0, 0.4)
    platform_size: float = 3.0


@configclass
class SmoothSlopeUpTerrainCfg(ExtremeParkourRoughTerrainCfg):
    function = smooth_slope_up_terrain
    slope_range: tuple[float, float] = (0.0, 0.4)
    platform_size: float = 3.0


@configclass
class RoughSlopeTerrainCfg(ExtremeParkourRoughTerrainCfg):
    function = rough_slope_terrain
    slope_range: tuple[float, float] = (0.0, 0.4)
    platform_size: float = 3.0
    # 参考 random_uniform_terrain(min=-0.05, max=0.05, step=0.005, downsampled=0.2)
    noise_min: float = -0.05
    noise_max: float = 0.05
    noise_step: float = 0.005
    noise_downsampled_scale: float = 0.2


@configclass
class StairsDownTerrainCfg(ExtremeParkourRoughTerrainCfg):
    function = stairs_down_terrain
    # 单级台阶 0.05 → 0.23m（对齐参考 0.05 + 0.18*difficulty）
    step_height_range: tuple[float, float] = (0.05, 0.23)
    step_width: float = 0.31
    # 踏面宽随机范围：非 None 时每格在范围内随机（覆盖 step_width），None 保持固定宽度
    step_width_range: tuple[float, float] | None = None
    # 楼梯粗糙度：非 None 时按难度在 ±(该范围) 内叠加随机均匀噪声（同 parkour 楼梯）
    stair_noise_range: tuple[float, float] | None = None
    platform_size: float = 3.0


@configclass
class StairsUpTerrainCfg(ExtremeParkourRoughTerrainCfg):
    function = stairs_up_terrain
    step_height_range: tuple[float, float] = (0.05, 0.23)
    step_width: float = 0.31
    # 踏面宽随机范围：非 None 时每格在范围内随机（覆盖 step_width），None 保持固定宽度
    step_width_range: tuple[float, float] | None = None
    # 楼梯粗糙度：非 None 时按难度在 ±(该范围) 内叠加随机均匀噪声（同 parkour 楼梯）
    stair_noise_range: tuple[float, float] | None = None
    platform_size: float = 3.0


@configclass
class DiscreteDreamWaQTerrainCfg(ExtremeParkourRoughTerrainCfg):
    function = discrete_dreamwaq_terrain
    obstacle_height_range: tuple[float, float] = (0.05, 0.25)
    rectangle_min_size: float = 1.0
    rectangle_max_size: float = 2.0
    num_rectangles: int = 20
    platform_size: float = 3.0


DREAMWAQ_TERRAINS_CFG = ParkourTerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=25.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 0.9),
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "smooth_slope_down": SmoothSlopeDownTerrainCfg(proportion=0.05),
        "smooth_slope_up": SmoothSlopeUpTerrainCfg(proportion=0.05),
        "rough_slope": RoughSlopeTerrainCfg(proportion=0.1),
        "stairs_down": StairsDownTerrainCfg(proportion=0.35),
        "stairs_up": StairsUpTerrainCfg(proportion=0.35),
        "discrete": DiscreteDreamWaQTerrainCfg(proportion=0.1),
    },
)
