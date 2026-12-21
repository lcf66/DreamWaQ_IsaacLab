"""DreamWaQ++ 论文对齐的标准地形（方案 A，参考 legged_gym 环形地形）。

与 BarrierTrack（目标点导航赛道）不同，论文 DreamWaQ++ 使用
stairs / slope / rough / discrete 地形 + 纯速度命令（无导航点）。

这里复用本项目 ``ParkourTerrainGenerator``（其继承自 IsaacLab 标准
``TerrainGenerator``，并额外为每个子地形生成 goals，供 ``ParkourEvent``
使用）。虽然速度命令不使用 goals，但 parkour 环境的地形课程/事件仍依赖
goals 存在，因此子地形函数仍需返回一条沿中线均匀分布的哑目标点。

地形形态对齐 ``legged_gym/utils/terrain.py::make_terrain``（IsaacGym
``terrain_utils`` 的金字塔 / 同心方环地形）：

* flat     —— 平地（复用 extreme_parkour 的 apply_flat 配方）
* rough    —— 金字塔斜坡 + ±5cm 随机均匀噪声
* slope    —— 金字塔斜坡（中心平台，四周向下 / 向上，坡度 ±0.4 随难度）
* stairs   —— 金字塔楼梯（踏面 0.30 m，台阶高度 0.05～0.27 m）
* discrete —— 中心平台 + 随机离散方块（高度 ±0.05~±0.25m，1~2m 矩形）

每块地形中心都有一个 ``platform_size`` 见方的平台，地形沿 x/y 两个方向
同时抬升/下降，因此**没有方向性**：机器人从中心平台出发，朝任意方向
都会遇到相同难度的地形。坡面方向随机，上行和下行楼梯各占一列。

地形格为 8m×8m 正方形（对齐 legged_gym 默认 terrain_length=terrain_width=8），
机器人出生在格子中心平台上（由 ``dreamwaq_pp_std_cfg`` 中
``reset_root_state`` 的 offset / ignore_origin_z 参数保证）。
"""

from __future__ import annotations

import numpy as np
from scipy import interpolate
from isaaclab.utils import configclass

from unitree_rl_lab.parkour_isaaclab.terrains.parkour_terrain_generator_cfg import (
    ParkourTerrainGeneratorCfg,
)
from unitree_rl_lab.parkour_isaaclab.terrains.extreme_parkour.extreme_parkour_terrains_cfg import (
    ExtremeParkourHurdleTerrainCfg,
    ExtremeParkourRoughTerrainCfg,
)
from unitree_rl_lab.parkour_isaaclab.terrains.extreme_parkour.extreme_parkour_terrians import (
    padding_height_field_raw,
)
from unitree_rl_lab.parkour_isaaclab.terrains.utils import parkour_field_to_mesh


def _line_goals(width_pixels: int, length_pixels: int, num_goals: int) -> np.ndarray:
    """沿地形中线均匀分布一条直线目标点（速度命令不使用，仅满足 ParkourEvent 依赖）。"""
    mid_y = length_pixels // 2
    goals = np.zeros((num_goals, 2))
    for i in range(num_goals):
        goals[i] = [round((i + 1) * width_pixels / (num_goals + 1)), mid_y]
    return goals


def _goal_heights_from_field(height_field_raw: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """取每个目标点像素处的地形高度（像素单位），供目标点可视化使用。"""
    return np.array([height_field_raw[int(gx), int(gy)] for gx, gy in goals], dtype=np.float64)


def _pyramid_slope_height_field(
    difficulty: float,
    cfg: ExtremeParkourRoughTerrainCfg,
    inverted: bool,
) -> np.ndarray:
    """金字塔斜坡（移植 IsaacGym ``pyramid_sloped_terrain``）。

    高度 ``h = max_height * xx * yy``，其中 ``xx/yy`` 是到地形中心的归一化
    距离（中心为 1、四边为 0），因此中心最高（``inverted`` 时中心最低），
    四周向边界线性下降/上升；中心 ``platform_size`` 见方区域裁剪成平台。
    """
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)

    slope = cfg.slope_range[0] + difficulty * (cfg.slope_range[1] - cfg.slope_range[0])
    if inverted:
        slope = -slope
    # 中心相对边界抬升的像素高度（slope 为高/宽比）
    max_height = int(slope * (cfg.horizontal_scale / cfg.vertical_scale) * (width_pixels / 2))

    center_x = width_pixels // 2
    center_y = length_pixels // 2
    x = np.arange(0, width_pixels)
    y = np.arange(0, length_pixels)
    # 到中心的归一化距离：中心 1、边界 0
    xx = (center_x - np.abs(center_x - x)) / center_x
    yy = (center_y - np.abs(center_y - y)) / center_y
    hf_raw = max_height * xx.reshape(width_pixels, 1) * yy.reshape(1, length_pixels)

    # 按中心平台高度裁剪，形成平顶/平底平台
    platform_half = int(cfg.platform_size / cfg.horizontal_scale / 2)
    z_pf = hf_raw[center_x - platform_half, center_y - platform_half]
    hf_raw = np.clip(hf_raw, min(0, z_pf), max(0, z_pf))
    return np.rint(hf_raw).astype(np.int16)


def _pyramid_stairs_height_field(
    difficulty: float,
    cfg: ExtremeParkourRoughTerrainCfg,
    inverted: bool,
) -> np.ndarray:
    """金字塔楼梯（移植 IsaacGym ``pyramid_stairs_terrain``）。

    从四边同时向内收进 ``step_width``，每收一圈累加一级 ``step_height``，
    形成同心方环台阶；中心保留 ``platform_size`` 平台。``inverted`` 时台阶
    向下（中心最低）。
    """
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)

    step_height = cfg.step_height_range[0] + difficulty * (
        cfg.step_height_range[1] - cfg.step_height_range[0]
    )
    if inverted:
        step_height = -step_height
    # 踏面宽：配置了 step_width_range 时每格随机采样并四舍五入到像素
    # （horizontal_scale=0.1 时 0.2~0.3m 会落到 0.2 / 0.3m 两档），否则用固定值。
    step_width_range = getattr(cfg, "step_width_range", None)
    if getattr(cfg, "vertical_risers", False):
        # Only the std task opts in. Keep the original discretization for walk/moe.
        step_width = max(1, round(cfg.step_width / cfg.horizontal_scale))
        step_height_px = round(step_height / cfg.vertical_scale)
    elif step_width_range is None:
        step_width = int(cfg.step_width / cfg.horizontal_scale)
        step_height_px = int(step_height / cfg.vertical_scale)
    else:
        step_width = max(1, int(round(np.random.uniform(*step_width_range) / cfg.horizontal_scale)))
        step_height_px = int(step_height / cfg.vertical_scale)
    platform_width = int(cfg.platform_size / cfg.horizontal_scale)

    hf_raw = np.zeros((width_pixels, length_pixels))
    current_step_height = 0
    start_x, start_y = 0, 0
    stop_x, stop_y = width_pixels, length_pixels
    while (stop_x - start_x) > platform_width and (stop_y - start_y) > platform_width:
        start_x += step_width
        stop_x -= step_width
        start_y += step_width
        stop_y -= step_width
        current_step_height += step_height_px
        hf_raw[start_x:stop_x, start_y:stop_y] = current_step_height
    return np.rint(hf_raw).astype(np.int16)


def _random_uniform_noise(
    height_field_raw: np.ndarray,
    cfg: ExtremeParkourRoughTerrainCfg,
    min_height: float,
    max_height: float,
    step: float,
    downsampled_scale: float,
) -> np.ndarray:
    """叠加随机均匀噪声（迁移 legged_gym ``random_uniform_terrain``）。

    先在下采样网格上随机取高度，再双线性插值回原分辨率后叠加。
    """
    width_pixels, length_pixels = height_field_raw.shape
    width_downsampled = int(cfg.size[0] / downsampled_scale)
    length_downsampled = int(cfg.size[1] / downsampled_scale)

    height_min = int(min_height / cfg.vertical_scale)
    height_max = int(max_height / cfg.vertical_scale)
    height_step = int(step / cfg.vertical_scale)
    height_range = np.arange(height_min, height_max + height_step, height_step)
    noise_downsampled = np.random.choice(
        height_range, size=(width_downsampled, length_downsampled)
    )

    x = np.linspace(0, cfg.size[0] * cfg.horizontal_scale, width_downsampled)
    y = np.linspace(0, cfg.size[1] * cfg.horizontal_scale, length_downsampled)
    func = interpolate.RectBivariateSpline(x, y, noise_downsampled)
    x_upsampled = np.linspace(0, cfg.size[0] * cfg.horizontal_scale, width_pixels)
    y_upsampled = np.linspace(0, cfg.size[1] * cfg.horizontal_scale, length_pixels)
    noise = np.rint(func(x_upsampled, y_upsampled)).astype(np.int16)
    return height_field_raw + noise


def _discrete_obstacles_height_field(
    difficulty: float,
    cfg: ExtremeParkourRoughTerrainCfg,
) -> np.ndarray:
    """中心平台 + 随机离散方块（移植 IsaacGym ``discrete_obstacles_terrain``）。

    方块高度从 ``[-max, -max/2, max/2, max]`` 随机取，中心 ``platform_size``
    平台清零。
    """
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)

    max_height = int(
        (
            cfg.obstacle_height_range[0]
            + difficulty * (cfg.obstacle_height_range[1] - cfg.obstacle_height_range[0])
        )
        / cfg.vertical_scale
    )
    min_size = int(cfg.rectangle_min_size / cfg.horizontal_scale)
    max_size = int(cfg.rectangle_max_size / cfg.horizontal_scale)
    platform_size = int(cfg.platform_size / cfg.horizontal_scale)

    hf_raw = np.zeros((width_pixels, length_pixels))
    height_range = [-max_height, -max_height // 2, max_height // 2, max_height]
    width_range = range(min_size, max_size, 4)
    length_range = range(min_size, max_size, 4)
    for _ in range(cfg.num_rectangles):
        box_width = int(np.random.choice(width_range))
        box_length = int(np.random.choice(length_range))
        start_x = int(np.random.choice(range(0, width_pixels - box_width, 4)))
        start_y = int(np.random.choice(range(0, length_pixels - box_length, 4)))
        hf_raw[start_x : start_x + box_width, start_y : start_y + box_length] = np.random.choice(
            height_range
        )

    x1 = (width_pixels - platform_size) // 2
    x2 = (width_pixels + platform_size) // 2
    y1 = (length_pixels - platform_size) // 2
    y2 = (length_pixels + platform_size) // 2
    hf_raw[x1:x2, y1:y2] = 0
    return np.rint(hf_raw).astype(np.int16)


@parkour_field_to_mesh
def rough_terrain(
    difficulty: float,
    cfg: ExtremeParkourRoughTerrainCfg,
    num_goals: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """崎岖斜坡：金字塔斜坡 + ±5cm 随机均匀噪声（对齐 legged_gym rough slope）。"""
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
    height_field_raw = padding_height_field_raw(height_field_raw, cfg)
    return height_field_raw, goals * cfg.horizontal_scale, goal_heights * cfg.vertical_scale


@parkour_field_to_mesh
def slope_terrain(
    difficulty: float,
    cfg: ExtremeParkourRoughTerrainCfg,
    num_goals: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """金字塔斜坡：中心平台，四周向下/向上（上/下坡每格随机 50/50）。"""
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    inverted = cfg.ascending if getattr(cfg, "ascending", None) is not None else bool(np.random.rand() < 0.5)
    height_field_raw = _pyramid_slope_height_field(difficulty, cfg, inverted=inverted)

    goals = _line_goals(width_pixels, length_pixels, num_goals)
    goal_heights = _goal_heights_from_field(height_field_raw, goals)
    height_field_raw = padding_height_field_raw(height_field_raw, cfg)
    return height_field_raw, goals * cfg.horizontal_scale, goal_heights * cfg.vertical_scale


@parkour_field_to_mesh
def stairs_terrain(
    difficulty: float,
    cfg: ExtremeParkourRoughTerrainCfg,
    num_goals: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """中心平台出发的同心方环楼梯。未指定方向时，每格随机上行或下行。"""
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    if getattr(cfg, "vertical_risers", False):
        # The mesh wrapper reads this after generating the field. The generator
        # passes a fresh config per tile, so slopes and rough terrain are unaffected.
        cfg.slope_threshold = 0.5
    inverted = cfg.ascending if getattr(cfg, "ascending", None) is not None else bool(np.random.rand() < 0.5)
    height_field_raw = _pyramid_stairs_height_field(difficulty, cfg, inverted=inverted)

    goals = _line_goals(width_pixels, length_pixels, num_goals)
    goal_heights = _goal_heights_from_field(height_field_raw, goals)
    height_field_raw = padding_height_field_raw(height_field_raw, cfg)
    return height_field_raw, goals * cfg.horizontal_scale, goal_heights * cfg.vertical_scale


@parkour_field_to_mesh
def discrete_terrain(
    difficulty: float,
    cfg: ExtremeParkourRoughTerrainCfg,
    num_goals: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """离散地形：中心平台 + 随机离散方块（对齐 legged_gym discrete obstacles）。"""
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    for _ in range(100):
        height_field_raw = _discrete_obstacles_height_field(difficulty, cfg)
        if not getattr(cfg, "require_center_obstacle", False) or height_field_raw[width_pixels // 2:, length_pixels // 2].any():
            break
    else:
        raise RuntimeError("No obstacle intersects the evaluation path")

    goals = _line_goals(width_pixels, length_pixels, num_goals)
    goal_heights = _goal_heights_from_field(height_field_raw, goals)
    height_field_raw = padding_height_field_raw(height_field_raw, cfg)
    return height_field_raw, goals * cfg.horizontal_scale, goal_heights * cfg.vertical_scale


@configclass
class RoughTerrainCfg(ExtremeParkourRoughTerrainCfg):
    function = rough_terrain
    # 金字塔斜坡坡比（高/宽，非角度），随 difficulty 线性增大
    slope_range: tuple[float, float] = (0.0, 0.4)
    # 中心平台边长
    platform_size: float = 3.0
    # 随机粗糙度（legged_gym rough slope: ±5cm，step 0.005，下采样 0.2m）
    noise_min: float = -0.05
    noise_max: float = 0.05
    noise_step: float = 0.005
    noise_downsampled_scale: float = 0.2


@configclass
class SlopeTerrainCfg(ExtremeParkourRoughTerrainCfg):
    function = slope_terrain
    ascending: bool | None = None
    # 金字塔斜坡坡比（高/宽，非角度）：0 → 0.4（约 21.8°）
    slope_range: tuple[float, float] = (0.0, 0.4)
    platform_size: float = 3.0


@configclass
class StairsTerrainCfg(ExtremeParkourRoughTerrainCfg):
    function = stairs_terrain
    # 单级台阶高度（随 difficulty 增大：5cm → 23cm，对齐 legged_gym 0.05+0.18*d）
    step_height_range: tuple[float, float] = (0.05, 0.23)
    # 踏面宽度（沿 x/y 同时）
    step_width: float = 0.31
    # 中心平台边长
    platform_size: float = 3.0
    vertical_risers: bool = False
    ascending: bool | None = None


@configclass
class DiscreteTerrainCfg(ExtremeParkourRoughTerrainCfg):
    function = discrete_terrain
    require_center_obstacle: bool = False
    # 方块高度（正负）：5cm → 25cm（随 difficulty 增大）
    obstacle_height_range: tuple[float, float] = (0.05, 0.25)
    # 方块矩形边长范围
    rectangle_min_size: float = 1.0
    rectangle_max_size: float = 2.0
    # 方块数量
    num_rectangles: int = 20
    # 中心平台边长
    platform_size: float = 3.0


DREAMWAQ_STD_TERRAINS_CFG = ParkourTerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=10,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=1.5,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "flat": ExtremeParkourHurdleTerrainCfg(
            proportion=0.2,
            apply_roughness=False,
            apply_flat=True,
            x_range=(1.0, 1.1),
            half_valid_width=(0.8, 0.8),
            hurdle_height_range="0.0, 0.0",
        ),
        "rough": RoughTerrainCfg(proportion=0.2),
        "slope": SlopeTerrainCfg(proportion=0.2),
        # One column per direction at each difficulty, including in play.
        "stairs_up": StairsTerrainCfg(proportion=0.1, ascending=True, vertical_risers=True,
                                      step_width=0.30, step_height_range=(0.05, 0.27)),
        "stairs_down": StairsTerrainCfg(proportion=0.1, ascending=False, vertical_risers=True,
                                        step_width=0.30, step_height_range=(0.05, 0.27)),
        "discrete": DiscreteTerrainCfg(proportion=0.2),
    },
)
