"""
BarrierTrack 单障碍赛道地形（几何移植自 /home/lcf/parkour/legged_gym/legged_gym/utils/terrain/barrier_track.py）。

原版每个 track 由 n_blocks_per_track = 2 个 block 组成：
    第 0 块：get_starting_track（平地 + 两侧墙）
    第 1 块：各个 get_*_track 生成的障碍
本文件只移植高度场数值生成部分，不涉及 isaacgym / gym API / trimesh。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..utils import parkour_field_to_mesh
from ..extreme_parkour.extreme_parkour_terrians import random_uniform_terrain

if TYPE_CHECKING:
    from . import barrier_track_terrains_cfg


##### 通用工具函数 #####
def _resolve(value, difficulty: float) -> float:
    """原版语义：tuple/list 时按难度线性插值 (1-d)*v0 + d*v1，标量直接返回。"""
    if isinstance(value, (tuple, list)):
        return float((1.0 - difficulty) * value[0] + difficulty * value[1])
    return float(value)


def _sample(value) -> float:
    """原版语义：tuple/list 时在区间内均匀采样，标量直接返回。"""
    if isinstance(value, (tuple, list)):
        return float(np.random.uniform(value[0], value[1]))
    return float(value)


def _track_shape(cfg):
    """返回 (x 方向像素数, y 方向像素数, 障碍块起始行)。"""
    horizontal_scale = cfg.horizontal_scale
    width_px = int(cfg.size[0] / horizontal_scale)
    length_px = int(cfg.size[1] / horizontal_scale)
    # 原版 track_block_resolution[0] = ceil(track_block_length / horizontal_scale)
    block_start_px = int(np.ceil(cfg.track_block_length / horizontal_scale))
    block_start_px = int(np.clip(block_start_px, 1, width_px - 1))
    return width_px, length_px, block_start_px


def _write_walls(block: np.ndarray, wall_px: int, left_height: float, right_height: float):
    """在块的两侧写入墙体（高度单位为 vertical_scale 的整数倍）。"""
    block[:, :wall_px] = left_height
    block[:, -wall_px:] = right_height


def _init_track(cfg):
    """构造起点块 + 障碍块模板，返回 (高度场, 障碍块起始行, 墙厚像素, 左墙高, 右墙高)。

    对应原版 get_starting_track：平地 + 两侧墙；障碍块使用同一模板（原版也是把
    starting_heightfield 作为障碍块高度场的初值）。
    """
    width_px, length_px, block_start_px = _track_shape(cfg)
    wall_thickness = _sample(cfg.wall_thickness)
    wall_px = int(np.ceil(wall_thickness / cfg.horizontal_scale))
    wall_px = int(np.clip(wall_px, 1, max(1, length_px // 3)))
    # 原版左右墙高各自独立采样（可以为负，表示向下挖）
    left_wall_height = _sample(cfg.wall_height) / cfg.vertical_scale
    right_wall_height = _sample(cfg.wall_height) / cfg.vertical_scale

    height_field = np.zeros((width_px, length_px), dtype=np.float32)
    _write_walls(height_field[:block_start_px], wall_px, left_wall_height, right_wall_height)
    _write_walls(height_field[block_start_px:], wall_px, left_wall_height, right_wall_height)
    return height_field, block_start_px, wall_px, left_wall_height, right_wall_height


def _finalize(
    height_field: np.ndarray,
    cfg,
    difficulty: float,
    wall_px: int,
    left_wall_height: float,
    right_wall_height: float,
):
    """按难度加随机起伏，然后重写墙体（避免噪声破坏墙面，保证墙顶平齐、可攀爬）。"""
    if cfg.apply_roughness:
        height_field = random_uniform_terrain(difficulty, cfg, height_field)
    height_field[:, :wall_px] = left_wall_height
    height_field[:, -wall_px:] = right_wall_height
    return height_field


def _make_goals(height_field: np.ndarray, cfg, num_goals: int):
    """生成 goals（米，数组左上角为原点）与对应高度（米）。

    第 0 个 goal 在起点块末端前 0.4 m，最后一个 goal 在障碍块末端前 0.8 m
    （对应原版 engaging_next_threshold = 0.8）；num_goals > 2 时在两者之间等距插值。
    """
    horizontal_scale, vertical_scale = cfg.horizontal_scale, cfg.vertical_scale
    mid_y = 0.5 * cfg.size[1]
    xs = np.linspace(
        cfg.track_block_length - 0.4,
        2.0 * cfg.track_block_length - 0.8,
        num_goals,
    )
    xs = np.clip(xs, 0.0, cfg.size[0])
    goals = np.stack([xs, np.full_like(xs, mid_y)], axis=-1)
    xi = np.clip(np.rint(xs / horizontal_scale).astype(int), 0, height_field.shape[0] - 1)
    yi = int(np.clip(np.rint(mid_y / horizontal_scale), 0, height_field.shape[1] - 1))
    goal_heights = height_field[xi, yi] * vertical_scale
    return goals, goal_heights


def _return_track(height_field: np.ndarray, cfg, num_goals: int):
    """统一收尾：返回 int16 高度场 + goals + goal_heights。"""
    goals, goal_heights = _make_goals(height_field, cfg, num_goals)
    return np.rint(height_field).astype(np.int16), goals, goal_heights


##### 10 类障碍地形 #####
@parkour_field_to_mesh
def barrier_jump_terrain(
    difficulty: float,
    cfg: "barrier_track_terrains_cfg.BarrierTrackJumpTerrainCfg",
    num_goals: int,
):
    """对应原版 get_jump_track：跳上（或跳下）前方平台，height 随难度插值、depth 取最小值。"""
    horizontal_scale, vertical_scale = cfg.horizontal_scale, cfg.vertical_scale
    height_field, block_start_px, wall_px, left_wall_h, right_wall_h = _init_track(cfg)
    blk = height_field[block_start_px:]

    jump_depth = min(cfg.depth) if isinstance(cfg.depth, (tuple, list)) else float(cfg.depth)
    jump_height = _resolve(cfg.height, difficulty)
    depth_px = max(int(jump_depth / horizontal_scale), 1)
    height_value = jump_height / vertical_scale

    if height_value > 0.0:
        # 跳上平台：从第二行起整条通道抬升，平台一直延伸到块末尾
        blk[1:, wall_px:-wall_px] += height_value
    else:
        # 跳下台阶：前进 depth 后整条通道下降
        blk[depth_px:, max(0, wall_px - 1): min(-1, -wall_px + 1)] += height_value

    height_field = _finalize(height_field, cfg, difficulty, wall_px, left_wall_h, right_wall_h)
    return _return_track(height_field, cfg, num_goals)


@parkour_field_to_mesh
def barrier_leap_terrain(
    difficulty: float,
    cfg: "barrier_track_terrains_cfg.BarrierTrackLeapTerrainCfg",
    num_goals: int,
):
    """对应原版 get_leap_track：块首挖出长度为 length、深度为 depth 的沟，机器人需要腾跃过去。"""
    horizontal_scale, vertical_scale = cfg.horizontal_scale, cfg.vertical_scale
    height_field, block_start_px, wall_px, left_wall_h, right_wall_h = _init_track(cfg)
    blk = height_field[block_start_px:]

    leap_depth = min(cfg.depth) if isinstance(cfg.depth, (tuple, list)) else float(cfg.depth)
    leap_length = _resolve(cfg.length, difficulty)
    length_px = max(int(leap_length / horizontal_scale), 1)
    depth_value = leap_depth / vertical_scale

    # 原版非 virtual 时 start_px = 1，只挖通道内的区域
    blk[1: length_px + 1, max(0, wall_px - 1): min(-1, -wall_px + 1)] -= depth_value

    height_field = _finalize(height_field, cfg, difficulty, wall_px, left_wall_h, right_wall_h)
    return _return_track(height_field, cfg, num_goals)


@parkour_field_to_mesh
def barrier_hurdle_terrain(
    difficulty: float,
    cfg: "barrier_track_terrains_cfg.BarrierTrackHurdleTerrainCfg",
    num_goals: int,
):
    """对应原版 get_hurdle_track：块首的一道矮墙（可带圆弧顶面），height 随难度插值。"""
    horizontal_scale, vertical_scale = cfg.horizontal_scale, cfg.vertical_scale
    height_field, block_start_px, wall_px, left_wall_h, right_wall_h = _init_track(cfg)
    blk = height_field[block_start_px:]

    hurdle_depth = min(cfg.depth) if isinstance(cfg.depth, (tuple, list)) else float(cfg.depth)
    hurdle_height = _resolve(cfg.height, difficulty)
    depth_px = max(int(hurdle_depth / horizontal_scale), 1)
    height_value = hurdle_height / vertical_scale

    # 原版 curved_top_rate：按概率把矮墙顶面做成圆弧
    if cfg.curved_top_rate > 0.0 and np.random.uniform() < cfg.curved_top_rate:
        height_value = np.ones(depth_px, dtype=np.float32) * height_value
        height_value = height_value * (1.0 - np.square(np.linspace(-1, 1, depth_px)) * 0.5)
        height_value = height_value.reshape(-1, 1)

    blk[1: depth_px + 1, wall_px:-wall_px] += height_value

    height_field = _finalize(height_field, cfg, difficulty, wall_px, left_wall_h, right_wall_h)
    return _return_track(height_field, cfg, num_goals)


@parkour_field_to_mesh
def barrier_down_terrain(
    difficulty: float,
    cfg: "barrier_track_terrains_cfg.BarrierTrackDownTerrainCfg",
    num_goals: int,
):
    """对应原版 get_down_track：前进 depth 后整体下台阶（height 取负），height 随难度插值。"""
    horizontal_scale, vertical_scale = cfg.horizontal_scale, cfg.vertical_scale
    height_field, block_start_px, wall_px, left_wall_h, right_wall_h = _init_track(cfg)
    blk = height_field[block_start_px:]

    down_depth = min(cfg.depth) if isinstance(cfg.depth, (tuple, list)) else float(cfg.depth)
    down_height = _resolve(cfg.height, difficulty)
    down_height = -down_height if down_height > 0.0 else down_height
    depth_px = max(int(down_depth / horizontal_scale), 1)
    height_value = down_height / vertical_scale

    blk[depth_px:, max(0, wall_px - 1): min(-1, -wall_px + 1)] += height_value

    height_field = _finalize(height_field, cfg, difficulty, wall_px, left_wall_h, right_wall_h)
    return _return_track(height_field, cfg, num_goals)


@parkour_field_to_mesh
def barrier_tilted_ramp_terrain(
    difficulty: float,
    cfg: "barrier_track_terrains_cfg.BarrierTrackTiltedRampTerrainCfg",
    num_goals: int,
):
    """对应原版 get_tilted_ramp_track：整块左右倾斜的斜坡，通道两侧按 depth 下挖。"""
    horizontal_scale, vertical_scale = cfg.horizontal_scale, cfg.vertical_scale
    height_field, block_start_px, wall_px, left_wall_h, right_wall_h = _init_track(cfg)
    blk = height_field[block_start_px:]
    blk_len, blk_width = blk.shape

    tilt_angle = _resolve(cfg.tilt_angle, difficulty)
    switch_spacing = _sample(cfg.switch_spacing)
    length = _sample(cfg.length)
    # 原版：depth 直接换算成高度单位（vertical_scale）
    depth_px = int(cfg.depth / vertical_scale)
    tilt_length_px = int(length / horizontal_scale) if length > 0.0 else blk_len

    slope_ratio = np.tan(tilt_angle) * horizontal_scale / vertical_scale
    if switch_spacing > 0.0:
        # 斜坡方向按 switch_spacing 交替切换（switch_spacing 默认 0，不走这一支）
        switch_spacing_px = max(int(switch_spacing / horizontal_scale), 1)
        overlap_size_px = int(cfg.overlap_size / horizontal_scale)
        start_left_px = int(blk_width / 2 + overlap_size_px / 2)
        start_right_px = int(blk_width / 2 - overlap_size_px / 2)
        tilt_left = bool(np.random.uniform() < 0.5)
        start_x_px, end_x_px = 1, 1 + switch_spacing_px
        while end_x_px < blk_len and end_x_px <= tilt_length_px:
            if tilt_left:
                tilt_left_px = max(start_left_px - wall_px, 1)
                blk[start_x_px:end_x_px, wall_px:start_left_px] += (
                    np.linspace(tilt_left_px, 0, tilt_left_px) * slope_ratio
                )
                blk[start_x_px:end_x_px, :wall_px] -= depth_px
                blk[start_x_px:end_x_px, start_left_px:] -= depth_px
            else:
                tilt_right_px = max(blk_width - start_right_px - wall_px, 1)
                blk[start_x_px:end_x_px, start_right_px:-wall_px] += (
                    np.linspace(0, tilt_right_px, tilt_right_px) * slope_ratio
                )
                blk[start_x_px:end_x_px, -wall_px:] -= depth_px
                blk[start_x_px:end_x_px, :start_right_px] -= depth_px
            start_x_px, end_x_px = end_x_px, end_x_px + switch_spacing_px
            tilt_left = not tilt_left
    else:
        # 两侧向中间抬升的 V 形斜坡（原版默认分支）
        start_px = int(blk_width / 2)
        tilt_left_px = max(start_px - wall_px, 1)
        tilt_right_px = max(blk_width - start_px - wall_px, 1)
        blk[1:tilt_length_px, wall_px:start_px] += np.linspace(tilt_left_px, 0, tilt_left_px) * slope_ratio
        blk[1:tilt_length_px, start_px: blk_width - wall_px] += (
            np.linspace(0, tilt_right_px, tilt_right_px) * slope_ratio
        )
        blk[1:tilt_length_px, wall_px:-wall_px] -= depth_px

    height_field = _finalize(height_field, cfg, difficulty, wall_px, left_wall_h, right_wall_h)
    return _return_track(height_field, cfg, num_goals)


@parkour_field_to_mesh
def barrier_slope_terrain(
    difficulty: float,
    cfg: "barrier_track_terrains_cfg.BarrierTrackSlopeTerrainCfg",
    num_goals: int,
):
    """对应原版 get_slope_track：按 face_angle 方向的斜面渐变，斜面之后是平均高度的平地。"""
    horizontal_scale, vertical_scale = cfg.horizontal_scale, cfg.vertical_scale
    height_field, block_start_px, wall_px, left_wall_h, right_wall_h = _init_track(cfg)
    blk = height_field[block_start_px:]
    blk_len, blk_width = blk.shape

    slope_angle = _resolve(cfg.slope_angle, difficulty)
    face_angle = _sample(cfg.face_angle)
    length = _resolve(cfg.length, difficulty)

    slope_length_px = int(np.clip(length / horizontal_scale, 2, blk_len))
    # 原版用 (slope_x_size_px, slope_y_size_px) 的网格逐点计算斜面高度
    slope_x_size_px = slope_length_px - 1
    slope_y_size_px = blk_width - 2 * wall_px - 1
    if slope_y_size_px > 0:
        x_meshgrid = np.linspace(0, slope_x_size_px, slope_x_size_px)
        y_meshgrid = np.linspace(0, slope_y_size_px, slope_y_size_px) - int(slope_y_size_px / 2)
        x_meshgrid, y_meshgrid = np.meshgrid(x_meshgrid, y_meshgrid, indexing="ij")
        xy_meshgrid = np.stack([x_meshgrid, y_meshgrid], axis=-1)
        xy_facing_norm = np.sum(
            xy_meshgrid * np.array([np.cos(face_angle), np.sin(face_angle)]), axis=-1
        )
        slope_heightfield = xy_facing_norm * np.tan(slope_angle) * horizontal_scale / vertical_scale

        blk[1:slope_length_px, wall_px: -wall_px - 1] += slope_heightfield
        # 原版 use_mean_height_offset：斜面之后的平地取斜面末端的平均高度
        height_offset = np.mean(slope_heightfield[-1, :])
        blk[slope_length_px:, wall_px: -wall_px - 1] += height_offset

    height_field = _finalize(height_field, cfg, difficulty, wall_px, left_wall_h, right_wall_h)
    return _return_track(height_field, cfg, num_goals)


def _stairs_track(difficulty: float, cfg, num_goals: int, sign: float):
    """stairsup / stairsdown 共用实现，对应原版 get_stairsup_track（sign=-1 时取负高度 = stairsdown）。"""
    horizontal_scale, vertical_scale = cfg.horizontal_scale, cfg.vertical_scale
    height_field, block_start_px, wall_px, left_wall_h, right_wall_h = _init_track(cfg)
    blk = height_field[block_start_px:]
    blk_len, _ = blk.shape

    height = sign * _resolve(cfg.height, difficulty)
    if isinstance(cfg.length, (tuple, list)):
        if cfg.length_curriculum and difficulty is not None:
            # 原版：length_curriculum 时长度随难度反向插值
            length = (1.0 - difficulty) * cfg.length[1] + difficulty * cfg.length[0]
        else:
            length = _sample(cfg.length)
    else:
        length = float(cfg.length)

    step_length_px = max(int(length / horizontal_scale), 1)
    n_steps = int(np.floor(blk_len / step_length_px))
    if cfg.num_steps is not None:
        if isinstance(cfg.num_steps, (tuple, list)):
            # 原版：先裁剪到块内可容纳的台阶数，再按难度插值
            low = int(min(cfg.num_steps[0], n_steps))
            high = int(min(cfg.num_steps[1], n_steps))
            if difficulty is None:
                n_steps = int(np.random.randint(low, high + 1))
            else:
                n_steps = int((1.0 - difficulty) * low + difficulty * high)
        else:
            n_steps = int(min(cfg.num_steps, n_steps))
    n_steps = max(n_steps, 0)
    height_px = int(height / vertical_scale)

    corridor = slice(max(0, wall_px - 1), min(-1, -wall_px + 1))
    # 每级踏面（通道内）的中心 x，像素坐标；-1 表示不属于任何踏面
    tread_center_x = np.full(height_field.shape, -1.0, dtype=np.float32)
    for i in range(n_steps):
        start_px = step_length_px * i + 1
        end_px = min(step_length_px * (i + 1) + 1, blk_len)
        if start_px >= end_px:
            break
        blk[start_px:end_px, corridor] += height_px * (i + 1)
        tread_center_x[block_start_px + start_px: block_start_px + end_px, corridor] = (
            block_start_px + 0.5 * (start_px + end_px)
        )
    # 台阶走完后，剩余通道抬升（或下降）到第 n_steps 级的高度
    rest_start_px = min(step_length_px * n_steps + 1, blk_len)
    blk[rest_start_px:, corridor] += height_px * n_steps

    height_field = _finalize(height_field, cfg, difficulty, wall_px, left_wall_h, right_wall_h)
    height_field_raw, goals, goal_heights = _return_track(height_field, cfg, num_goals)
    return height_field_raw, goals, goal_heights, tread_center_x


@parkour_field_to_mesh
def barrier_stairsup_terrain(
    difficulty: float,
    cfg: "barrier_track_terrains_cfg.BarrierTrackStairsUpTerrainCfg",
    num_goals: int,
):
    """对应原版 get_stairsup_track：逐级上升的台阶，num_steps 随难度插值。"""
    return _stairs_track(difficulty, cfg, num_goals, sign=1.0)


@parkour_field_to_mesh
def barrier_stairsdown_terrain(
    difficulty: float,
    cfg: "barrier_track_terrains_cfg.BarrierTrackStairsDownTerrainCfg",
    num_goals: int,
):
    """对应原版 get_stairsdown_track：把 stairsup 的台阶高度取负，逐级下降。"""
    return _stairs_track(difficulty, cfg, num_goals, sign=-1.0)


@parkour_field_to_mesh
def barrier_discrete_rect_terrain(
    difficulty: float,
    cfg: "barrier_track_terrains_cfg.BarrierTrackDiscreteRectTerrainCfg",
    num_goals: int,
):
    """对应原版 get_discrete_rect_track：通道内随机散布 num_rects 个高度为 ±max_height 的矩形块。"""
    horizontal_scale, vertical_scale = cfg.horizontal_scale, cfg.vertical_scale
    height_field, block_start_px, wall_px, left_wall_h, right_wall_h = _init_track(cfg)
    blk = height_field[block_start_px:]
    blk_len, blk_width = blk.shape

    max_height = _resolve(cfg.max_height, difficulty)
    num_rects = int(cfg.num_rects)

    for _ in range(num_rects):
        width_px = int(np.random.uniform(cfg.min_size, cfg.max_size) / horizontal_scale)
        width_px = max(min(width_px, blk_width - 2 * wall_px), 1)
        length_px = int(np.random.uniform(cfg.min_size, cfg.max_size) / horizontal_scale)
        length_px = max(min(length_px, blk_len - 2), 1)
        # 只在通道内放置矩形块，保证两侧墙与可通行宽度
        start_x_px = np.random.randint(1, max(2, blk_len - length_px - 1))
        start_y_px = np.random.randint(wall_px, max(wall_px + 1, blk_width - width_px - wall_px))
        height_px = int(np.random.uniform(-max_height, max_height) / vertical_scale)
        blk[
            start_x_px: start_x_px + length_px,
            start_y_px: start_y_px + width_px,
        ] = height_px

    height_field = _finalize(height_field, cfg, difficulty, wall_px, left_wall_h, right_wall_h)
    return _return_track(height_field, cfg, num_goals)


@parkour_field_to_mesh
def barrier_wave_terrain(
    difficulty: float,
    cfg: "barrier_track_terrains_cfg.BarrierTrackWaveTerrainCfg",
    num_goals: int,
):
    """对应原版 get_wave_track：通道内叠加二维正弦波，amplitude / frequency 随难度插值。"""
    vertical_scale = cfg.vertical_scale
    height_field, block_start_px, wall_px, left_wall_h, right_wall_h = _init_track(cfg)
    blk = height_field[block_start_px:]
    blk_len, blk_width = blk.shape

    amplitude = _resolve(cfg.amplitude, difficulty)
    frequency = _resolve(cfg.frequency, difficulty)

    wave_length_px = blk_len - 2
    wave_width_px = blk_width - 2 * wall_px
    if wave_length_px > 0 and wave_width_px > 0:
        # 原版：波长按 frequency 换算，整块波形随机平移一个相位
        div = wave_length_px / (frequency * np.pi * 2)
        x = np.linspace(0, wave_length_px, wave_length_px)
        x += np.random.uniform(-int(wave_length_px / 2), int(wave_length_px / 2))
        y = np.linspace(0, wave_width_px, wave_width_px)
        y += np.random.uniform(-int(wave_width_px / 2), int(wave_width_px / 2))
        xx, yy = np.meshgrid(x, y, indexing="ij")
        wave = amplitude * (np.sin(xx / div) + np.sin(yy / div))
        blk[1: wave_length_px + 1, wall_px: -wall_px] += wave / vertical_scale

    height_field = _finalize(height_field, cfg, difficulty, wall_px, left_wall_h, right_wall_h)
    return _return_track(height_field, cfg, num_goals)
