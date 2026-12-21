"""连续 fractal perlin 噪声高度场地形（对齐原版 legged_gym ``TerrainPerlin``）。

所有子地形格实际上属于同一块连续噪声高度场：不按 sub_terrain.function 逐格生成，
而是在整个 (num_rows * size_x) x (num_cols * size_y) 区域上采样一次分形噪声，
再为每个格子记录其中心处的出生高度作为 origin。

这样训练时机器人共享同一片连续地形，避免格子之间出现接缝。
"""

from __future__ import annotations

import numpy as np
import scipy.ndimage
import trimesh

from isaaclab.utils import configclass

from .parkour_terrain_generator import ParkourTerrainGenerator
from .parkour_terrain_generator_cfg import ParkourTerrainGeneratorCfg
from .utils import convert_height_field_to_mesh


def _fractal_noise(
    shape: tuple[int, int],
    frequency: float,
    octaves: int,
    persistence: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """生成范围约 [-1, 1] 的二维分形噪声。"""
    total = np.zeros(shape, dtype=np.float32)
    amplitude = 1.0
    norm = 0.0
    cells = max(2, int(frequency))
    for _ in range(max(1, octaves)):
        coarse = rng.uniform(-1.0, 1.0, size=(cells + 1, cells + 1)).astype(np.float32)
        zoom = (shape[0] / coarse.shape[0], shape[1] / coarse.shape[1])
        layer = scipy.ndimage.zoom(coarse, zoom, order=3)
        # 三次插值后的尺寸可能略有出入，先补边再裁剪到目标尺寸
        if layer.shape[0] < shape[0] or layer.shape[1] < shape[1]:
            pad = (
                (0, max(0, shape[0] - layer.shape[0])),
                (0, max(0, shape[1] - layer.shape[1])),
            )
            layer = np.pad(layer, pad, mode="edge")
        layer = layer[: shape[0], : shape[1]]
        total += amplitude * layer
        norm += amplitude
        amplitude *= persistence
        cells *= 2
    return total / max(norm, 1e-6)


class PerlinTerrainGenerator(ParkourTerrainGenerator):
    """整块连续 perlin 高度场地形生成器。"""

    def _generate_random_terrains(self):
        self._generate_perlin_terrains()

    def _generate_curriculum_terrains(self):
        # perlin 地形没有难度课程，curriculum 与否都生成同一块连续地形
        self._generate_perlin_terrains()

    def _generate_perlin_terrains(self):
        cfg = self.cfg
        size_x, size_y = cfg.size
        hs, vs = cfg.horizontal_scale, cfg.vertical_scale
        width_px = int(size_x / hs) + 1
        length_px = int(size_y / hs) + 1

        height_field = _fractal_noise(
            (width_px * cfg.num_rows, length_px * cfg.num_cols),
            frequency=getattr(cfg, "frequency", 10.0),
            octaves=getattr(cfg, "octaves", 4),
            persistence=getattr(cfg, "persistence", 0.5),
            rng=self.np_rng,
        )
        z_scale = getattr(cfg, "z_scale", 0.07)
        heights = (height_field * z_scale / vs).astype(np.int16)

        vertices, triangles, x_edge_mask = convert_height_field_to_mesh(
            heights, hs, vs, cfg.slope_threshold
        )
        mesh = trimesh.Trimesh(vertices=vertices, faces=triangles)
        self.terrain_meshes.append(mesh)

        # 每个格子记录中心处的出生高度；goals/踏面约束在 rough 阶段不使用，保持 0 / -1。
        for row in range(cfg.num_rows):
            for col in range(cfg.num_cols):
                cx = int((row + 0.5) * size_x / hs)
                cy = int((col + 0.5) * size_y / hs)
                cx = min(cx, heights.shape[0] - 1)
                cy = min(cy, heights.shape[1] - 1)

                self.terrain_origins[row, col] = [
                    (row + 0.5) * size_x,
                    (col + 0.5) * size_y,
                    float(heights[cx, cy]) * vs,
                ]
                self.terrain_names[row, col] = "perlin"
                self.goal_heights[row, col, :] = float(heights[cx, cy])


@configclass
class PerlinTerrainGeneratorCfg(ParkourTerrainGeneratorCfg):
    """perlin 连续地形配置。"""

    class_type: type = PerlinTerrainGenerator
    # 对齐原版 AliengoRoughCfg.terrain：zScale=0.07, frequency=10
    z_scale: float = 0.07
    frequency: float = 10.0
    octaves: int = 4
    persistence: float = 0.5
