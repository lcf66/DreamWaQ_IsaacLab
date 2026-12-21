"""深度图 → 与 teacher 同口径的 132 维高程图（在线重建模块）。

为什么要这个模块
----------------
teacher 的地形观测是 height_scanner（RayCaster 从上往下投射）给出的 12x11 @0.15 m
栅格（1.65x1.5 m，attach_yaw_only），取值 ``clip(base_z - hit_z - 0.3, -1, 1)``。
student 只有 106x60 px 的深度图。为了让 student 的地形特征和 teacher 完全同口径
（teacher 不用改、不用重训），这里把深度图在线重建回同一套 132 个格子的高度值。

三条实测结论（见 scripts/rsl_rl/diag_heightmap_recon.py）决定了实现方式：
1. **必须“存世界系体素、输出时才采样”**。若存 base 系栅格再逐帧 warp，最近邻重采样
   误差会链式累积：0.02 m/步 → 5 s 后 0.20 m，60 步后单格误差 0.72 m；世界系只有
   0.030 m。
2. **记忆必须跨帧保留**。俯视 70° 相机单帧只覆盖 teacher 132 格的 ~18%（累积到
   ~58%），单帧重建无法支撑 actor；同格语义与 teacher 一致：取“最高面”（z 最大）。
3. **位姿精度是主要误差源**（0.19 m 漂移 → 重影 p99 ≈ 0.45 m）。本阶段直接用仿真
   真值位姿；接口按 (pos_w, yaw_world) 写，以后换里程计只改调用处。

模块结构
--------
TeacherHeightGrid   : teacher height_scanner 的栅格口径（格中心、展平顺序）
WorldVoxelHeightMap : 世界系体素高程图（环形寻址 + 世界格 key 校验），跨帧记忆
heightmap_recon     : 观测项（ManagerTermBase），把上面两者接进 MDP 观测

实测（teacher 策略驱动，4 env x 800 步，见 diag_heightmap_recon.py --use_module）
单帧覆盖 15.2% / MAE 0.021 m；累积覆盖 82.0% / MAE 0.046 m，
与脚本里的参考实现（15.2% / 75.6%，0.021 / 0.050）同级或更好。
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.managers import ManagerTermBase, SceneEntityCfg  # noqa: F401  SceneEntityCfg 供 cfg 里类型提示使用
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply


class TeacherHeightGrid:
    """teacher height_scanner 的栅格口径（base yaw 系下每格中心的 x/y）。

    与 isaaclab.sensors.ray_caster.patterns.GridPatternCfg 完全一致：
    arange(-size/2, size/2 + eps, resolution)，1.65/0.15 -> 12 列，1.5/0.15 -> 11 行。
    展平顺序为 ordering="xy"：行=y、列=x，即下标 = row * nx + col。
    """

    def __init__(self, size=(1.65, 1.5), resolution=0.15, device="cuda:0", offset=(0.0, 0.0)):
        self.resolution = float(resolution)
        self.size = (float(size[0]), float(size[1]))
        self.offset = (float(offset[0]), float(offset[1]))
        self.x = torch.arange(-size[0] / 2, size[0] / 2 + 1.0e-9, resolution, device=device)
        self.y = torch.arange(-size[1] / 2, size[1] / 2 + 1.0e-9, resolution, device=device)
        self.nx = int(self.x.numel())
        self.ny = int(self.y.numel())
        self.num = self.nx * self.ny
        # 每格中心（base yaw 系）：行=y 重复 nx 次、列=x；与 teacher scan 的展平顺序对齐。
        # offset 对应 height_scanner 的 OffsetCfg.pos 的 (x, y)：真值 scan 的栅格整体
        # 前移/侧移多少，这里就平移多少，否则重建面和真值面会错位。
        self.cell_x = self.x.repeat(self.ny) + self.offset[0]
        self.cell_y = self.y.repeat_interleave(self.nx) + self.offset[1]


class WorldVoxelHeightMap:
    """世界系高程体素图（跨帧记忆），只保留机器人周围的一圈体素。

    三个关键设计：
    - **环形（取模）寻址**：世界格坐标 (col,row) → 地址 ``(col % n) * n + (row % n)``。
      地址和世界格的对应关系在整段行走中保持稳定，因此写入的地形高度永远不会被
      “逐帧重采样”改写，只在输出时做一次采样。
    - **窗口裁剪**：离机器人当前格超过 n/2 的点直接丢弃（默认 n=64 @0.15 m → ±4.8 m，
      大于相机 max_distance=2 m），所以内存是固定的 O(envs * n^2)，走多远都不会膨胀。
    - **世界格 key 校验**：地址被另一个世界格复用（走远之后再折返）时，格子里存的是
      旧地形；采样时用 key 比对，对不上就当“未知”，绝不返回错位的高度。
    """

    # key = col * KEY_MUL + row，要求 |row| < 4096（@0.15 m 即 ±614 m），int32 不溢出
    KEY_MUL = 8192
    KEY_UNKNOWN = torch.iinfo(torch.int32).min

    def __init__(self, num_envs, resolution=0.15, window_side=64, device="cuda:0", fusion="nearest"):
        assert window_side % 2 == 0, "window_side 必须为偶数，保证窗口以机器人所在格为中心"
        self.fusion = fusion  # "nearest"：取离格中心最近的点；"mean"：格内全点平均
        self.resolution = float(resolution)
        self.n = int(window_side)
        self.half = self.n // 2
        num_cells = self.n * self.n
        # z：世界系命中高度（米），nan = 未知；key：该地址当前存放的世界格编号
        self.z = torch.full((num_envs, num_cells), float("nan"), device=device)
        self.key = torch.full((num_envs, num_cells), self.KEY_UNKNOWN, dtype=torch.int32, device=device)
        # d：该格当前高度取自“离格中心多远的命中点”（米²），用于挑选代表性样本
        self.d = torch.full((num_envs, num_cells), float("inf"), device=device)
        # cnt：mean 融合模式下该格已有的累计点数（用于跨帧递增平均）
        self.cnt = torch.zeros((num_envs, num_cells), device=device)

    def _cell_xy(self, x_w, y_w):
        col = torch.round(x_w / self.resolution).long()
        row = torch.round(y_w / self.resolution).long()
        addr = col.remainder(self.n) * self.n + row.remainder(self.n)
        key = (col * self.KEY_MUL + row).to(torch.int32)
        return col, row, addr, key

    def write(self, points_w, valid, base_pos):
        """把本帧命中点写进世界格。

        融合规则：每格保留“离格中心最近”的命中点高度（同距离取均值），不再取
        “格内最高面”。原因：teacher 真值是从格中心正上方投射的高度，而斜视命中点
        会落在格内任意位置；取 max 等价于把台阶/沟沿立面高度当成整格高度，且随累积
        帧数单调抬升（诊断里 0~1 步 MAE 3.6 cm、>30 步 35 cm），所以裁剪“代表性样本”
        比“取最高”更贴近真值口径。
        """
        x_hit, y_hit, z_hit = points_w[..., 0], points_w[..., 1], points_w[..., 2]
        col, row, addr, key = self._cell_xy(x_hit, y_hit)
        # 只写“机器人所在格 ±n/2 窗口”内的点：窗口外的点一旦写入就会和别的世界格撞地址
        center_col = torch.round(base_pos[:, 0] / self.resolution).long()[:, None]
        center_row = torch.round(base_pos[:, 1] / self.resolution).long()[:, None]
        valid = (
            valid
            & torch.isfinite(z_hit)
            & ((col - center_col).abs() <= self.half)
            & ((row - center_row).abs() <= self.half)
        )
        # 命中点到所属格中心的平面距离平方（世界格中心 = (col*res, row*res)）
        cx = col.to(z_hit.dtype) * self.resolution
        cy = row.to(z_hit.dtype) * self.resolution
        d2 = (x_hit - cx) ** 2 + (y_hit - cy) ** 2
        # 无效点统一压到地址 0，并用 inf / KEY_UNKNOWN 兜底，保证只被有效点改写
        addr = torch.where(valid, addr, torch.zeros_like(addr))
        d_src = torch.where(valid, d2, torch.full_like(d2, float("inf")))
        z_src = torch.where(valid, z_hit, torch.zeros_like(z_hit))
        key_src = torch.where(valid, key, torch.full_like(key, self.KEY_UNKNOWN))
        d_min = torch.full_like(self.d, float("inf")).scatter_reduce_(1, addr, d_src, reduce="amin")
        # 每个格只统计“离格中心最近”的那批点，对其高度取均值（抑制深度噪声）
        take = d_src <= d_min.gather(1, addr) + 1e-6
        z_sum = torch.zeros_like(self.z).scatter_add_(
            1, addr, torch.where(take, z_src, torch.zeros_like(z_src))
        )
        cnt = torch.zeros_like(self.z).scatter_add_(1, addr, take.to(self.z.dtype))
        hit = torch.isfinite(d_min) & (cnt > 0)
        key_new = torch.full_like(self.key, self.KEY_UNKNOWN).scatter_reduce_(
            1, addr, key_src, reduce="amax"
        )
        if self.fusion == "mean":
            # 全点平均：格内所有命中点等权（本帧先算均值，再与历史按点数加权合并）
            z_sum_all = torch.zeros_like(self.z).scatter_add_(1, addr, z_src)
            cnt_all = torch.zeros_like(self.z).scatter_add_(1, addr, valid.to(self.z.dtype))
            z_new = z_sum_all / cnt_all.clamp(min=1.0)
            n_new = cnt_all
            d_new = d_min
            same_key = self.key == key_new
            n_old = torch.where(same_key, self.cnt, torch.zeros_like(self.cnt))
            z_old = torch.where(torch.isnan(self.z) | ~same_key, z_new, self.z)
            z_merge = (z_old * n_old + z_new * n_new) / (n_old + n_new).clamp(min=1.0)
        else:
            z_new = z_sum / cnt.clamp(min=1.0)
            n_new = cnt
            d_new = d_min
            same_key = self.key == key_new
            z_merge = z_new
        same_cell = hit & (self.key == key_new)  # 同一个世界格
        other_cell = hit & (self.key != key_new)  # 地址被新世界格接管：整体覆盖
        if self.fusion == "mean":
            take_new = other_cell | same_cell
            z_use = torch.where(same_cell, z_merge, z_new)
            n_use = torch.where(same_cell, n_new + self.cnt, n_new)
            self.z = torch.where(take_new, z_use, self.z)
            self.cnt = torch.where(take_new, n_use, self.cnt)
            self.d = torch.where(take_new, d_new, self.d)
            self.key = torch.where(hit, key_new, self.key)
            return
        # 同格只在“新证据更靠近格中心”时才覆盖，避免累积把格子越抬越高
        better = same_cell & (torch.isnan(self.z) | (d_new < self.d))
        self.z = torch.where(other_cell | better, z_merge, self.z)
        self.d = torch.where(other_cell | better, d_new, self.d)
        self.key = torch.where(hit, key_new, self.key)

    def sample(self, x_w, y_w):
        """在给定的世界坐标上取高度，返回 (z_w, known)；key 不匹配/未写入都算未知。"""
        _, _, addr, key = self._cell_xy(x_w, y_w)
        z = torch.gather(self.z, 1, addr)
        key_stored = torch.gather(self.key, 1, addr)
        known = (key_stored == key) & torch.isfinite(z)
        return z, known

    def reset(self, env_ids: Sequence[int] | None = None):
        ids = slice(None) if env_ids is None else env_ids
        self.z[ids] = float("nan")
        self.key[ids] = self.KEY_UNKNOWN
        self.d[ids] = float("inf")
        self.cnt[ids] = 0.0


class heightmap_recon(ManagerTermBase):
    """观测项：本帧深度图融合进世界系记忆后，输出 teacher 口径的 132 维高程图。

    输出 ``[num_envs, 2 * num_cells]``：
    - ``[:, :num_cells]``  高程值 = clip(base_z - z_hit - 0.3, -1, 1)；未知格填 0
      （0 恰好等于“平地在底座下方 0.3 m”的取值，是合理的先验，也是 teacher 最常见的值）
    - ``[:, num_cells:]``  已知掩码（1=有观测，0=未知），让学生能区分“平地”和“没看到”

    位姿用的是仿真真值（``root_pos_w`` 的位置 + 其偏航），与 teacher 的
    attach_yaw_only 射线起点一致：offset 只作用于射线起点，不影响 pos_w。

    训练期随机化（模拟真机部署的重建延迟）
    --------------------------------------
    真机上深度图曝光 + 反投影 + 体素融合都需要时间，策略拿到的高程图总是“旧的”，
    而仿真里这一帧深度和这一帧位姿是严格同步的 —— 直接拿仿真重建图训练出来的策略
    在真机上会遇到没见过的输入分布。因此本 term 支持三个训练期参数：
    - ``delay_steps``：最大滞后步数，把最近若干帧的输出存成环形缓冲；
    - ``delay_prob``：每步每个 env 以该概率取一个 1..delay_steps 的随机滞后，
      其余情况用当前帧（保证 teacher 对齐的即时分支仍存在）；
    - ``height_noise``：只在已知格上加的高斯噪声（米），模拟深度量化/位姿误差。
    play/eval 时把这三项置 0 即退回严格同步的重建。
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = cfg.params
        # 相机：RayCasterCamera。场景里叫 depth_camera
        self.camera = env.scene[params["sensor_cfg"].name]
        self.robot = env.scene[params["asset_cfg"].name]
        self.max_distance = float(self.camera.cfg.max_distance)
        self.height_offset = float(params["height_offset"])
        self.clip_range = tuple(params["clip_range"])
        self.grid = TeacherHeightGrid(
            params["grid_size"],
            params["grid_resolution"],
            device=self.device,
            # 必须与场景里 height_scanner 的 offset 一致：真值 scan 的栅格中心在
            # base + offset 处，重建栅格若留在 base 中心就会整体错开 offset（平地上
            # 看不出来，遇沟/台则起跳时机全错）。默认 0 保持与旧口径兼容。
            offset=tuple(params.get("grid_offset", (0.0, 0.0))),
        )
        self.map = WorldVoxelHeightMap(
            self.num_envs, params["grid_resolution"], params["voxel_window_side"], device=self.device
        )
        # 相机最远点必须落在环形窗口内，否则合法观测会被当成“太远”丢掉
        need = 2.0 * (self.max_distance + max(self.grid.size))
        have = params["voxel_window_side"] * params["grid_resolution"]
        assert have >= need, f"voxel_window_side*res={have:.2f} m 太小，至少要 {need:.2f} m"
        # reset 后的第一帧深度图还是“上一条命”的（sensor 还没刷新），跳过写入避免污染新地图
        self._skip_write = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # 调试可视化（play 时用）：把重建出的地形面直接画在世界系里，和真实地形叠在一起对照
        self.debug_vis = bool(params.get("debug_vis", False))
        self._markers: VisualizationMarkers | None = None
        # 训练期随机化：重建延迟 + 高度噪声（见类 docstring）。默认全 0 = 严格同步重建
        self.max_delay = int(params.get("delay_steps", 0))
        self.delay_prob = float(params.get("delay_prob", 0.0))
        self.height_noise = float(params.get("height_noise", 0.0))
        self._delay_buf: torch.Tensor | None = (
            torch.zeros(self.num_envs, self.max_delay + 1, 2 * self.grid.num, device=self.device)
            if self.max_delay > 0
            else None
        )  # [num_envs, max_delay+1, 2*num_cells]
        self._delay_head = 0  # 环形缓冲写指针（所有 env 共用同一帧号）
        # 每个 env 自 reset 后已积累的帧数：滞后步数不能超过它，否则会读到上一条命的空帧
        self._delay_valid = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    # 色带：value 越小 = 地形越高（凸起/台阶，红），≈0.1 = 平地（绿），越大 = 坑/更低（蓝）
    _VIS_COLORS = (
        (0.85, 0.10, 0.10),
        (0.95, 0.45, 0.10),
        (0.95, 0.80, 0.10),
        (0.20, 0.80, 0.20),
        (0.10, 0.75, 0.75),
        (0.10, 0.40, 0.85),
        (0.20, 0.10, 0.85),
    )

    def _visualize(self, x_w: torch.Tensor, y_w: torch.Tensor, z_w: torch.Tensor, known: torch.Tensor, value: torch.Tensor):
        """把有观测的格子按“真实世界位置 + 重建高度”画成小球，未知格不画（避免用填充值误导）。"""
        if self._markers is None:
            self._markers = VisualizationMarkers(
                VisualizationMarkersCfg(
                    prim_path="/Visuals/ReconHeightmap",
                    markers={
                        f"bin{i}": sim_utils.SphereCfg(
                            radius=0.035,
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
                        )
                        for i, color in enumerate(self._VIS_COLORS)
                    },
                )
            )
        nbins = len(self._VIS_COLORS)
        t = (torch.clamp(value, -1.0, 1.0) + 1.0) * 0.5 * (nbins - 1)
        idx = t.round().long()
        pts = torch.stack([x_w, y_w, z_w], dim=-1)  # [num_envs, cells, 3]
        self._markers.visualize(translations=pts[known], marker_indices=idx[known])

    def reset(self, env_ids: Sequence[int] | None = None):
        ids = slice(None) if env_ids is None else env_ids
        self.map.reset(env_ids)
        self._skip_write[ids] = True
        # 延迟缓冲里同一 env 的旧帧属于上一条命，清掉有效帧计数即可（读到就会退化成当前帧）
        self._delay_valid[ids] = 0

    def _apply_delay_and_noise(self, out: torch.Tensor) -> torch.Tensor:
        """把当前帧写入延迟缓冲，再按随机滞后取回；最后给已知格叠加高度噪声。

        ``out`` 为 ``[num_envs, 2*num_cells]``（前一半高度、后一半已知掩码），
        滞后是“整帧”滞后：高度和掩码一起取旧帧，语义才是真机上那一帧观测。
        """
        num_cells = out.shape[-1] // 2
        if self.max_delay > 0:
            head = self._delay_head
            self._delay_buf[:, head] = out
            self._delay_head = (head + 1) % (self.max_delay + 1)
            # 有效滞后上限：不能超过该 env 自 reset 以来写入的帧数
            self._delay_valid = torch.clamp(self._delay_valid + 1, max=self.max_delay + 1)
            hi = torch.minimum(self._delay_valid - 1, torch.full_like(self._delay_valid, self.max_delay))
            # delay_prob 决定这一步是“用旧帧”还是“用当前帧”，滞后步数在 1..hi 内均匀取
            rnd_delay = torch.randint(1, self.max_delay + 1, (self.num_envs,), device=out.device)
            use_old = (torch.rand(self.num_envs, device=out.device) < self.delay_prob) & (hi > 0)
            delay = torch.where(use_old, torch.minimum(rnd_delay, hi.clamp(min=1)), torch.zeros_like(hi))
            # 当前帧就写在 head 上，滞后 d 帧 = (head - d) % (max_delay + 1)
            idx = (head - delay).remainder(self.max_delay + 1)
            out = self._delay_buf.gather(1, idx.view(-1, 1, 1).expand(-1, 1, out.shape[-1])).squeeze(1)
        if self.height_noise > 0.0:
            value, known = out[:, :num_cells], out[:, num_cells:]
            noise = torch.randn_like(value) * self.height_noise
            # 只在已知格加噪声：未知格的 0 是“没看到”的填充值，不该被扰动
            value = torch.where(known > 0, value + noise, value)
            out = torch.cat([value, known], dim=-1)
        return out

    def __call__(
        self,
        env,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        height_offset: float,
        grid_size: tuple,
        grid_resolution: float,
        voxel_window_side: int,
        clip_range: tuple,
        grid_offset: tuple = (0.0, 0.0),
        debug_vis: bool = False,
        delay_steps: int = 0,
        delay_prob: float = 0.0,
        height_noise: float = 0.0,
    ):
        with torch.no_grad():
            base_pos = self.robot.data.root_pos_w
            base_yaw = euler_xyz_from_quat(self.robot.data.root_quat_w)[2]
            # 命中点：用深度图反投影得到（相机位姿 + 射线方向 + distance_to_camera）。
            # 不用 sensor 的 ray_hits_w 属性：ray_caster_camera 里它被整体重新赋值
            # （self.ray_hits_w = raycast_mesh(...)），一旦某一步只有部分 env 被 reset 更新，
            # 它的第一维就变成“本次更新的 env 数”（例如 4 个 env 里 2 个 reset -> (2, rays, 3)），
            # 与 camera.data.pos_w 的 (num_envs, 3) 对不上。data.output 是按 env_ids 写入的固定
            # 缓冲，维度恒为 (num_envs, H, W, 1)；而且这样走的就是“深度图 + 位姿”，与真机口径一致。
            depth = self.camera.data.output["distance_to_camera"].reshape(self.num_envs, -1)
            dirs = self.camera.ray_directions
            num_rays = dirs.shape[-2]
            assert depth.shape[1] == num_rays, (
                f"深度图元素数 {depth.shape[1]} 与射线数 {num_rays} 不一致 "
                f"(image_shape={self.camera.image_shape})"
            )
            if dirs.shape[0] != self.num_envs:
                dirs = dirs.expand(self.num_envs, -1, -1)
            quat_w = self.camera.data.quat_w_world[:, None, :].expand(-1, num_rays, -1).reshape(-1, 4)
            dirs_w = quat_apply(quat_w, dirs.reshape(-1, 3)).view(self.num_envs, num_rays, 3)
            points_w = self.camera.data.pos_w[:, None, :] + dirs_w * depth[..., None]
            # depth_clipping_behavior='max'：未命中或超出 max_distance 的射线深度被裁到 max_distance
            valid = depth < self.max_distance - 1.0e-4
            valid = valid & ~self._skip_write[:, None]
            self._skip_write[:] = False

            self.map.write(points_w, valid, base_pos)

            # 输出时才采样：把 132 个格中心从 base yaw 系变换到世界系，再查体素图。
            # teacher 的 height_scanner 是 attach_yaw_only，命中点 = pos_w + R(+yaw) @ 栅格偏移，
            # 所以 base->world 必须用 +yaw（世界->base 才是 -yaw，见 diag 脚本的参考实现）。
            cy, sy = torch.cos(base_yaw)[:, None], torch.sin(base_yaw)[:, None]
            x_w = base_pos[:, 0:1] + cy * self.grid.cell_x - sy * self.grid.cell_y
            y_w = base_pos[:, 1:2] + sy * self.grid.cell_x + cy * self.grid.cell_y
            z_w, known = self.map.sample(x_w, y_w)

            # 与 teacher 完全同口径：pos_w_z - hit_z - 0.3，再 clip
            value = torch.clip(base_pos[:, 2:3] - z_w - self.height_offset, self.clip_range[0], self.clip_range[1])
            value = torch.where(known, value, torch.zeros_like(value))
            if self.debug_vis:
                self._visualize(x_w, y_w, z_w, known, value)
        out = torch.cat([value, known.float()], dim=-1)
        # 训练期：整帧随机滞后 + 已知格高度噪声，让策略适应真机上“旧的高程图”
        if self.max_delay > 0 or self.height_noise > 0.0:
            out = self._apply_delay_and_noise(out)
        return out
