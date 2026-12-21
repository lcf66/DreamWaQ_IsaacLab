from __future__ import annotations

import torch
from typing import TYPE_CHECKING
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.assets import Articulation
from isaaclab.utils.math  import euler_xyz_from_quat, wrap_to_pi, quat_apply, quat_apply_yaw as native_quat_apply_yaw, quat_conjugate as native_quat_conjugate, quat_from_angle_axis, quat_mul, quat_rotate_inverse
from unitree_rl_lab.parkour_isaaclab.envs.mdp.parkours import ParkourEvent , WalkEvent
from unitree_rl_lab.parkour_isaaclab.envs.mdp.observations import WalkObservations
from unitree_rl_lab.parkour_isaaclab.envs.mdp.parkour_actions import WalkDelayedJointPositionAction
from unitree_rl_lab.parkour_isaaclab.envs.mdp.parkour_actions import AliengoDelayedJointPositionAction
from collections.abc import Sequence

if TYPE_CHECKING:
    from unitree_rl_lab.parkour_isaaclab.envs import ParkourManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg

import cv2
import numpy as np 

class reward_feet_edge(ManagerTermBase):
    """惩罚“脚踩在地形棱线（台阶/踏石/栏架的边缘像素）上”。

    该奖励在配置里以 **负权重** 使用（weight=-1.0），因此返回值越大，扣分越多。
    返回值 = 处于棱线像素上的脚的数量（最多 4），再乘以地形等级门控。
    """

    def __init__(self, cfg: RewardTermCfg, env: ParkourManagerBasedRLEnv):
        super().__init__(cfg, env)
        # 接触力传感器（配置中为 contact_forces，body_names=".*_foot"）
        self.contact_sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        # 机器人刚体（用于读取四个脚的世界坐标）
        self.asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        # 保存两份 SceneEntityCfg，__call__ 里要用它们解析出的 body_ids
        self.sensor_cfg = cfg.params["sensor_cfg"]
        self.asset_cfg = cfg.params["asset_cfg"]
        # ParkourEvent 负责课程学习，这里主要用它取当前 terrain_levels（地形难度等级）
        self.parkour_event: ParkourEvent =  env.parkour_manager.get_term(cfg.params["parkour_name"])
        # 躯干 body id（本类中实际未使用，保留以备调试）
        self.body_id = self.contact_sensor.find_bodies('base')[0]
        # 高度图水平分辨率：一个像素 = horizontal_scale 米（本项目为 0.08 m）
        self.horizontal_scale = env.scene.terrain.cfg.terrain_generator.horizontal_scale
        # 单个子地形块的尺寸（本项目为 16.0 m × 4.0 m）
        size_x, size_y = env.scene.terrain.cfg.terrain_generator.size
        # 世界坐标 → 全局像素索引的平移量：
        # 地形原点在世界坐标的 (-rows_offset, -cols_offset) 处，
        # 所以 world_x + rows_offset 就得到“从整张地形左边缘算起”的正坐标。
        self.rows_offset = (size_x * env.scene.terrain.cfg.terrain_generator.num_rows/2)
        self.cols_offset = (size_y * env.scene.terrain.cfg.terrain_generator.num_cols/2)
        # x_edge_maskes: 形状 (num_rows, num_cols, width_pixels, length_pixels) 的 0/1 棱线掩膜，
        # 由 convert_height_field_to_mesh 生成（move_x != 0 的像素，即 x 方向有落差的棱线）。
        # 这里把它重排成一张整图 (total_width_pixels, total_length_pixels) 以便直接按像素索引查表。
        total_x_edge_maskes = torch.from_numpy(self.parkour_event.terrain.terrain_generator_class.x_edge_maskes).to(device = self.device)
        self.x_edge_masks_tensor = total_x_edge_maskes.permute(0, 2, 1, 3).reshape(
            env.scene.terrain.terrain_generator_class.total_width_pixels, env.scene.terrain.terrain_generator_class.total_length_pixels
        )

    def __call__(
        self,
        env: ParkourManagerBasedRLEnv,        
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        parkour_name: str,
        ) -> torch.Tensor:
        # 1) 四只脚的世界坐标 (N, 4, 3) 中的 x / y，映射到“整张地形图”的像素索引。
        #    注意：这里用的是连续全局像素映射（world/scale 后直接取整），
        #    每跨过一个子地形块会累积 +1 像素（0.08 m）的偏差，奖励 plant 里已改为按 (row, col) 分段计算。
        feet_pos_x = ((self.asset.data.body_state_w[:, self.asset_cfg.body_ids ,0] + self.rows_offset)
                      /self.horizontal_scale).round().long() 
        feet_pos_y = ((self.asset.data.body_state_w[:, self.asset_cfg.body_ids ,1] + self.cols_offset)
                      /self.horizontal_scale).round().long() 
        # 防止越界（机器人可能走出地形边缘）
        feet_pos_x = torch.clip(feet_pos_x, 0, self.x_edge_masks_tensor.shape[0]-1)
        feet_pos_y = torch.clip(feet_pos_y, 0, self.x_edge_masks_tensor.shape[1]-1)
        # 2) 查表：每只脚落点像素是否为棱线像素（bool, (N, 4)）
        feet_at_edge = self.x_edge_masks_tensor[feet_pos_x, feet_pos_y]
        # 3) 接触判定。net_forces_w_history 第 0 帧为最新、最后 1 帧为上一物理步；
        #    用“当前 OR 上一步”做滤波，避免脚刚触地/刚离地时因单帧抖动漏判。
        contact_forces = self.contact_sensor.data.net_forces_w_history[:, 0, self.sensor_cfg.body_ids] #(N, 4, 3)
        previous_contact_forces = self.contact_sensor.data.net_forces_w_history[:, -1, self.sensor_cfg.body_ids] # N, 4, 3
        contact = torch.norm(contact_forces, dim=-1) > 2.  # 合力 > 2 N 视为接触
        last_contacts = torch.norm(previous_contact_forces, dim=-1) > 2.
        contact_filt = torch.logical_or(contact, last_contacts) 
        # 4) “在棱线上 且 有接触”的脚才算违规
        self.feet_at_edge = contact_filt & feet_at_edge
        # 5) 统计违规脚数；terrain_levels > 3 才启用（低难度地形不施加该惩罚，
        #    避免早期学习阶段被边缘惩罚干扰）。配置中该奖励权重为负，故这是惩罚项。
        rew = (self.parkour_event.terrain.terrain_levels > 3) * torch.sum(self.feet_at_edge, dim=-1)
        ## 以下为调试用：把棱线掩膜画出来，并把四脚位置叠加显示，便于核对像素索引是否对齐
        # origin = self.x_edge_masks_tensor.detach().cpu().numpy().astype(np.uint8) * 255
        # cv2.imshow('origin',origin)
        # origin[feet_pos_x.detach().cpu().numpy(), feet_pos_y.detach().cpu().numpy()] -= 100
        # cv2.imshow('feet_edge',origin)
        # cv2.waitKey(1)
        return rew

def reward_torques(
    env: ParkourManagerBasedRLEnv,        
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor: 
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.applied_torque), dim=1)

def reward_joint_vel(
    env: ParkourManagerBasedRLEnv,        
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor: 
    """无条件关节速度平方惩罚（论文 Eq.15 的 joint velocity 项）。

    与 ``reward_dof_vel``（仅在命令≈0 时启用）不同，本项在任何命令下都惩罚
    ‖q̇‖²，用于课程退火阶段抑制过大的关节速度。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_vel), dim=1)

def reward_hip_pos(
    env: ParkourManagerBasedRLEnv,        
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor: 
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]), dim=1)

def reward_ang_vel_xy(
    env: ParkourManagerBasedRLEnv,        
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor: 
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b[:,:2]), dim=1)

class reward_action_rate(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ParkourManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        self.previous_actions = torch.zeros(env.num_envs, 2,  asset.num_joints, dtype= torch.float ,device=self.device)
        
    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self.previous_actions[env_ids, 0,:] = 0.
        self.previous_actions[env_ids, 1,:] = 0.

    def __call__(
        self,
        env: ParkourManagerBasedRLEnv,        
        asset_cfg: SceneEntityCfg,
        ) -> torch.Tensor:
        self.previous_actions[:, 0, :] = self.previous_actions[:, 1, :]
        self.previous_actions[:, 1, :] = env.action_manager.get_term('joint_pos').raw_actions
        return torch.norm(self.previous_actions[:, 1, :] - self.previous_actions[:,0,:], dim=1)
    
class reward_action_smoothness(ManagerTermBase):
    """动作平滑性惩罚（论文 Eq.15 smoothness）：二阶差分 ‖a_t − 2a_{t−1} + a_{t−2}‖²。

    与 ``reward_action_smoothness_1/2`` 不同，本实现基于 ``DelayedJointPositionAction``
    的 raw_actions（配合自己的三帧缓冲），不依赖 ``WalkDelayedJointPositionAction`` 的
    ``joint_pos_target`` 等字段，因此兼容本任务的 ``ActionsCfg``。
    """

    def __init__(self, cfg: RewardTermCfg, env: ParkourManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        # 三帧原始动作缓冲：[:, 0]=a_{t-2}, [:, 1]=a_{t-1}, [:, 2]=a_t
        self.previous_actions = torch.zeros(
            env.num_envs, 3, asset.num_joints, dtype=torch.float, device=self.device
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self.previous_actions[env_ids] = 0.0

    def __call__(
        self,
        env: ParkourManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
    ) -> torch.Tensor:
        self.previous_actions[:, 0, :] = self.previous_actions[:, 1, :]
        self.previous_actions[:, 1, :] = self.previous_actions[:, 2, :]
        self.previous_actions[:, 2, :] = env.action_manager.get_term('joint_pos').raw_actions
        second_order = (
            self.previous_actions[:, 2, :]
            - 2.0 * self.previous_actions[:, 1, :]
            + self.previous_actions[:, 0, :]
        )
        return torch.sum(torch.square(second_order), dim=1)

class reward_dof_acc(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ParkourManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        self.previous_joint_vel = torch.zeros(env.num_envs, 2,  asset.num_joints, dtype= torch.float ,device=self.device)
        self.dt = env.cfg.decimation * env.cfg.sim.dt

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self.previous_joint_vel[env_ids, 0,:] = 0.
        self.previous_joint_vel[env_ids, 1,:] = 0.

    def __call__(
        self,
        env: ParkourManagerBasedRLEnv,        
        asset_cfg: SceneEntityCfg,
        ) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        self.previous_joint_vel[:, 0, :] = self.previous_joint_vel[:, 1, :]
        self.previous_joint_vel[:, 1, :] = asset.data.joint_vel
        return torch.sum(torch.square((self.previous_joint_vel[:, 1, :] - self.previous_joint_vel[:,0,:]) / self.dt), dim=1)
        
def reward_lin_vel_z(
    env: ParkourManagerBasedRLEnv,        
    parkour_name:str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor: 
    parkour_event: ParkourEvent =  env.parkour_manager.get_term(parkour_name)
    terrain_names = parkour_event.env_per_terrain_name
    asset: Articulation = env.scene[asset_cfg.name]
    rew = torch.square(asset.data.root_lin_vel_b[:, 2])
    rew[(terrain_names !='parkour_flat')[:,-1]] *= 0.5
    return rew

def reward_walk_lin_vel_z(
    env: ParkourManagerBasedRLEnv,        
    parkour_name:str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor: 
    parkour_event: ParkourEvent =  env.parkour_manager.get_term(parkour_name)
    asset: Articulation = env.scene[asset_cfg.name]
    commands = env.command_manager.get_command('base_velocity')
    # Penalize z axis base linear velocity
    reward=torch.square(asset.data.root_lin_vel_b[:, 2])
    reward*= (torch.norm(commands[:, :3], dim=1) < 0.2+1)
    return reward

def reward_orientation(
    env: ParkourManagerBasedRLEnv,   
    parkour_name:str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor: 
    parkour_event: ParkourEvent =  env.parkour_manager.get_term(parkour_name)
    terrain_names = parkour_event.env_per_terrain_name
    asset: Articulation = env.scene[asset_cfg.name]
    rew = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    rew[(terrain_names !='parkour_flat')[:,-1]] = 0.
    return rew

def _is_step_terrain(
    env: ParkourManagerBasedRLEnv,
    parkour_name: str,
    terrain_names: Sequence[str],
) -> torch.Tensor:
    """返回当前 env 是否位于楼梯类子地形的掩码（1=楼梯，0=其它）。

    只让“四足支撑”类奖励作用于楼梯，避免影响跨越沟壑/栏架时必要的腾空动作。
    """
    parkour_event: ParkourEvent = env.parkour_manager.get_term(parkour_name)
    names = parkour_event.env_per_terrain_name[:, 0]
    mask = np.isin(names, list(terrain_names))
    return torch.from_numpy(mask).to(device=env.device, dtype=torch.float32)

class reward_feet_plant(ManagerTermBase):
    """楼梯地形上的“脚踩踏面中心”奖励（正奖励）。

    对每只脚：
        1) 先在踏面中心图上查表，得到该脚所在踏面的中心 x（-1 表示不在任何踏面上）；
        2) 要求该脚确实与踏面接触（法向力 > contact_thresh）；
        3) 用高斯核 exp(-(dx / sigma)^2) 给出 0~1 的分数，离踏面中心越近分越高。
    聚合方式：按对角步态（trot）分组
        rew = max( min(FL, RR), min(FR, RL) )
    每一组对角腿取“两只脚都踩准”的较小值，再取两组中的较大值：
    任意一组对角支撑脚同时踩在踏面中心上即可拿满分，符合 trot 的交替着地时序。

    踏面中心来自地形生成时记录的 dis_x + rand_x/2（精确值，不受高度场粗糙度影响）；
    楼梯的上行半段与下行半段都标记（中间那块 4 倍长的转接平台除外），
    因此上楼、下楼都会奖励“对角支撑脚双双踩准踏面中心”。
    查表方式与 reward_feet_edge 一致：世界坐标 -> 地形像素 -> 全局网格。

    门控：
      - 沿当前路标方向的实际前进速度 > min_speed（避免原地站桩或横着走刷分）；
      - terrain_levels > 3；
      - 只在 terrain_names 指定的地形（默认 step）上生效。
    对角对里的两只脚本身已要求接触（per_foot 含 in_contact），
    因此腾空时两组的 min 都为 0，不需要额外的支撑脚数门控。
    """

    def __init__(self, cfg: RewardTermCfg, env: ParkourManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.contact_sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        self.asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        self.parkour_event: ParkourEvent = env.parkour_manager.get_term(cfg.params["parkour_name"])
        # 显式顺序，保证“位置”和“接触力”是同一只脚
        self.foot_names = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        self.foot_ids = self.contact_sensor.find_bodies(self.foot_names)[0]
        self.foot_body_ids = self.asset.find_bodies(self.foot_names)[0]
        self.parkour_name = cfg.params["parkour_name"]
        self.terrain_names = tuple(cfg.params["terrain_names"])
        self.sigma = cfg.params["sigma"]
        self.contact_thresh = cfg.params["contact_thresh"]
        self.min_speed = cfg.params["min_speed"]

        terrain_cfg = env.scene.terrain.cfg.terrain_generator
        self.horizontal_scale = terrain_cfg.horizontal_scale
        self.size_x, self.size_y = terrain_cfg.size
        self.num_rows, self.num_cols = terrain_cfg.num_rows, terrain_cfg.num_cols
        self.rows_offset = self.size_x * self.num_rows / 2
        self.cols_offset = self.size_y * self.num_cols / 2
        generator = env.scene.terrain.terrain_generator_class
        # 每个子地形是 int(size/hs)+1 个像素，拼接后每行会多出 1 个像素，
        # 因此不能用连续的全局像素坐标，必须按 (row, col) 分段计算索引。
        self.width_pixels = int(self.size_x / self.horizontal_scale) + 1
        self.length_pixels = int(self.size_y / self.horizontal_scale) + 1
        # (num_rows, num_cols, width_pixels, length_pixels) -> (total_width, total_length)
        self.tread_center_grid = torch.from_numpy(generator.tread_center_xes).permute(0, 2, 1, 3).reshape(
            generator.total_width_pixels, generator.total_length_pixels
        ).to(device=self.device)

    def __call__(
        self,
        env: ParkourManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        parkour_name: str,
        terrain_names: Sequence[str],
        sigma: float,
        contact_thresh: float,
        min_speed: float,
        asset_cfg: SceneEntityCfg,
    ) -> torch.Tensor:
        feet_w = self.asset.data.body_state_w[:, self.foot_body_ids, :3]
        # 先定位脚落在哪块子地形（row, col），再换算成该块内的局部像素坐标
        global_x = feet_w[:, :, 0] + self.rows_offset
        global_y = feet_w[:, :, 1] + self.cols_offset
        row = torch.clamp((global_x / self.size_x).floor().long(), 0, self.num_rows - 1)
        col = torch.clamp((global_y / self.size_y).floor().long(), 0, self.num_cols - 1)
        local_px = (global_x - row * self.size_x) / self.horizontal_scale
        local_py = (global_y - col * self.size_y) / self.horizontal_scale
        idx_x = row * self.width_pixels + local_px.round().long().clamp(0, self.width_pixels - 1)
        idx_y = col * self.length_pixels + local_py.round().long().clamp(0, self.length_pixels - 1)
        center_px = self.tread_center_grid[idx_x, idx_y]
        on_tread = center_px > 0
        # 踏面中心换算回该块内的局部像素坐标，得到脚到踏面中心的水平距离（米）。
        # 踏面沿 y 方向是连续走廊，故只约束 x。
        # 注意：tread_center_xes 里存的就是“块内局部像素”（生成时记录 dis_x + rand_x/2），
        # 与 local_px 处于同一坐标帧，因此不能再减去 row * width_pixels（否则 row>=1 时
        # 距离会被放大成 row*16m，exp(-(d/sigma)^2) 直接下溢为 0）。
        # 另外踏面图在 parkour_field_to_mesh 中被贴到 [border_pixels:-border_pixels]，
        # 索引比局部像素大 border_pixels = int(0/hs)+1 = 1，这里补回这 1 个像素。
        center_local = center_px + 1.0
        dist_x = (local_px - center_local) * self.horizontal_scale
        near_center = torch.exp(-torch.square(dist_x) / (sigma**2))
        # 必须确实踩在踏面上：几何落在踏面内 且 有法向接触力
        forces_z = self.contact_sensor.data.net_forces_w_history[:, 0, self.foot_ids, 2]
        in_contact = forces_z > contact_thresh
        per_foot = near_center * on_tread * in_contact
        # foot_names 顺序为 [FL, FR, RL, RR]
        # 对角步态（trot）：{FL, RR} 与 {FR, RL} 交替支撑。
        # 每一对取“两只脚都踩准”的较小值，再取两对的较大值：
        # 任意一组对角支撑脚同时踩在踏面中心上即可拿满分，与 trot 的着地时序一致；
        # mean(四脚) 会要求 3~4 足同时支撑（变成爬行），min(前,后) 则会奖励蹦跳。
        diag_1 = torch.minimum(per_foot[:, 0], per_foot[:, 3])  # FL + RR
        diag_2 = torch.minimum(per_foot[:, 1], per_foot[:, 2])  # FR + RL
        rew = torch.maximum(diag_1, diag_2)
        # 门控：必须是在“朝当前路标方向”前进，而不是原地站着或横着走
        target_pos_rel = self.parkour_event.target_pos_rel
        target_dir = target_pos_rel / (torch.norm(target_pos_rel, dim=-1, keepdim=True) + 1e-5)
        proj_vel = torch.sum(target_dir * self.asset.data.root_vel_w[:, :2], dim=-1)
        moving = (proj_vel > min_speed).float()
        # 难度门控：与 reward_feet_edge 一致，地形等级 > 3 之后才生效。
        # 低等级（<=3）踏面宽、台阶矮，不做约束，避免早期学习阶段被“踩中心”主导。
        level_gate = (self.parkour_event.terrain.terrain_levels > 3).float()
        return rew * moving * level_gate * _is_step_terrain(env, self.parkour_name, self.terrain_names)

def reward_feet_stumble(
    env: ParkourManagerBasedRLEnv,        
    sensor_cfg: SceneEntityCfg ,
    ) -> torch.Tensor: 
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history[:,0,sensor_cfg.body_ids]
    rew = torch.any(torch.norm(net_contact_forces[:, :, :2], dim=2) >\
            4 *torch.abs(net_contact_forces[:, :, 2]), dim=1)
    return rew.float()

def reward_tracking_lin_vel(
    env: ParkourManagerBasedRLEnv,
    parkour_name : str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sigma: float = 0.25,
    ) -> torch.Tensor:
    """线速度跟踪（对齐 /home/lcf/parkour 的 tracking_lin_vel）。"""
    asset: Articulation = env.scene[asset_cfg.name]
    command_lin_vel = env.command_manager.get_command('base_velocity')[:, :2]
    lin_vel_error = torch.sum(torch.square(command_lin_vel - asset.data.root_lin_vel_b[:, :2]), dim=1)
    return torch.exp(-lin_vel_error / sigma)

def reward_tracking_goal_vel(
    env: ParkourManagerBasedRLEnv, 
    parkour_name : str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    parkour_event: ParkourEvent = env.parkour_manager.get_term(parkour_name)
    target_pos_rel = parkour_event.target_pos_rel
    target_vel = target_pos_rel / (torch.norm(target_pos_rel, dim=-1, keepdim=True) + 1e-5)
    cur_vel = asset.data.root_vel_w[:, :2]
    proj_vel = torch.sum(target_vel * cur_vel, dim=-1)
    command_vel = env.command_manager.get_command('base_velocity')[:, 0]
    # 用 |cmd| 归一化：正命令与 pro 完全一致；反向地形 cmd<0 时同样能正确判方向；
    # 原地掉头阶段 cmd≈0，不参与直线推进奖励，避免除零导致数值爆炸。
    cmd_abs = command_vel.abs()
    rew_move = torch.minimum(proj_vel, cmd_abs) / (cmd_abs + 1e-5)
    rew_move = torch.where(cmd_abs > 0.1, rew_move, torch.zeros_like(rew_move))
    # 平地等“随机命令地形”不做导航，导航奖励置零，改由 speed tracking 奖励接管
    rew_move = rew_move * (~parkour_event.is_random_cmd_terrain).float()
    return rew_move

def reward_tracking_yaw(     
    env: ParkourManagerBasedRLEnv, 
    parkour_name : str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
    parkour_event: ParkourEvent =  env.parkour_manager.get_term(parkour_name)
    asset: Articulation = env.scene[asset_cfg.name]
    q = asset.data.root_quat_w
    yaw = torch.atan2(2*(q[:,0]*q[:,3] + q[:,1]*q[:,2]),
                    1 - 2*(q[:,2]**2 + q[:,3]**2))
    rew = torch.exp(-torch.abs((parkour_event.target_yaw - yaw)))
    # 随机命令地形（平地）不使用目标点朝向，置零
    return rew * (~parkour_event.is_random_cmd_terrain).float()

def reward_track_lin_vel_xy(     
    env: ParkourManagerBasedRLEnv, 
    parkour_name : str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    
    command = env.command_manager.get_command('base_velocity')[:, :]
    lin_vel_error = torch.sum(torch.square(asset.data.root_lin_vel_b[:,0:2] - command[:,0:2]), dim=1)
    return torch.exp(-lin_vel_error/0.1) #*(1+4*torch.norm(command[:, 6:8])))

def reward_tracking_ang_vel(     
    env: ParkourManagerBasedRLEnv, 
    parkour_name : str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sigma: float = 0.1,
    ) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    
    command_ang_vel = env.command_manager.get_command('base_velocity')[:, 2]
    return torch.exp(-torch.square((asset.data.root_ang_vel_b[:, 2] - command_ang_vel))/sigma)

def reward_tracking_lin_vel_flat(
    env: ParkourManagerBasedRLEnv,
    parkour_name : str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sigma: float = 0.25,
    ) -> torch.Tensor:
    """平地（随机命令地形）的线速度跟踪；导航地形上恒为 0。

    平地取消导航后，改用原始 velocity tracking 形式：
    exp(-||v_cmd - v_xy||^2 / sigma)，命令接近 0 时同样给满分。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    parkour_event: ParkourEvent = env.parkour_manager.get_term(parkour_name)
    command_lin_vel = env.command_manager.get_command('base_velocity')[:, :2]
    lin_vel_error = torch.sum(torch.square(command_lin_vel - asset.data.root_lin_vel_b[:, :2]), dim=1)
    return torch.exp(-lin_vel_error / sigma) * parkour_event.is_random_cmd_terrain.float()

def reward_tracking_ang_vel_flat(
    env: ParkourManagerBasedRLEnv,
    parkour_name : str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sigma: float = 0.1,
    ) -> torch.Tensor:
    """平地（随机命令地形）的偏航角速度跟踪；导航地形上恒为 0。"""
    asset: Articulation = env.scene[asset_cfg.name]
    parkour_event: ParkourEvent = env.parkour_manager.get_term(parkour_name)
    command_ang_vel = env.command_manager.get_command('base_velocity')[:, 2]
    ang_vel_error = torch.square(asset.data.root_ang_vel_b[:, 2] - command_ang_vel)
    return torch.exp(-ang_vel_error / sigma) * parkour_event.is_random_cmd_terrain.float()

def reward_tracking_height(     
    env: ParkourManagerBasedRLEnv, 
    parkour_name : str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    walk_event: WalkEvent =  env.parkour_manager.get_term(parkour_name)
    # import pdb;pdb.set_trace()
    # root_state_w

    robot_root_pos_w = asset.data.root_pos_w[:, 2] - walk_event.env_origins[:, 2]
    command = env.command_manager.get_command('base_velocity')[:, :]
    return torch.exp(-torch.square((robot_root_pos_w - command[:,3]))/0.01) #/(1+4*torch.norm(command[:, 6:8])))

def _walk_motion_gate(env: ParkourManagerBasedRLEnv, commands: torch.Tensor) -> torch.Tensor:
    """步态奖励的运动门控因子（xyz 速度按各自范围归一化，幅度有界）。

    将 vx / vy / yaw 三个速度命令按命令项配置的最大绝对值归一化到 [0,1]，
    再与步频(commands[:,4])、摆腿高度(commands[:,5])相乘。这样无论速度命令
    范围设置多大，门控因子都有上界，避免高速命令下步态惩罚被过度放大而崩训；
    站立（速度/步频/摆腿高度为 0）时门控为 0，步态惩罚自动关闭。
    """
    ranges = env.command_manager.get_term("base_velocity").cfg.ranges
    vx_max = max(abs(ranges.lin_vel_x[0]), abs(ranges.lin_vel_x[1]))
    vy_max = max(abs(ranges.lin_vel_y[0]), abs(ranges.lin_vel_y[1]))
    w_max = max(abs(ranges.ang_vel[0]), abs(ranges.ang_vel[1]))
    vx_n = torch.clamp(torch.abs(commands[:, 0]) / vx_max, 0.0, 1.0)
    vy_n = torch.clamp(torch.abs(commands[:, 1]) / vy_max, 0.0, 1.0)
    w_n = torch.clamp(torch.abs(commands[:, 2]) / w_max, 0.0, 1.0)
    return vx_n * vy_n * w_n * torch.abs(commands[:, 4]) * torch.abs(commands[:, 5])*2

def reward_tracking_contacts_shaped_force(
    env: ParkourManagerBasedRLEnv, 
    parkour_name : str, 
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor: 
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    walk_action: WalkDelayedJointPositionAction =  env.action_manager.get_term('joint_pos')
    commands = env.command_manager.get_command('base_velocity')

    # 1. 计算每个足端的接触力大小（L2范数）
    # import pdb;pdb.set_trace()
    contact_forces = contact_sensor.data.net_forces_w_history[:, 0, sensor_cfg.body_ids]
    foot_forces = torch.norm(contact_forces, dim=-1) # 1. 计算足端接触力大小
    #contact_sensor.body_names
    #['base', 'FL_hip', 'FL_thigh', 'FL_calf', 'FL_foot', 'FR_hip', 'FR_thigh', 'FR_calf', 'FR_foot', 'RL_hip', 'RL_thigh', 'RL_calf', 'RL_foot', 'RR_hip', 'RR_thigh', 'RR_calf', 'RR_foot']
    # import pdb;pdb.set_trace()
    # 2. 获取期望接触状态（4个足端）
    desired_contact = walk_action.desired_contact_states # 2. 获取期望的接触状态

    reward = 0
    for i in range(4):
        # 仅对不期望接触的足端进行惩罚
        # 惩罚项 = (1 - 期望接触) × (1 - 高斯衰减项)
        # 高斯衰减项：接触力越大，衰减越小，惩罚越大
        reward += - (1 - desired_contact[:, i]) * (
                    1 - torch.exp(-1 * foot_forces[:, i] ** 2 / 100))

    return (reward / 4) * torch.abs(
        commands[:, 0] * commands[:, 1] * commands[:, 2] * commands[:, 4] * commands[:, 5]
    ) * 2

def reward_tracking_contacts_shaped_vel(     
    env: ParkourManagerBasedRLEnv, 
    parkour_name : str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    walk_action: WalkDelayedJointPositionAction =  env.action_manager.get_term('joint_pos')
    commands = env.command_manager.get_command('base_velocity')

    # 1. 计算足端速度的L2范数并重塑为(num_envs, 4)形状
    body_ids = asset.find_bodies(['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'])[0]
    # body_ids = asset.find_bodies(['FL_calf', 'FR_calf', 'RL_calf', 'RR_calf'])[0]
    #asset
    #['base', 'FL_hip', 'FR_hip', 'RL_hip', 'RR_hip', 'FL_thigh', 'FR_thigh', 'RL_thigh', 'RR_thigh', 'FL_foot', 'FR_foot', 'RL_foot', 'RR_foot', 'FL_foot', 'FR_foot', 'RL_foot', 'RR_foot']
    foot_velocities=asset.data.body_lin_vel_w[:, body_ids, :]

    # import pdb;pdb.set_trace()
    foot_velocities = torch.norm(foot_velocities, dim=2)
    desired_contact = walk_action.desired_contact_states
    reward = 0
    for i in range(4):
        # 仅对期望接触的足端进行惩罚
        # 惩罚项 = 期望接触 × (1 - 高斯衰减项)
        # 高斯衰减项：速度越大，衰减越小，惩罚越大
        reward += (- (desired_contact[:, i] * (
                    1 - torch.exp(-1 * foot_velocities[:, i] ** 2 / 100))))
    return (reward / 4) * torch.abs(
        commands[:, 0] * commands[:, 1] * commands[:, 2] * commands[:, 4] * commands[:, 5]
    ) * 2

def reward_feet_clearance_cmd_linear(
    env: ParkourManagerBasedRLEnv, 
    parkour_name : str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    walk_action: WalkDelayedJointPositionAction =  env.action_manager.get_term('joint_pos')
    walk_event: WalkEvent =  env.parkour_manager.get_term(parkour_name)
    commands = env.command_manager.get_command('base_velocity')
    # 计算摆动相位：基于脚部索引生成0-1之间的相位值
    # 公式将脚部索引映射到[0,1]区间，创建平滑的摆动模式
    phases = 1 - torch.abs(1.0 - torch.clip((walk_action.foot_indices * 2.0) - 1.0, 0.0, 1.0) * 2.0)
    # 获取脚部高度并重塑为(num_envs, num_feet)形状
    body_ids = asset.find_bodies(['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'])[0]
    # body_ids = asset.find_bodies(['FL_calf', 'FR_calf', 'RL_calf', 'RR_calf'])[0]
    # 位置：世界系 (num_envs, num_feet, 3)
    foot_positions_w = asset.data.body_pos_w[:, body_ids, :]
    # import pdb;pdb.set_trace()
    foot_height = (foot_positions_w[:, :, 2]- walk_event.env_origins[:, 2].unsqueeze(1)).view(env.num_envs, -1)# - reference_heights
    # 计算目标高度：命令值乘以相位加上2cm的脚部半径偏移
    # commands[:, 4]包含第10个命令参数（通常是离地高度命令）
    target_height = (commands[:, 5]).unsqueeze(1)  * phases + 0.02 # offset for foot radius 2cm

    # target_height*=(torch.norm(self.commands[:, :3], dim=1) > 0.2).unsqueeze(1)  #no reward for zero command

    # 计算离地高度惩罚：平方误差乘以非接触状态掩码
    # 只在脚部不期望接触地面时（摆动相）惩罚高度偏差
    rew_foot_clearance = torch.square(target_height - foot_height) * (1 - walk_action.desired_contact_states)
    # 对所有脚部的惩罚值求和
    reward = torch.sum(rew_foot_clearance, dim=1)

    return reward * torch.abs(
        commands[:, 0] * commands[:, 1] * commands[:, 2] * commands[:, 4] * commands[:, 5]
    ) * 2

def reward_raibert_heuristic(
    env: ParkourManagerBasedRLEnv, 
    parkour_name : str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    walk_action: WalkDelayedJointPositionAction =  env.action_manager.get_term('joint_pos')
    commands = env.command_manager.get_command('base_velocity')
    # 将脚部位置转换到基座坐标系（减去基座位置）
    body_ids = asset.find_bodies(['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'])[0]
    # body_ids = asset.find_bodies(['FL_calf', 'FR_calf', 'RL_calf', 'RR_calf'])[0]
    # 位置：世界系 (num_envs, num_feet, 3)
    foot_positions_w = asset.data.body_pos_w[:, body_ids, :]
    # import pdb;pdb.set_trace()
    cur_footsteps_translated = foot_positions_w - asset.data.root_pos_w.unsqueeze(1)
    # 初始化身体坐标系下的脚部位置
    footsteps_in_body_frame = torch.zeros(env.num_envs, 4, 3,device=env.device)
    # 将脚部位置旋转到身体坐标系（只考虑偏航角）
    for i in range(4):
        footsteps_in_body_frame[:, i, :] = native_quat_apply_yaw(native_quat_conjugate(asset.data.root_quat_w),
                                                            cur_footsteps_translated[:, i, :])

    
    desired_stance_width = commands[:,12:13] #*torch.exp(-torch.abs(commands[:,7:8]))# 默认站位宽度
    desired_ys_nom = torch.cat([desired_stance_width / 2, -desired_stance_width / 2, desired_stance_width / 2, -desired_stance_width / 2], dim=1)
    # desired_stance_width = 0.3# 默认站位宽度
    # desired_ys_nom = torch.tensor([desired_stance_width / 2,  -desired_stance_width / 2, desired_stance_width / 2, -desired_stance_width / 2], device=env.device).unsqueeze(0)
    
    desired_stance_length = commands[:,13:14] #*torch.exp(-torch.abs(commands[:,6:7]))# 默认站位长度
    desired_xs_nom = torch.cat([desired_stance_length / 2, desired_stance_length / 2, -desired_stance_length / 2, -desired_stance_length / 2], dim=1)
    # desired_stance_length = 0.45# 默认站位长度
    # desired_xs_nom = torch.tensor([desired_stance_length / 2,  desired_stance_length / 2, -desired_stance_length / 2, -desired_stance_length / 2], device=env.device).unsqueeze(0)
    # import pdb;pdb.set_trace()
    # raibert offsets
    # 计算Raibert偏移量：基于速度命令和步态相位
    # 生成步态相位（基于脚部索引的线性映射）
    phases = torch.abs(1.0 - (walk_action.foot_indices * 2.0)) * 1.0 - 0.5
    # 获取步频命令
    frequencies =commands[:, 4].unsqueeze(1)
    # 获取期望的x方向速度和偏航角速度
    x_vel_des = commands[:, 0:1]
    yaw_vel_des = commands[:, 2:3]
    # 计算y方向速度：基于偏航角速度和站位长度
    y_vel_des = yaw_vel_des * desired_stance_length / 2
    # 计算y方向偏移：基于相位、y速度和步频
    desired_ys_offset = phases * y_vel_des * (0.5 / (frequencies/3+2))
    desired_ys_offset[:, 2:4] *= -1# 后脚的y方向偏移取反
    # 计算x方向偏移：基于相位、x速度和步频
    desired_xs_offset = phases * x_vel_des * (0.5 / (frequencies/3+2))
    
    # 将偏移量加到标称位置上
    desired_ys_nom = desired_ys_nom + desired_ys_offset*(frequencies>0)
    desired_xs_nom = desired_xs_nom + desired_xs_offset*(frequencies>0)
    # 组合x和y坐标形成期望的脚部位置
    desired_footsteps_body_frame = torch.cat((desired_xs_nom.unsqueeze(2), desired_ys_nom.unsqueeze(2)), dim=2)
    # import pdb;pdb.set_trace()
    # 计算当前脚部位置与期望位置在xy平面上的绝对误差
    err_raibert_heuristic = torch.abs(desired_footsteps_body_frame - footsteps_in_body_frame[:, :, 0:2]) #*frequencies
    # 计算所有脚部误差的平方和
    reward = torch.sum(torch.square(err_raibert_heuristic), dim=(1, 2))
    return reward

def reward_action_smoothness_1(
    env: ParkourManagerBasedRLEnv, 
    parkour_name : str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
    walk_action: WalkDelayedJointPositionAction =  env.action_manager.get_term('joint_pos')
    # import pdb;pdb.set_trace()
    last_actions=walk_action.action_history_buf[:, -2]
    diff = torch.square(walk_action.joint_pos_target - walk_action.last_joint_pos_target)
    diff = diff * (last_actions != 0)  # ignore first step
    return torch.sum(diff, dim=1)

def reward_action_smoothness_2(
    env: ParkourManagerBasedRLEnv, 
    parkour_name : str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
    walk_action: WalkDelayedJointPositionAction =  env.action_manager.get_term('joint_pos')
    last_actions=walk_action.action_history_buf[:, -2]
    last_last_actions=walk_action.action_history_buf[:, -3]

    diff = torch.square(walk_action.joint_pos_target - 2 * walk_action.last_joint_pos_target + walk_action.last_last_joint_pos_target)
    diff = diff * (last_actions != 0)  # ignore first step
    diff = diff * (last_last_actions != 0)  # ignore second step
    return torch.sum(diff, dim=1)

def reward_feet_slip(
    env: ParkourManagerBasedRLEnv, 
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    parkour_name : str, 
    ) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]

    # 检测脚部是否与地面接触（z轴接触力大于1）
    # 1. 计算每个足端的接触力大小（L2范数）
    # 获取当前接触力
    contact_forces = contact_sensor.data.net_forces_w_history[:, 0, sensor_cfg.body_ids] #(N, 4, 3)
    contact = torch.norm(contact_forces, dim=-1) > 2.
    # 获取先前接触力
    previous_contact_forces = contact_sensor.data.net_forces_w_history[:, -1, sensor_cfg.body_ids] # N, 4, 3
    last_contacts = torch.norm(previous_contact_forces, dim=-1) > 2.
    
    # 使用逻辑或融合当前和上一时刻的接触状态，避免接触检测的抖动
    contact_filt = torch.logical_or(contact, last_contacts)
      # 1. 计算足端速度的L2范数并重塑为(num_envs, 4)形状
    body_ids = asset.find_bodies(['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot'])[0]
    # body_ids = asset.find_bodies(['FL_calf', 'FR_calf', 'RL_calf', 'RR_calf'])[0]
    foot_velocities=asset.data.body_lin_vel_w[:, body_ids, :]
    
    # 计算脚部水平速度的平方范数（x和y方向）
    foot_velocities = torch.square(torch.norm(foot_velocities[:, :, 0:2], dim=2).view(env.num_envs, -1))# 计算xy平面速度的L2范数
    # 重塑为(num_envs, num_feet)形状
    # 对处于接触状态的脚部速度进行惩罚求和
    rew_slip = torch.sum(contact_filt * foot_velocities, dim=1)
    return rew_slip

def reward_orientation_control(
    env: ParkourManagerBasedRLEnv, 
    parkour_name : str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    walk_action: WalkDelayedJointPositionAction =  env.action_manager.get_term('joint_pos')
    # import pdb;pdb.set_trace()
    walk_observations:WalkObservations = env.observation_manager.cfg.policy.extreme_parkour_observations.func
    # print(dir(env.observation_manager))
    commands = env.command_manager.get_command('base_velocity')

    # 提取滚转和俯仰命令（命令向量的第11和12个元素）
    roll_pitch_commands = commands[:, 6:8]
    # 根据俯仰命令创建俯仰四元数（绕x轴旋转）
    quat_roll = quat_from_angle_axis(-roll_pitch_commands[:, 1],# 俯仰角度（取负号以匹配命令方向）
                                        torch.tensor([1, 0, 0], dtype=torch.float,device=env.device))# x轴
    # 根据滚转命令创建滚转四元数（绕y轴旋转）
    quat_pitch = quat_from_angle_axis(-roll_pitch_commands[:, 0],# 滚转角度（取负号以匹配命令方向）
                                        torch.tensor([0, 1, 0],dtype=torch.float,device=env.device))# y轴
    # 将滚转和俯仰四元数相乘，得到期望的基座朝向四元数
    desired_base_quat = quat_mul(quat_roll, quat_pitch)
    # 将重力向量转换到期望基座坐标系下
    desired_projected_gravity = quat_rotate_inverse(desired_base_quat, walk_observations.gravity_vec)

    # projected_gravity_b=quat_rotate_inverse(asset.data.root_quat_w, walk_observations.gravity_vec)
    # 计算当前投影重力与期望投影重力在xy平面上的平方误差
    # import pdb;pdb.set_trace()
    return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2] - desired_projected_gravity[:, :2]), dim=1)
    # return torch.sum(torch.square(-projected_gravity_b[:, :2] - desired_projected_gravity[:, :2]), dim=1)

def reward_walk_hip_pos(
    env: ParkourManagerBasedRLEnv,        
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor: 
    asset: Articulation = env.scene[asset_cfg.name]
    commands = env.command_manager.get_command('base_velocity')

    hip_pos_error=torch.sum(torch.square((asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids])), dim=1)*(commands[:, 4]<=0)*(commands[:, 5]<=0)*4 #*torch.norm(commands[:, :3], dim=1)
    return torch.exp(-hip_pos_error/0.1) 

def reward_dof_vel(
    env: ParkourManagerBasedRLEnv, 
    parkour_name : str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    commands = env.command_manager.get_command('base_velocity')

    # Penalize dof velocities
    
    reward= torch.sum(torch.square(asset.data.joint_vel), dim=1)
    reward*= torch.norm(commands[:, 0]) < 0.1
    reward*= torch.norm(commands[:, 1]) < 0.1
    reward*= torch.norm(commands[:, 2]) < 0.1
    return reward

class reward_delta_torques(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ParkourManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        self.previous_torque = torch.zeros(env.num_envs, 2,  self.asset.num_joints, dtype= torch.float ,device=self.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self.previous_torque[env_ids, 0,:] = 0.
        self.previous_torque[env_ids, 1,:] = 0.

    def __call__(
        self,
        env: ParkourManagerBasedRLEnv,        
        asset_cfg: SceneEntityCfg,
        ) -> torch.Tensor:
        self.previous_torque[:, 0, :] = self.previous_torque[:, 1, :]
        self.previous_torque[:, 1, :] = self.asset.data.applied_torque
        return torch.sum(torch.square((self.previous_torque[:, 1, :] - self.previous_torque[:,0,:])), dim=1)

def reward_collision(
    env: ParkourManagerBasedRLEnv, 
    sensor_cfg: SceneEntityCfg ,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history[:,0,sensor_cfg.body_ids]
    # import pdb;pdb.set_trace()
    return torch.sum(1.*(torch.norm(net_contact_forces, dim=-1) > 0.1), dim=1)


def reward_calf_collision(
    env: ParkourManagerBasedRLEnv, 
    sensor_cfg: SceneEntityCfg ,
) -> torch.Tensor:
    """专门惩罚 calf（小腿）关节接触地面的奖励函数
    
    该函数会检测所有 calf 身体部位与地面的接触，并返回惩罚值。
    当任何一个 calf 部位有接触时，就会给予惩罚。
    
    Args:
        env: 强化学习环境
        sensor_cfg: 接触传感器配置，应该只包含 calf 相关的 body 名称
    
    Returns:
        惩罚值张量，形状为 (num_envs,)
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history[:,0,sensor_cfg.body_ids]
    
    # 计算每个 calf 部位是否有接触（力的范数大于阈值）
    contact_flags = torch.norm(net_contact_forces, dim=-1) > 0.1
    
    # 统计每个环境中有多少个 calf 部位发生了接触
    return torch.sum(1.*contact_flags, dim=1)


def reward_energy(
    env: ParkourManagerBasedRLEnv,        
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor: 
    asset: Articulation = env.scene[asset_cfg.name]
    qvel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    qfrc = asset.data.applied_torque[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)

def reward_energy_substeps(
    env: ParkourManagerBasedRLEnv,        
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor: 
    """ 惩罚子步骤能量消耗（对齐 /home/lcf/parkour 的 substep_torques/substep_dof_vel）。 """
    # (n_envs, n_substeps, n_dofs) 平方和 -> (n_envs, n_substeps) 平均 -> (n_envs,)
    return torch.mean(torch.sum(torch.square(env.substep_torques * env.substep_dof_vel), dim=-1), dim=-1)

def reward_stand_still(
    env: ParkourManagerBasedRLEnv, 
    parkour_name : str, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
    """ 在零命令时惩罚运动（对齐 /home/lcf/parkour 的 stand_still）。 """
    asset: Articulation = env.scene[asset_cfg.name]
    commands = env.command_manager.get_command('base_velocity')
    # 原版最后一因子写作 torch.abs(commands[:, 2] < 0.2)，对布尔取 abs 等价于保留原值
    return (
        torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
        * (torch.norm(commands[:, :2], dim=1) < 0.1)
        * (commands[:, 2] < 0.2).float()
    )

def reward_lazy_stop(
    env: ParkourManagerBasedRLEnv, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    lin_cmd_cutoff: float = 0.2,
    ang_cmd_cutoff: float = 0.2,
    ) -> torch.Tensor:
    """ 惩罚在命令不低于截止阈值时移动过慢（对齐 /home/lcf/parkour 的 lazy_stop）。

    注意：原版用世界系速度 root_states[:, 7:9] 与机体系命令相减后取范数，
    这里保持同样的语义（不改成机体系速度）。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    commands = env.command_manager.get_command('base_velocity')
    return torch.logical_and(
        torch.norm(asset.data.root_lin_vel_w[:, :2] - commands[:, :2], dim=1) > lin_cmd_cutoff,
        torch.logical_or(
            torch.norm(commands[:, :2], dim=1) > lin_cmd_cutoff,
            torch.abs(commands[:, 2]) > ang_cmd_cutoff,
        ),
    ).float()

def reward_dof_error(
    env: ParkourManagerBasedRLEnv,        
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor: 
    asset: Articulation = env.scene[asset_cfg.name]

    """ 惩罚关节位置误差（相对于默认位置）。 """
    dof_error = torch.sum(torch.square(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    return dof_error

def reward_dof_error_named(
    env: ParkourManagerBasedRLEnv,        
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor: 
    """ 特定命名关节（配置中为 hip 关节）的位置误差。 """
    asset: Articulation = env.scene[asset_cfg.name]

    # 计算平方误差的和（沿着关节维度）
    dof_error = torch.sum(torch.square(asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]), dim=1)
        
    return dof_error

def reward_exceed_dof_pos_limits(
    env: ParkourManagerBasedRLEnv,        
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor: 
    """ 惩罚关节位置超限的次数（使用子步缓冲，对齐 /home/lcf/parkour）。 """
    return env.substep_exceed_dof_pos_limits.to(torch.float32).sum(dim= -1).mean(dim= -1)

def reward_exceed_torque_limits_l1norm(
    env: ParkourManagerBasedRLEnv,        
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    soft_torque_limit: float = 0.9,
    ) -> torch.Tensor: 
    asset: Articulation = env.scene[asset_cfg.name]

    """ 力矩超限L1范数惩罚函数（使用子步缓冲，对齐 /home/lcf/parkour）。 """
    # joint_effort_limits 形状 (N, num_joints)，需插入子步维才能与 (N, decimation, num_joints) 广播
    exceeded_torques = torch.abs(env.substep_torques) - (asset.data.joint_effort_limits.unsqueeze(1)*soft_torque_limit)
    exceeded_torques[exceeded_torques < 0.] = 0.
    # 沿解算轴和关节轴求L1范数
    return torch.norm(exceeded_torques, p= 1, dim= -1).sum(dim= 1)

def reward_dof_vel_limits(
    env: ParkourManagerBasedRLEnv,        
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    soft_dof_vel_limit: float = 0.9,
    ) -> torch.Tensor: 
    """ 惩罚关节速度接近限制（对齐 /home/lcf/parkour 的 dof_vel_limits）。 """
    asset: Articulation = env.scene[asset_cfg.name]
    # 限制最大误差为每个关节1 rad/s，避免巨大惩罚
    return torch.sum((torch.abs(asset.data.joint_vel) - asset.data.joint_vel_limits*soft_dof_vel_limit).clip(min=0., max=1.), dim=1)


# ---------------------------------------------------------------------------
# 无步态时钟的“步态启发”奖励（用于 DreamWaQ++ std 这类纯速度命令任务）
#
# walk 任务原始版本依赖 WalkDelayedJointPositionAction 的 foot_indices /
# desired_contact_states 以及 14 维 WalkCommand（步频/摆腿高度/站距等）；
# std 使用 3 维速度命令 + Parkour DelayedJointPositionAction，没有这些接口。
# 因此这里全部改为「足端接触力驱动」，不依赖步态时钟，也不依赖额外命令维度。
# 足端顺序统一为 [FL, FR, RL, RR]，与 contact_forces 的 ".*_foot" 解析顺序一致。
# ---------------------------------------------------------------------------

def reward_trot_contact_pattern(
    env: ParkourManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "base_velocity",
    sigma: float = 100.0,
    cmd_threshold: float = 0.1,
) -> torch.Tensor:
    """对角小跑（trot）接触模式奖励（无步态时钟）。

    用足端接触力构造平滑接触概率 p∈[0,1]，奖励两种合法 trot 相位之一：
      相位 A：FL+RR 支撑、FR+RL 摆动；
      相位 B：FR+RL 支撑、FL+RR 摆动。
    返回 (match_A + match_B) ∈ [0,1]。仅在存在运动指令时启用，站立时不强迫步态。
    """
    del asset_cfg
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_forces = contact_sensor.data.net_forces_w_history[:, 0, sensor_cfg.body_ids]
    z_force = contact_forces[..., 2]
    p = 1.0 - torch.exp(-torch.square(z_force) / sigma)  # (N, 4): FL, FR, RL, RR

    match_a = p[:, 0] * p[:, 3] * (1.0 - p[:, 1]) * (1.0 - p[:, 2])
    match_b = p[:, 1] * p[:, 2] * (1.0 - p[:, 0]) * (1.0 - p[:, 3])

    commands = env.command_manager.get_command(command_name)
    gate = (torch.norm(commands[:, :3], dim=1) > cmd_threshold).float()
    return (match_a + match_b) * gate


def reward_feet_air_time(
    env: ParkourManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    threshold: float = 0.5,
    cmd_threshold: float = 0.1,
) -> torch.Tensor:
    """足端摆动时间奖励（legged_gym 经典项，无步态时钟）。

    每次足端首次触地时，奖励其上一段腾空时间接近 threshold：
    腾空过短（拖步/碎步）或过长都会被相对惩罚。带运动门控，站立时关闭。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((air_time - threshold) * first_contact.float(), dim=1)

    commands = env.command_manager.get_command(command_name)
    gate = (torch.norm(commands[:, :3], dim=1) > cmd_threshold).float()
    return reward * gate


def reward_feet_clearance_contact(
    env: ParkourManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_height: float = 0.08,
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """摆动相抬腿高度惩罚（无步态时钟）。

    用接触力判定支撑脚，取其足端 z 均值作为局部地面参考；再对摆动脚相对该参考
    的抬腿高度与 target_height 的平方误差求和。相比 walk 版本：不依赖
    foot_indices / desired_contact_states，也不依赖 footswing 命令；在台阶上
    参考面会随支撑脚自动抬高，避免爬升后目标高度低于踏面。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]

    contact_forces = contact_sensor.data.net_forces_w_history[:, 0, sensor_cfg.body_ids]
    in_contact = (torch.norm(contact_forces, dim=-1) > contact_threshold).float()  # (N, 4)

    body_ids = asset.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"])[0]
    foot_z = asset.data.body_pos_w[:, body_ids, 2]  # (N, 4)

    # 支撑脚平均高度作为局部地面参考；四脚全腾空时退化为最低脚
    stance_count = in_contact.sum(dim=1)
    stance_z = (foot_z * in_contact).sum(dim=1) / torch.clamp(stance_count, min=1.0)
    stance_z = torch.where(stance_count > 0, stance_z, foot_z.min(dim=1).values)

    swing_height = foot_z - stance_z.unsqueeze(1)
    swing_mask = 1.0 - in_contact
    err = torch.square(swing_height - target_height) * swing_mask
    return torch.sum(err, dim=1)


def reward_orientation_upright(
    env: ParkourManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """机身保持水平（无 roll/pitch 命令时的姿态惩罚）。

    返回 projected_gravity_b 在机体 xy 平面的平方和；机身倾斜越大值越大。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
