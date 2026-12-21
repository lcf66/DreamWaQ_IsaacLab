"""
极端跑酷强化学习环境观测模块
====================================================
本模块为极端跑酷强化学习环境实现各种观测处理器，遵循Isaac Lab框架架构，
为训练敏捷运动策略提供观测数据。

版权所有 (c) 2022-2025, The Isaac Lab Project Developers.
保留所有权利。

SPDX-License-Identifier: BSD-3-Clause
"""
from __future__ import annotations
import torchvision
import torch
from typing import TYPE_CHECKING
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster, RayCasterCamera
from isaaclab.assets import Articulation
from isaaclab.utils.math  import euler_xyz_from_quat, wrap_to_pi
from unitree_rl_lab.parkour_isaaclab.envs.mdp.parkours import ParkourEvent ,WalkEvent
from unitree_rl_lab.parkour_isaaclab.envs.mdp.parkour_actions import WalkDelayedJointPositionAction
# 深度图在线重建的高程图观测项（实现见 heightmap_recon.py）。
# 在这里重新导出，配置里就能统一写成 observations.heightmap_recon。
from unitree_rl_lab.parkour_isaaclab.envs.mdp.heightmap_recon import heightmap_recon  # noqa: F401

from collections.abc import Sequence
import numpy as np 
import cv2
if TYPE_CHECKING:
    from unitree_rl_lab.parkour_isaaclab.envs import ParkourManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg

def get_axis_params(value, axis_idx, x_value=0., dtype=np.float32, n_dims=3):
    """construct arguments to `Vec` according to axis index.
    """
    zs = np.zeros((n_dims,))
    assert axis_idx < n_dims, "the axis dim should be within the vector dimensions"
    zs[axis_idx] = 1.
    params = np.where(zs == 1., value, zs)
    params[0] = x_value
    return list(params.astype(dtype))

def to_torch(x, dtype=torch.float, device='cuda:0', requires_grad=False):
    return torch.tensor(x, dtype=dtype, device=device, requires_grad=requires_grad)

class ExtremeParkourObservations(ManagerTermBase):
    """
    极端跑酷任务的主要观测处理器。
    
    本类生成全面的观测信息，包括：
    - 机器人本体感知（关节位置、速度、IMU数据）
    - 地形信息（高度扫描）
    - 跑酷任务信息（目标航向角、地形类型）
    - 历史观测
    - 潜在系统参数
    
    属性：
        contact_sensor: 接触力传感器
        ray_sensor: 用于地形感知的高度扫描仪
        parkour_event: 跑酷事件管理器
        asset: 机器人关节系统
        sensor_cfg: 传感器配置
        asset_cfg: 资产配置
        history_length: 观测历史缓冲区长度
        _obs_history_buffer: 存储历史观测的缓冲区
        delta_yaw: 当前航向角误差
        delta_next_yaw: 下一目标航向角误差
        measured_heights: 地形高度测量值
        env: RL环境实例
        body_id: 机器人基座体的ID
    """
    def __init__(self, cfg: ObservationTermCfg, env: ParkourManagerBasedRLEnv):
        """
        初始化观测处理器。
        
        参数：
            cfg: 观测配置
            env: 强化学习环境实例
        """
        super().__init__(cfg, env)
        # 初始化传感器
        self.contact_sensor: ContactSensor = env.scene.sensors['contact_forces']
        self.ray_sensor: RayCaster = env.scene.sensors['height_scanner']
        # 初始化跑酷事件管理器
        self.parkour_event: ParkourEvent =  env.parkour_manager.get_term(cfg.params["parkour_name"])
        # 初始化机器人资产
        self.asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        # 存储配置
        self.sensor_cfg = cfg.params["sensor_cfg"]
        self.asset_cfg = cfg.params["asset_cfg"]
        self.history_length = cfg.params['history_length']
        # 初始化观测缓冲区
        self._obs_history_buffer = torch.zeros(self.num_envs, self.history_length, 3 + 2 + 3 + 4 + 36 + 5, device=self.device)# 总观测维度
        self.delta_yaw = torch.zeros(self.num_envs, device=self.device)# 初始化航向角跟踪变量
        self.delta_next_yaw = torch.zeros(self.num_envs, device=self.device)# 初始化航向角跟踪变量
        self.measured_heights = torch.zeros(self.num_envs, 132, device=self.device)# 初始化高度测量缓冲区
        self.env = env # 存储环境引用
        self.body_id = self.asset.find_bodies('base')[0] # 获取基座体ID
        # 可选：用“累积重建高程图”替换真值 scan（重训 teacher 用）。
        # 动机：重建不可能完美，把重建硬对齐到“用完美 scan 训练出来的 latent”会把
        # 本应存在的误差当成要对齐掉的噪声；正确做法是让 scan_encoder + actor 在
        # 训练时就习惯这份不完美输入（warm-start 微调，不重新探索）。
        self._recon = None
        self._recon_params = cfg.params.get("recon_input", None)
        if self._recon_params is not None:
            from isaaclab.managers import ObservationTermCfg
            from .heightmap_recon import heightmap_recon
            self._recon = heightmap_recon(
                ObservationTermCfg(func=heightmap_recon, params=dict(self._recon_params)), env
            )
        
    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """
        重置指定环境的观测历史。
        
        参数：
            env_ids: 要重置的环境索引。如果为None，则重置所有环境。
        """
        self._obs_history_buffer[env_ids, :, :] = 0. 
        # 重建体素图跟着 episode 一起清，避免上一条命的地形残留
        if self._recon is not None:
            self._recon.reset(env_ids)

    def __call__(
        self,
        env: ParkourManagerBasedRLEnv,        
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        parkour_name: str,
        history_length: int,
        recon_input: dict | None = None,
        ) -> torch.Tensor:
        """
        计算当前时间步的观测值。
        
        参数：
            env: RL环境实例
            asset_cfg: 资产配置
            sensor_cfg: 传感器配置
            parkour_name: 跑酷事件名称
            history_length: 历史缓冲区长度
            
        返回：
            拼接后的观测张量
        """
        # 获取地形类型指示器
        terrain_names = self.parkour_event.env_per_terrain_name
        env_idx_tensor = torch.tensor((terrain_names != 'parkour_flat')).to(dtype = torch.bool, device=self.device)
        invert_env_idx_tensor = torch.tensor((terrain_names == 'parkour_flat')).to(dtype = torch.bool, device=self.device)
        # 计算IMU观测（横滚角、俯仰角）
        roll, pitch, yaw = euler_xyz_from_quat(self.asset.data.root_quat_w)
        imu_obs = torch.stack((wrap_to_pi(roll), wrap_to_pi(pitch)), dim=1).to(self.device)
        # 每5步更新一次航向角误差和高度测量
        if env.common_step_counter % 5 == 0:
            self.delta_yaw = self.parkour_event.target_yaw - wrap_to_pi(yaw)
            self.delta_next_yaw = self.parkour_event.next_target_yaw - wrap_to_pi(yaw)
            self.measured_heights = self._get_heights()
        # 获取速度命令
        commands = env.command_manager.get_command('base_velocity')
        # 构建观测缓冲区
        obs_buf = torch.cat((
                            self.asset.data.root_ang_vel_b * 0.25,   #[1,3] 0~2 # 角速度（3维）
                            imu_obs,    #[1,2] 3~4 # IMU观测（2维）
                            0*self.delta_yaw[:, None],   #[1,1] 5 # 航向角误差占位符（1维）
                            self.delta_yaw[:, None], #[1,1] 6 # 当前航向角误差（1维）
                            self.delta_next_yaw[:, None], #[1,1] 7   # 下一目标航向角误差（1维）
                            0*commands[:, 0:2], #[1,2] 8 # 命令占位符（2维）
                            commands[:, 0:1],  #[1,1] 9 # 当前速度命令（1维）
                            # 地形类型指示器（2维）
                            env_idx_tensor,
                            invert_env_idx_tensor,
                            # 关节位置误差（N个关节）
                            self.asset.data.joint_pos - self.asset.data.default_joint_pos,
                            self.asset.data.joint_vel * 0.05 ,# 关节速度（N个关节）
                            env.action_manager.get_term('joint_pos').action_history_buf[:, -1], # 上一动作（N个关节）
                            self._get_contact_fill(),# 接触力（4只脚）
                            ),dim=-1)
        

        priv_explicit = self._get_priv_explicit()# 显式特权信息
        priv_latent =  self._get_priv_latent()  # 潜在系统参数

        # recon_input 打开时，scan 段用“累积重建高程图”替换真值测量：
        # teacher 的 scan_encoder + actor 一起在“不完美输入”上微调，误差被训练吸收，
        # 而不是被当成要对齐掉的噪声（未知格填 0 = 平地在底座下方 0.3 m 的合理先验）。
        if self._recon is not None:
            heights = self._recon(env, **self._recon_params)[:, : self.measured_heights.shape[1]]
        else:
            heights = self.measured_heights

        # 拼接所有观测
        observations = torch.cat([obs_buf, # 53维
                                  heights, # 132个高度测量（真值 scan 或累积重建）
                                  priv_explicit, # 9个显式特权参数
                                  priv_latent, # 29个潜在系统参数
                                  self._obs_history_buffer.view(self.num_envs, -1)# 历史缓冲区
                                  ],dim=-1)
        obs_buf[:, 6:8] = 0 # 为零历史更新清零航向角误差
        # 更新观测历史缓冲区
        self._obs_history_buffer = torch.where(
            (env.episode_length_buf <= 1)[:, None, None], 
            torch.stack([obs_buf] * self.history_length, dim=1),
            torch.cat([
                self._obs_history_buffer[:, 1:],
                obs_buf.unsqueeze(1)
            ], dim=1)
        )
        return observations 

    def _get_contact_fill(
        self,
        ):
        """
        计算机器人脚部的接触状态。
        
        返回：
            形状为 [num_envs, 4] 的接触状态张量
        """
        # 获取当前接触力
        contact_forces = self.contact_sensor.data.net_forces_w_history[:, 0, self.sensor_cfg.body_ids] #(N, 4, 3)
        contact = torch.norm(contact_forces, dim=-1) > 2.
        # 获取先前接触力
        previous_contact_forces = self.contact_sensor.data.net_forces_w_history[:, -1, self.sensor_cfg.body_ids] # N, 4, 3
        last_contacts = torch.norm(previous_contact_forces, dim=-1) > 2.
        # 合并当前和先前接触
        contact_filt = torch.logical_or(contact, last_contacts) 
        # 归一化到 [-0.5, 0.5] 范围
        # import pdb; pdb.set_trace()
        return (contact_filt.float()-0.5).to(self.device)
    
    def _get_priv_explicit(
        self,
        ):
        """
        生成显式特权观测。
        
        返回：
            基座线速度信息
        """
        base_lin_vel = self.asset.data.root_lin_vel_b 
        return torch.cat((base_lin_vel * 2.0, # 当前速度
                        0 * base_lin_vel, # 占位符
                        0 * base_lin_vel), dim=-1).to(self.device)
    
    def _get_priv_latent(
        self,
        ):
        """
        为系统识别生成潜在系统参数。
        
        返回：
            系统参数的拼接张量
        """
        # 身体质量和质心
        body_mass = self.asset.root_physx_view.get_masses()[:,self.body_id].to(self.device)
        body_com = self.asset.data.com_pos_b[:,self.body_id,:].to(self.device).squeeze(1)
        mass_params_tensor = torch.cat([body_mass, body_com],dim=-1).to(self.device)
        friction_coeffs_tensor = self.asset.root_physx_view.get_material_properties()[:, 0, 0]# 摩擦系数
        joint_stiffness = self.asset.data.joint_stiffness.to(self.device)# 关节刚度和阻尼（归一化）
        default_joint_stiffness = self.asset.data.default_joint_stiffness.to(self.device)
        joint_damping = self.asset.data.joint_damping.to(self.device)
        default_joint_damping = self.asset.data.default_joint_damping.to(self.device)
        return torch.cat((
            mass_params_tensor,# 质量和质心
            friction_coeffs_tensor.unsqueeze(1).to(self.device),# 摩擦
            (joint_stiffness/ default_joint_stiffness) - 1, # 归一化刚度
            (joint_damping/ default_joint_damping) - 1 # 归一化阻尼
        ), dim=-1).to(self.device)
    
    def _get_heights(self):
        """
        处理高度扫描仪测量值。
        
        返回：
            归一化的高度测量值
        """
        return torch.clip(self.ray_sensor.data.pos_w[:, 2].unsqueeze(1) - self.ray_sensor.data.ray_hits_w[..., 2] - 0.3, -1, 1).to(self.device)

class image_features(ManagerTermBase):
    """
    深度相机观测的图像特征提取器。
    
    处理来自射线投射相机的深度图像，并维护最近帧的缓冲区以确保时间一致性。
    
    属性：
        camera_sensor: 深度相机传感器
        clipping_range: 最大深度范围
        buffer_len: 深度图像缓冲区长度
        debug_vis: 启用调试可视化
        resize_transform: 图像调整大小变换
        depth_buffer: 存储深度图像的缓冲区
    """
    def __init__(self, cfg: ObservationTermCfg, env: ParkourManagerBasedRLEnv):
        """
        初始化图像特征处理器。
        
        参数：
            cfg: 观测配置
            env: RL环境实例
        """
        super().__init__(cfg, env)
        # 初始化相机传感器
        self.camera_sensor: RayCasterCamera = env.scene[cfg.params["sensor_cfg"].name]
        self.clipping_range = self.camera_sensor.cfg.max_distance
        # 配置参数
        resized = cfg.params["resize"]
        self.buffer_len = cfg.params['buffer_len']
        self.debug_vis = cfg.params['debug_vis']
        # 图像预处理变换
        self.resize_transform = torchvision.transforms.Resize(
                                    (resized[0], resized[1]), 
                                    interpolation=torchvision.transforms.InterpolationMode.BICUBIC).to(env.device)
        # 初始化深度缓冲区
        self.depth_buffer = torch.zeros(self.num_envs,  
                                        self.buffer_len, 
                                        resized[0], 
                                        resized[1]).to(self.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """
        重置指定环境的深度缓冲区。
        
        参数：
            env_ids: 要重置的环境索引
        """
        if env_ids is None:
            env_ids = torch.arange(0, self.num_envs)
        # 获取当前深度图像
        depth_images = self.camera_sensor.data.output["distance_to_camera"].squeeze(-1)[env_ids]
        # 用当前帧初始化缓冲区
        for depth_image, env_id in zip(depth_images, env_ids):
            processed_image = self._process_depth_image(depth_image)
            self.depth_buffer[env_id] = torch.stack([processed_image]* 2, dim=0)

    def __call__(
        self,
        env: ParkourManagerBasedRLEnv,        
        sensor_cfg: SceneEntityCfg,
        resize: tuple(int,int), 
        buffer_len: int,
        debug_vis:bool
        ):
        """
        处理深度图像并返回特征。
        
        参数：
            env: RL环境实例
            sensor_cfg: 传感器配置
            resize: 目标图像尺寸
            buffer_len: 缓冲区长度
            debug_vis: 启用可视化
            
        返回：
            处理后的深度图像张量
        """
        # 每5步更新一次深度缓冲区
        if env.common_step_counter % 5 == 0:
            depth_images = self.camera_sensor.data.output["distance_to_camera"].squeeze(-1)
            # import pdb; pdb.set_trace()
            # cv2.imshow("depth_images", depth_images.squeeze(0).cpu().numpy())
            for env_id, depth_image in enumerate(depth_images):
                processed_image = self._process_depth_image(depth_image)
                self.depth_buffer[env_id] = torch.cat([self.depth_buffer[env_id, 1:], 
                                                    processed_image.to(self.device).unsqueeze(0)], dim=0)
        if self.debug_vis:# 调试可视化
            depth_images_np = self.depth_buffer[:, -2].detach().cpu().numpy()
            depth_images_norm = []
            for img in depth_images_np:
                depth_images_norm.append(img)
            # 创建图像网格
            rows = []
            ncols = 4
            for i in range(0, len(depth_images_norm), ncols):
                row = np.hstack(depth_images_norm[i:i+ncols])  
                rows.append(row)

            grid_img = np.vstack(rows)   
            cv2.imshow("depth_images_grid", grid_img)
            cv2.waitKey(1)
        return self.depth_buffer[:, -2].to(env.device)

    def _process_depth_image(self, depth_image):
        """
        处理单个深度图像。
        
        参数：
            depth_image: 原始深度图像
            
        返回：
            处理后的深度图像
        """
        depth_image = self._crop_depth_image(depth_image)
        depth_image = self.resize_transform(depth_image[None, :]).squeeze()
        depth_image = self._normalize_depth_image(depth_image)
        return depth_image

    def _crop_depth_image(self, depth_image):
        # crop 30 pixels from the left and right and and 20 pixels from bottom and return croped image
        """
        裁剪深度图像边框。
        
        参数：
            depth_image: 输入深度图像
            
        返回：
            裁剪后的深度图像
        """
        return depth_image[:-2, 4:-4]  # 从底部裁剪2像素，从两侧各裁剪4像素

    def _normalize_depth_image(self, depth_image):
        """
        将深度图像归一化到 [-0.5, 0.5] 范围。
        
        参数：
            depth_image: 输入深度图像
            
        返回：
            归一化的深度图像
        """
        depth_image = depth_image  # make similiar to scandot 
        depth_image = (depth_image) / (self.clipping_range)  - 0.5
        return depth_image
    
class obervation_delta_yaw_ok(ManagerTermBase):
    """
    指示航向角误差是否在阈值内的二元观测。
    
    为航向角对齐任务提供简单的二元信号。
    
    属性：
        delta_yaw: 当前航向角误差
    """
    def __init__(self, cfg: ObservationTermCfg, env: ParkourManagerBasedRLEnv):
        """
        初始化航向角观测。
        
        参数：
            cfg: 观测配置
            env: RL环境实例
        """
        super().__init__(cfg, env)
        self.delta_yaw = torch.zeros(self.num_envs, device=self.device)

    def __call__(
        self,
        env: ParkourManagerBasedRLEnv,    
        parkour_name: str,
        threshold: float,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ):
        """
        计算航向角对齐二元观测。
        
        参数：
            env: RL环境实例
            parkour_name: 跑酷事件名称
            threshold: 航向角误差阈值
            asset_cfg: 资产配置
            
        返回：
            指示航向角对齐的二元张量
        """
        # 每5步更新一次航向角误差
        if env.common_step_counter % 5 == 0:
            parkour_event: ParkourEvent =  env.parkour_manager.get_term(parkour_name)
            asset: Articulation = env.scene[asset_cfg.name]
            _, _, yaw = euler_xyz_from_quat(asset.data.root_quat_w)
            self.delta_yaw = parkour_event.target_yaw - wrap_to_pi(yaw)
        
        # 生成二元条件
        # 直接生成 bool tensor，形状 [num_envs]
        ok = torch.abs(self.delta_yaw) < threshold          # dtype=torch.bool

        # 保证输出 shape 为 [num_envs, 1]
        if ok.dim() == 1:
            ok = ok.unsqueeze(-1)
        elif ok.dim() == 0:
            ok = ok.repeat(self.num_envs).unsqueeze(-1)

        return ok
    
         # 布尔条件：是否在阈值内，shape [num_envs]
        # ok = (self.delta_yaw < threshold).to(torch.float32)

        # # 确保输出 shape 为 [num_envs, 1]，便于 ObservationManager 计算维度并 concat
        # if ok.dim() == 1:
        #     ok = ok.unsqueeze(-1)
        # elif ok.dim() == 0:
        #     ok = ok.repeat(self.num_envs).unsqueeze(-1)

        # return ok

        # return self.delta_yaw < threshold

class noise:
        add_noise = True
        noise_level = 1.0 # scales other values 噪声全局缩放因子
        class noise_scales:
            dof_pos = 0.01
            dof_vel = 1.5
            lin_vel = 0.1
            ang_vel = 0.2
            gravity = 0.05
            height_measurements = 0.1
class normalization: #观测归一化
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            height=1
            gait_frequency_cmd=1.0
            footswing_height=0.15
            body_pitch_cmd = 0.3
            body_roll_cmd = 0.3
            gait_phase=1
            stance_width_cmd = 1.0
            stance_length_cmd = 1.0
            dof_pos = 1.0
            dof_vel = 0.05
            height_measurements = 5.0
        clip_observations = 100.
        clip_actions = 100.
class WalkObservations(ManagerTermBase):
   
    def __init__(self, cfg: ObservationTermCfg, env: ParkourManagerBasedRLEnv):
        
        super().__init__(cfg, env)
        # 初始化跑酷事件管理器
        self.walk_event: WalkEvent =  env.parkour_manager.get_term(cfg.params["parkour_name"])
        # 初始化机器人资产
        self.asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        # 存储配置
        self.sensor_cfg = cfg.params["sensor_cfg"]
        self.asset_cfg = cfg.params["asset_cfg"]
        self.history_length = cfg.params['history_length']
        # 初始化观测缓冲区
        self.num_commands=14
        self.num_obs=3 + 3 + 14 + 36+4
        # self._obs_history_buffer = torch.zeros(self.num_envs, self.history_length, self.num_obs, device=self.device)# 总观测维度
        self._obs_history_buffer = torch.zeros(self.num_envs, self.history_length, self.num_obs, device=self.device)
        self.env = env # 存储环境引用
        self.body_id = self.asset.find_bodies('base')[0] # 获取基座体ID
        
        self.gravity_vec = to_torch(get_axis_params(-1., 2), device=self.device).repeat((self.num_envs, 1))

        self.commands_scale =  torch.tensor([normalization.obs_scales.lin_vel, normalization.obs_scales.lin_vel, normalization.obs_scales.ang_vel,normalization.obs_scales.height,
                                            normalization.obs_scales.gait_frequency_cmd,normalization.obs_scales.footswing_height, normalization.obs_scales.body_pitch_cmd,normalization.obs_scales.body_roll_cmd,
                                            normalization.obs_scales.gait_phase,normalization.obs_scales.gait_phase,normalization.obs_scales.gait_phase,normalization.obs_scales.gait_phase,
                                            normalization.obs_scales.stance_width_cmd,normalization.obs_scales.stance_length_cmd], device=self.device, requires_grad=False,)
        
    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        # self._obs_history_buffer[env_ids, :, :] = 0. 
        self._obs_history_buffer[env_ids, :, :] = 0.

    def __call__(
        self,
        env: ParkourManagerBasedRLEnv,        
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        parkour_name: str,
        history_length: int,
        ) -> torch.Tensor:
      
        # 获取速度命令
        commands = env.command_manager.get_command('base_velocity')
        
        self.projected_gravity=self.asset.data.projected_gravity_b

        # import pdb; pdb.set_trace()
        # print("asset.data.root_lin_vel_b[:,0:2]", self.asset.data.root_lin_vel_b[0,0:2], "commands[0, 0:2]", commands[0, 0:2])
        # print("self.asset.data.root_ang_vel_b", self.asset.data.root_ang_vel_b[0],"commands[0, 2]",commands[0, 2])

        # 构建观测缓冲区
        self.obs_buf = torch.cat((
                            self.asset.data.root_ang_vel_b * 0.25,   #3 [ 0.2984, -0.0070,  0.0041]
                            self.projected_gravity,    #3
                            commands[:, :]*self.commands_scale[:],  #14
                            # commands[:, 0:8]*self.commands_scale[0:8],  #14
                            self.asset.data.joint_pos - self.asset.data.default_joint_pos, #12
                            self.asset.data.joint_vel * 0.05 ,# 12
                            env.action_manager.get_term('joint_pos').action_history_buf[:, -1], # 12
                            env.action_manager.get_term('joint_pos').clock_inputs, #4
                            ),dim=-1)
        
        # 更新观测历史缓冲区
        # self._obs_history_buffer = torch.where(
        #     (env.episode_length_buf <= 1)[:, None, None], 
        #     torch.stack([obs_buf] * self.history_length, dim=1),
        #     torch.cat([
        #         self._obs_history_buffer[:, 1:],
        #         obs_buf.unsqueeze(1)
        #     ], dim=1)
        # )

        # import pdb; pdb.set_trace()
        self._add_noise()
        self._obs_history_buffer = torch.where(
            (env.episode_length_buf <= 1)[:, None, None],
            torch.stack([self.obs_buf] * self.history_length, dim=1),
            torch.cat([self._obs_history_buffer[:, 1:], self.obs_buf.unsqueeze(1)], dim=1)
        )
        
        return self._obs_history_buffer.view(self.num_envs, -1)

    def _add_noise(self):
        """ Sets a vector used to scale the noise added to the observations.
            [NOTE]: Must be adapted when changing the observations structure

        Args:
            cfg (Dict): Environment config file

        Returns:
            [torch.Tensor]: Vector of scales used to multiply a uniform distribution in [-1, 1]
        """
        noise_vec = torch.zeros_like(self.obs_buf[0])
        noise_scales = noise.noise_scales
        noise_level = noise.noise_level
        noise_vec[:3] = noise_scales.ang_vel * noise_level * normalization.obs_scales.ang_vel
        noise_vec[3:6] = noise_scales.gravity * noise_level
        noise_vec[6:self.num_commands+6] = 0
        noise_vec[self.num_commands+6:self.num_commands+6+12] = noise_scales.dof_pos * noise_level * normalization.obs_scales.dof_pos
        noise_vec[self.num_commands+6+12:self.num_commands+6+2*12] = noise_scales.dof_vel * noise_level * normalization.obs_scales.dof_vel
        noise_vec[self.num_commands+6+2*12:self.num_commands+6+3*12] = 0. # actions
        noise_vec[self.num_commands+6+3*12:self.num_commands+6+3*12+4] = 0. 
        self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * noise_vec
        
        #import pdb; pdb.set_trace() # 设置断点
    
   
class AliengoObservations(ManagerTermBase):
    def __init__(self, cfg: ObservationTermCfg, env: ParkourManagerBasedRLEnv):
        """
        初始化观测处理器。
        
        参数：
            cfg: 观测配置
            env: 强化学习环境实例
        """
        super().__init__(cfg, env)
        # 初始化传感器
        self.contact_sensor: ContactSensor = env.scene.sensors['contact_forces']
        self.ray_sensor: RayCaster = env.scene.sensors['height_scanner']
        # 初始化跑酷事件管理器
        self.parkour_event: ParkourEvent =  env.parkour_manager.get_term(cfg.params["parkour_name"])
        # 初始化机器人资产
        self.asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        # 存储配置
        self.sensor_cfg = cfg.params["sensor_cfg"]
        self.asset_cfg = cfg.params["asset_cfg"]
        self.history_length = cfg.params['history_length']
        # 初始化观测缓冲区
        self._obs_history_buffer = torch.zeros(self.num_envs, self.history_length, 3 + 2 + 3 + 4 + 36 + 5, device=self.device)# 总观测维度

        self.measured_heights = torch.zeros(self.num_envs, 132, device=self.device)# 初始化高度测量缓冲区
        self.env = env # 存储环境引用
        self.body_id = self.asset.find_bodies('base')[0] # 获取基座体ID

        self.gravity_vec = to_torch(get_axis_params(-1., 2), device=self.device).repeat((self.num_envs, 1))
        
    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """
        重置指定环境的观测历史。
        
        参数：
            env_ids: 要重置的环境索引。如果为None，则重置所有环境。
        """
        self._obs_history_buffer[env_ids, :, :] = 0. 

    def __call__(
        self,
        env: ParkourManagerBasedRLEnv,        
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        parkour_name: str,
        history_length: int,
        ) -> torch.Tensor:
        """
        计算当前时间步的观测值。
        
        参数：
            env: RL环境实例
            asset_cfg: 资产配置
            sensor_cfg: 传感器配置
            parkour_name: 跑酷事件名称
            history_length: 历史缓冲区长度
            
        返回：
            拼接后的观测张量
        """
        self.projected_gravity=self.asset.data.projected_gravity_b
        self.measured_heights = self._get_heights()
        # 获取命令
        commands = env.command_manager.get_command('base_velocity')
        # 构建观测缓冲区
        obs_buf = torch.cat((
                            self.asset.data.root_lin_vel_b *2, #3
                            self.asset.data.root_ang_vel_b * 0.25,   #3
                            self.projected_gravity,    #3
                            commands[:, 0:3],  #3
                            # 关节位置误差（N个关节）
                            self.asset.data.joint_pos - self.asset.data.default_joint_pos,
                            self.asset.data.joint_vel * 0.05 ,# 关节速度（N个关节）
                            env.action_manager.get_term('joint_pos').action_history_buf[:, -1], # 上一动作（N个关节）
                            self.measured_heights
                            # self._get_contact_fill(),# 接触力（4只脚）
                            ),dim=-1)
       
        # 更新观测历史缓冲区
        self._obs_history_buffer = torch.where(
            (env.episode_length_buf <= 1)[:, None, None], 
            torch.stack([obs_buf] * self.history_length, dim=1),
            torch.cat([
                self._obs_history_buffer[:, 1:],
                obs_buf.unsqueeze(1)
            ], dim=1)
        )
        return self._obs_history_buffer.view(self.num_envs, -1)

    def _get_contact_fill(
        self,
        ):
        """
        计算机器人脚部的接触状态。
        
        返回：
            形状为 [num_envs, 4] 的接触状态张量
        """
        # 获取当前接触力
        contact_forces = self.contact_sensor.data.net_forces_w_history[:, 0, self.sensor_cfg.body_ids] #(N, 4, 3)
        contact = torch.norm(contact_forces, dim=-1) > 2.
        # 获取先前接触力
        previous_contact_forces = self.contact_sensor.data.net_forces_w_history[:, -1, self.sensor_cfg.body_ids] # N, 4, 3
        last_contacts = torch.norm(previous_contact_forces, dim=-1) > 2.
        # 合并当前和先前接触
        contact_filt = torch.logical_or(contact, last_contacts) 
        # 归一化到 [-0.5, 0.5] 范围
        # import pdb; pdb.set_trace()
        return (contact_filt.float()-0.5).to(self.device)
    
    def _get_heights(self):
        """
        处理高度扫描仪测量值。
        
        返回：
            归一化的高度测量值
        """
        return torch.clip(self.ray_sensor.data.pos_w[:, 2].unsqueeze(1) - self.ray_sensor.data.ray_hits_w[..., 2] - 0.3, -1, 1).to(self.device) 
    
    
 