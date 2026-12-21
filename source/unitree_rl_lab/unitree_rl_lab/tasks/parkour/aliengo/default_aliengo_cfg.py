from __future__ import annotations
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
import isaaclab.sim as sim_utils
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from unitree_rl_lab.parkour_isaaclab.terrains.parkour_terrain_importer import ParkourTerrainImporter
from isaaclab.sensors import RayCasterCameraCfg
from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
from isaaclab.envs import ViewerCfg
from isaaclab.actuators import DCMotorCfg
from isaaclab.utils.types import ArticulationActions
from dataclasses import MISSING
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg
import os, torch 
from unitree_rl_lab.parkour_isaaclab.actuators.parkour_actuator_cfg import ParkourDCMotorCfg

# 本地资产目录：.../unitree_rl_lab/assets/robots/aliengo
UNITREE_ROS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "assets", "robots", "aliengo",
)

def quat_from_euler_xyz_tuple(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> tuple:
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)
    cr = torch.cos(roll * 0.5)
    sr = torch.sin(roll * 0.5)
    cp = torch.cos(pitch * 0.5)
    sp = torch.sin(pitch * 0.5)
    # compute quaternion
    qw = cy * cr * cp + sy * sr * sp
    qx = cy * sr * cp - sy * cr * sp
    qy = cy * cr * sp + sy * sr * cp
    qz = sy * cr * cp - cy * sr * sp
    convert = torch.stack([qw, qx, qy, qz], dim=-1) * torch.tensor([1.,1.,1.,-1])
    return tuple(convert.numpy().tolist())

@configclass
class UnitreeUrdfFileCfg(sim_utils.UrdfFileCfg):
    fix_base: bool = False
    activate_contact_sensors: bool = True
    replace_cylinders_with_capsules = True
    joint_drive = sim_utils.UrdfConverterCfg.JointDriveCfg(
        gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=40.0, damping=1)
    )
    articulation_props = sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=False,
        solver_position_iteration_count=8,
        solver_velocity_iteration_count=4,
    )
    rigid_props = sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=False,
        retain_accelerations=False,
        linear_damping=0.0,
        angular_damping=0.0,
        max_linear_velocity=1000.0,
        max_angular_velocity=1000.0,
        max_depenetration_velocity=1.0,
    )

    def replace_asset(self, meshes_dir, urdf_path):
        """Replace the asset with a temporary copy to avoid modifying the original asset.

        When need to change the collisions, place the modified URDF file separately in this repository,
        and let `meshes_dir` be provided by `unitree_ros`.
        This function will auto construct a complete `robot_description` file structure in the `/tmp` directory.
        Note: The mesh references inside the URDF should be in the same directory level as the URDF itself.
        """
        tmp_meshes_dir = "/tmp/IsaacLab/unitree_rl_lab/meshes"
        if os.path.exists(tmp_meshes_dir):
            os.remove(tmp_meshes_dir)
        os.makedirs("/tmp/IsaacLab/unitree_rl_lab", exist_ok=True)
        os.symlink(meshes_dir, tmp_meshes_dir)

        self.asset_path = "/tmp/IsaacLab/unitree_rl_lab/robot.urdf"
        if os.path.exists(self.asset_path):
            os.remove(self.asset_path)
        os.symlink(urdf_path, self.asset_path)
        
UNITREE_Aliengo_CFG = ArticulationCfg(
    # 使用本地 Aliengo USD 文件
    # spawn=sim_utils.UsdFileCfg(
    #     usd_path="c:/Users/Administrator/Desktop/workspace/aliengo/aliengo.usd",
    #     activate_contact_sensors=True,
    #     rigid_props=sim_utils.RigidBodyPropertiesCfg(
    #         disable_gravity=False,
    #         retain_accelerations=False,
    #         linear_damping=0.0,
    #         angular_damping=0.0,
    #         max_linear_velocity=1000.0,
    #         max_angular_velocity=1000.0,
    #         max_depenetration_velocity=1.0,
    #     ),
    #     articulation_props=sim_utils.ArticulationRootPropertiesCfg(
    #         enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
    #     ),
    # ),

    # 使用 URDF 文件（包含单独的 foot body）
    spawn=UnitreeUrdfFileCfg(
        asset_path=f"{UNITREE_ROS_DIR}/urdf/aliengo.urdf",
    ),
    
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.42),
        # rot=(0.0, 0.0, 0.0, 1.0), 
        joint_pos={
            ".*L_hip_joint": 0.1,
            ".*R_hip_joint": -0.1,
            "F[L,R]_thigh_joint": 0.8,
            "R[L,R]_thigh_joint": 1.0,
            ".*_calf_joint": -1.5,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "base_legs": DCMotorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
            effort_limit=55,
            saturation_effort=55,
            velocity_limit=50.0,
            stiffness=40.0,
            damping=1,
            friction=0.01,
        ),
    },
)

# @configclass
# class UnitreeArticulationCfg(ArticulationCfg):
#     """Configuration for Unitree articulations."""

#     joint_sdk_names: list[str] = None

#     soft_joint_pos_limit_factor = 0.9

# class UnitreeActuator(DelayedPDActuator):
#     """Unitree actuator class that implements a torque-speed curve for the actuators.

#     The torque-speed curve is defined as follows:

#             Torque Limit, N·m
#                 ^
#     Y2──────────|
#                 |──────────────Y1
#                 |              │\
#                 |              │ \
#                 |              │  \
#                 |              |   \
#     ------------+--------------|------> velocity: rad/s
#                               X1   X2

#     - Y1: Peak Torque Test (Torque and Speed in the Same Direction)
#     - Y2: Peak Torque Test (Torque and Speed in the Opposite Direction)
#     - X1: Maximum Speed at Full Torque (T-N Curve Knee Point)
#     - X2: No-Load Speed Test

#     - Fs: Static friction coefficient
#     - Fd: Dynamic friction coefficient
#     - Va: Velocity at which the friction is fully activated
#     """

#     cfg: UnitreeActuatorCfg

#     armature: torch.Tensor
#     """The armature of the actuator joints. Shape is (num_envs, num_joints).
#         armature = J2 + J1 * i2 ^ 2 + Jr * (i1 * i2) ^ 2
#     """

#     def __init__(self, cfg: UnitreeActuatorCfg, *args, **kwargs):
#         super().__init__(cfg, *args, **kwargs)

#         self._joint_vel = torch.zeros_like(self.computed_effort)
#         self._effort_y1 = self._parse_joint_parameter(cfg.Y1, 1e9)
#         self._effort_y2 = self._parse_joint_parameter(cfg.Y2, cfg.Y1)
#         self._velocity_x1 = self._parse_joint_parameter(cfg.X1, 1e9)
#         self._velocity_x2 = self._parse_joint_parameter(cfg.X2, 1e9)
#         self._friction_static = self._parse_joint_parameter(cfg.Fs, 0.0)
#         self._friction_dynamic = self._parse_joint_parameter(cfg.Fd, 0.0)
#         self._activation_vel = self._parse_joint_parameter(cfg.Va, 0.01)

#     def compute(
#         self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
#     ) -> ArticulationActions:
#         # save current joint vel
#         self._joint_vel[:] = joint_vel
#         # calculate the desired joint torques
#         control_action = super().compute(control_action, joint_pos, joint_vel)

#         # apply friction model on the torque
#         self.applied_effort -= (
#             self._friction_static * torch.tanh(joint_vel / self._activation_vel) + self._friction_dynamic * joint_vel
#         )

#         control_action.joint_positions = None
#         control_action.joint_velocities = None
#         control_action.joint_efforts = self.applied_effort

#         return control_action

#     def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
#         # check if the effort is the same direction as the joint velocity
#         same_direction = (self._joint_vel * effort) > 0
#         max_effort = torch.where(same_direction, self._effort_y1, self._effort_y2)
#         # check if the joint velocity is less than the max speed at full torque
#         max_effort = torch.where(
#             self._joint_vel.abs() < self._velocity_x1, max_effort, self._compute_effort_limit(max_effort)
#         )
#         return torch.clip(effort, -max_effort, max_effort)

#     def _compute_effort_limit(self, max_effort):
#         k = -max_effort / (self._velocity_x2 - self._velocity_x1)
#         limit = k * (self._joint_vel.abs() - self._velocity_x1) + max_effort
#         return limit.clip(min=0.0)

# @configclass
# class UnitreeActuatorCfg(DelayedPDActuatorCfg):
#     """
#     Configuration for Unitree actuators.
#     """

#     class_type: type = UnitreeActuator

#     X1: float = 1e9
#     """Maximum Speed at Full Torque(T-N Curve Knee Point) Unit: rad/s"""

#     X2: float = 1e9
#     """No-Load Speed Test Unit: rad/s"""

#     Y1: float = MISSING
#     """Peak Torque Test(Torque and Speed in the Same Direction) Unit: N*m"""

#     Y2: float | None = None
#     """Peak Torque Test(Torque and Speed in the Opposite Direction) Unit: N*m"""

#     Fs: float = 0.0
#     """ Static friction coefficient """

#     Fd: float = 0.0
#     """ Dynamic friction coefficient """

#     Va: float = 0.01
#     """ Velocity at which the friction is fully activated """

# @configclass
# class UnitreeActuatorCfg_AliengoHV(UnitreeActuatorCfg):
#     X1 = 13.5
#     X2 = 30
#     Y1 = 20.2
#     Y2 = 23.4

# UNITREE_Aliengo_CFG = UnitreeArticulationCfg(
#     spawn=UnitreeUrdfFileCfg(
#         asset_path=f"{UNITREE_ROS_DIR}/aliengo_description/urdf/aliengo.urdf",
#     ),
#     # spawn=UnitreeUsdFileCfg(
#     #     usd_path=f"{UNITREE_MODEL_DIR}/go2/usd/go2.usd",
#     # ),
#     init_state=ArticulationCfg.InitialStateCfg(
#         pos=(0.0, 0.0, 0.42),
#         joint_pos={
#             ".*R_hip_joint": -0.1,
#             ".*L_hip_joint": 0.1,
#             "F[L,R]_thigh_joint": 0.8,
#             "R[L,R]_thigh_joint": 1.0,
#             ".*_calf_joint": -1.5,
#         },
#         joint_vel={".*": 0.0},
#     ),
#     actuators={
#         "AliengoHV": UnitreeActuatorCfg_AliengoHV(
#             joint_names_expr=[".*"],
#             stiffness=40.0,
#             damping=1,
#             friction=0.01,
#         ),
#     },
#     # fmt: off
#     # joint_sdk_names=[
#     #     "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
#     #     "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
#     #     "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
#     #     "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint"
#     # ],
#     # fmt: on
# )

@configclass
class ParkourDefaultSceneCfg(InteractiveSceneCfg):
    # robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    robot: ArticulationCfg = UNITREE_Aliengo_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    
    # 天空光配置：添加一个穹顶光作为环境光照，影响视觉观察
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0, # 光照强度
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",# 天空纹理文件路径
        ),
    )
    
    # 地形配置：使用跑酷地形导入器，地形是环境的一部分，影响机器人交互和奖励函数
    terrain = TerrainImporterCfg(
        class_type= ParkourTerrainImporter, # 自定义地形导入器类
        prim_path="/World/ground", # 地形在场景中的路径
        terrain_type="generator",# 地形类型为生成器
        terrain_generator=None, # 地形生成器，此处为None，可能由其他逻辑处理
        max_init_terrain_level=2, # 最大初始地形等级，用于难度控制
        collision_group=-1, # 碰撞组，-1表示默认碰撞处理
        physics_material=sim_utils.RigidBodyMaterialCfg( # 物理材质配置，影响动力学交互
            friction_combine_mode="average", # 摩擦合并模式
            restitution_combine_mode="average",# 恢复系数合并模式
            static_friction=1.0, # 静摩擦系数
            dynamic_friction=1.0, # 动摩擦系数
        ),
        visual_material=sim_utils.MdlFileCfg(# 视觉材质配置，用于渲染
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,# 是否投影UVW坐标
            texture_scale=(0.25, 0.25),# 纹理缩放
        ),
        debug_vis=False,# 是否启用调试可视化
    )
    def __post_init__(self):
        """
        后初始化方法，用于设置机器人的执行器配置。
        在强化学习中，执行器定义了机器人的动作空间，包括力矩限制、刚度等控制参数。
        """
        # 启用机器人自碰撞，增加仿真真实性
        self.robot.spawn.articulation_props.enabled_self_collisions = False
        # 配置机器人的直流电机执行器，用于腿部关节控制
        self.robot.actuators['base_legs'] = ParkourDCMotorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],# 关节名称正则表达式，匹配所有腿部关节
            effort_limit={# 力矩限制，定义动作空间的上限
                        '.*_hip_joint':55.0,
                        '.*_thigh_joint':60.0,
                        '.*_calf_joint':60.0,
                        },
            saturation_effort={# 饱和力矩，用于限制实际输出
                        '.*_hip_joint':55.0,
                        '.*_thigh_joint':60.0,
                        '.*_calf_joint':60.0,
                        },
            velocity_limit={# 速度限制，提高以匹配Go2水平
                        '.*_hip_joint':50,
                        '.*_thigh_joint':30,
                        '.*_calf_joint':30,
                        },
            stiffness=40.0,# 提高刚度以补偿2.5x的质量差异 80
            damping=1,# 提高阻尼，增强稳定性  2.5
            friction=0.01,# 摩擦参数
        )

    # def __post_init__(self):
    #     """
    #     后初始化方法，用于设置机器人的执行器配置。
    #     在强化学习中，执行器定义了机器人的动作空间，包括力矩限制、刚度等控制参数。
    #     """
    #     # 启用机器人自碰撞，增加仿真真实性
    #     self.robot.spawn.articulation_props.enabled_self_collisions = False
        
    #     # 配置机器人的直流电机执行器，用于腿部关节控制
    #     self.robot.actuators['base_legs'] = ParkourDCMotorCfg(
    #         joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
            
    #         # 力矩限制：Aliengo 所有关节统一 40 Nm
    #         effort_limit=40.0,
            
    #         # 饱和力矩：与 effort_limit 相同
    #         saturation_effort=40.0,
            
    #         # 速度限制：Aliengo 官方 URDF 统一 26.5 rad/s
    #         velocity_limit=26.5,
            
    #         # 刚度：Aliengo 较重，需要较高 KP
    #         stiffness=80.0,
            
    #         # 阻尼：配合 KP=80，KD=2.0-2.5 较合适
    #         damping=2.5,
            
    #         friction=0.0,
    #     )

## we are now using a raycaster based camera, not a pinhole camera. see tail issue https://github.com/isaac-sim/IsaacLab/issues/719
CAMERA_CFG = RayCasterCameraCfg( 
    prim_path= '{ENV_REGEX_NS}/Robot/base',# 相机在场景中的路径，附加到机器人基座
    data_types=["distance_to_camera"],# 数据类型：到相机的距离，用于深度感知
    offset=RayCasterCameraCfg.OffsetCfg(# 偏移配置，定义相机相对于基座的位置和旋转
        pos=(0.33, 0.0, 0.08), # 位置偏移（x, y, z）
        rot=quat_from_euler_xyz_tuple(*tuple(torch.deg2rad(torch.tensor([180,70,-90])))), # 旋转偏移，通过欧拉角转换
        convention="ros"# 旋转约定，ROS标准
        ),
    depth_clipping_behavior = 'max',  # 深度裁剪行为，'max'表示裁剪到最大距离
    pattern_cfg = PinholeCameraPatternCfg(# 相机模式配置，使用针孔相机模型
        focal_length=11.041, # 焦距，影响视野
        horizontal_aperture=20.955,  # 水平孔径
        vertical_aperture = 12.240,# 垂直孔径
        height=120,# 图像高度（像素）
        width=160,# 图像宽度（像素）
    ),
    mesh_prim_paths=["/World/ground"],# 网格路径列表，用于射线检测，这里只检测地形
    max_distance = 2.,# 最大检测距离，限制观察范围
)

CAMERA_USD_CFG = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base/d435",# USD资产在场景中的路径
    spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(UNITREE_ROS_DIR, 'd435.usd')),# 从USD文件生成相机模型
    init_state=AssetBaseCfg.InitialStateCfg(  # 初始状态配置
            pos=(0.33, 0.0, 0.08), # 初始位置
            rot=quat_from_euler_xyz_tuple(*tuple(torch.deg2rad(torch.tensor([180,90,-90]))))# 初始旋转
    )
)
VIEWER = ViewerCfg(
    eye=(-2.6, 0.0, 1.6),  # 查看器相机眼点位置（x, y, z），-x 为机器人正后方，从背后俯视
    asset_name = "robot",# 关注的资产名称，查看器焦点
    origin_type = 'asset_root',  # 原点类型，'asset_root'表示以资产根节点为原点
)
