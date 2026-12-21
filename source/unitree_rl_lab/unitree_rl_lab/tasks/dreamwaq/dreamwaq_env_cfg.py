"""DreamWaQ (ICRA 2023) 环境配置：Aliengo + 混合地形 + 纯速度命令。

完整对齐参考 ``/home/lcf/workspace/DreamWaQ/legged_gym``（Go1 → Aliengo）：

* 3 维速度命令（x/y/yaw 独立均匀 [-1,1]，10s 重采样，xy 幅值 <0.2 置零）；
* 45 维本体观测 × 5 帧历史（policy 270 维）；critic 45 + 3 + 3N + 187；
* 12 项奖励（权重照搬）；混合地形（比例/尺寸/难度课程照搬）；
* startup 域随机化：摩擦、质量、质心、电机强度、Kp/Kd。
"""

from __future__ import annotations

import copy

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.envs.mdp.events import randomize_rigid_body_mass, reset_joints_by_scale
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.utils import configclass

from unitree_rl_lab.parkour_isaaclab.envs import ParkourManagerBasedRLEnvCfg
from unitree_rl_lab.parkour_isaaclab.envs.mdp import events, parkour_commands, parkours
from unitree_rl_lab.parkour_isaaclab.envs.mdp.parkour_actions import DelayedJointPositionActionCfg

from ..parkour.aliengo.default_aliengo_cfg import VIEWER, ParkourDefaultSceneCfg
from .dreamwaq_events import (
    dreamwaq_time_out,
    randomize_motor_strength,
    reset_root_state_dreamwaq,
    terminate_on_base_contact,
)
from .dreamwaq_observations import DREAMWAQ_JOINT_ORDER, DreamWaQObservationsCfg
from .dreamwaq_rewards import DreamWaQRewardsCfg
from .dreamwaq_terrains import DREAMWAQ_TERRAINS_CFG


@configclass
class DreamWaQSceneCfg(ParkourDefaultSceneCfg):
    """场景：Aliengo + DreamWaQ 混合地形 + 高度扫描 + 全身接触。"""

    # 17×11 高度扫描（x∈[-0.8,0.8]，y∈[-0.5,0.5]，与参考 measured_points 一致）
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0], ordering="yx"),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    # 全身接触力（critic 观测 + base 终止 + 足端 air time）
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=2,
        track_air_time=True,
        debug_vis=False,
        force_threshold=1.0,
    )

    def __post_init__(self):
        super().__post_init__()
        self.terrain.terrain_generator = copy.deepcopy(DREAMWAQ_TERRAINS_CFG)
        # 参考 max_init_terrain_level = 5
        self.terrain.max_init_terrain_level = 5


@configclass
class DreamWaQCommandsCfg:
    """纯速度命令：x/y/yaw 独立均匀 [-1,1]，10s 重采样。"""

    base_velocity = parkour_commands.ParkourCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        is_goal_based=False,
        lin_cmd_cutoff=0.2,
        ang_cmd_cutoff=0.0,
        ranges=parkour_commands.ParkourCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_yaw=(-1.0, 1.0),
        ),
    )


@configclass
class DreamWaQActionsCfg:
    """关节位置动作：scale=0.25，无延迟（参考 actions 直接作为 PD 目标）。

    显式按参考的 leg-major 关节顺序（FL_hip, FL_thigh, FL_calf, FR_hip, ...）
    指定 ``joint_names`` 并 ``preserve_order=True``：本地 IsaacLab 的关节顺序是
    hip-major（FL_hip, FR_hip, RL_hip, RR_hip, FL_thigh, ...），不重排会导致
    动作通道与参考模型输出错位。
    """

    joint_pos = DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=DREAMWAQ_JOINT_ORDER,
        preserve_order=True,
        scale=0.25,
        use_default_offset=True,
        action_delay_steps=[1, 1],
        delay_update_global_steps=24 * 8000,
        history_length=8,
        use_delay=False,
        clip={".*": (-100.0, 100.0)},
    )


@configclass
class DreamWaQEventCfg:
    """事件：reset 根状态/关节；startup 域随机化；interval 外部推力扰动（对齐 walk_stairs）。"""

    reset_root_state = EventTerm(
        func=reset_root_state_dreamwaq,
        mode="reset",
        params={"offset": 3.0, "apply_offset": True, "ignore_origin_z": False},
    )
    reset_robot_joints = EventTerm(
        func=reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.5, 1.5), "velocity_range": (0.0, 0.0)},
    )
    # 摩擦 [0.2, 1.25]
    physics_material = EventTerm(
        func=events.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "friction_range": (0.2, 1.25),
            "num_buckets": 64,
        },
    )
    # 基座附加质量 [-1, 2]
    randomize_rigid_body_mass = EventTerm(
        func=randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-1.0, 2.0),
            "operation": "add",
        },
    )
    # 质心偏移 ±0.05
    randomize_rigid_body_com = EventTerm(
        func=events.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    # Kp / Kd × U(0.9, 1.1)
    randomize_actuator_gains = EventTerm(
        func=events.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    # 电机强度 × U(0.9, 1.1)
    randomize_motor_strength = EventTerm(
        func=randomize_motor_strength,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "strength_range": (0.9, 1.1),
        },
    )
    # 外部推力扰动：对齐 walk_stairs，每 15s 在 xy 施加 ±1 m/s 速度扰动
    push_robot = EventTerm(
        func=events.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(15.0, 15.0),
        is_global_time=False,
        params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},
    )


@configclass
class DreamWaQParkourEventsCfg:
    """地形课程事件：legged_gym 模式（前进 > 半块升级）。"""

    base_parkour = parkours.ParkourEventsCfg(
        asset_name="robot",
        curriculum_mode="legged_gym",
        no_moveup_when_fall=False,
    )


@configclass
class DreamWaQTerminationsCfg:
    """终止：base 接触（非超时）+ 严格超时。"""

    base_contact = DoneTerm(
        func=terminate_on_base_contact,
        time_out=False,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base")},
    )
    time_out = DoneTerm(
        func=dreamwaq_time_out,
        time_out=True,
    )


@configclass
class UnitreeAliengoDreamWaQEnvCfg(ParkourManagerBasedRLEnvCfg):
    """DreamWaQ 训练环境。"""

    scene: DreamWaQSceneCfg = DreamWaQSceneCfg(num_envs=4096, env_spacing=1.0)
    observations: DreamWaQObservationsCfg = DreamWaQObservationsCfg()
    actions: DreamWaQActionsCfg = DreamWaQActionsCfg()
    commands: DreamWaQCommandsCfg = DreamWaQCommandsCfg()
    rewards: DreamWaQRewardsCfg = DreamWaQRewardsCfg()
    terminations: DreamWaQTerminationsCfg = DreamWaQTerminationsCfg()
    parkours: DreamWaQParkourEventsCfg = DreamWaQParkourEventsCfg()
    events: DreamWaQEventCfg = DreamWaQEventCfg()

    def __post_init__(self):
        # 控制频率：dt=0.005, decimation=4 -> 50Hz
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**18

        # 传感器更新周期与策略同频
        self.scene.height_scanner.update_period = self.sim.dt * self.decimation
        self.scene.contact_forces.update_period = self.sim.dt * self.decimation

        self.scene.terrain.terrain_generator.curriculum = True

        # 对齐参考 legged_gym：初始地形等级 0~5 均匀（均值 2.5）
        self.scene.terrain.max_init_terrain_level = 5

        # 出生点落在格子中心平台：offset = -size_y 使 x 偏移为 0，
        # ignore_origin_z=False 让 z 带上中心平台高度 origin_z。
        size_y = self.scene.terrain.terrain_generator.size[1]
        self.events.reset_root_state.params.update(
            {"offset": -size_y, "apply_offset": True, "ignore_origin_z": False}
        )

        # 对齐 legged_gym：每步总奖励线性求和后裁剪到 >= 0
        self.only_positive_rewards = True
        self.use_ji22_reward = False

        # 参考 legged_gym 虽然采样了 Kp/Kd/motor_strength，但 _compute_torques
        # 从未引用这三个张量（dead code）；为对齐参考的训练动态，这里关闭这两项
        # 随机化，使训练期 PD 增益与电机强度保持恒定。
        self.events.randomize_actuator_gains = None
        self.events.randomize_motor_strength = None


@configclass
class UnitreeAliengoDreamWaQEnvCfg_PLAY(UnitreeAliengoDreamWaQEnvCfg):
    """可视化 / 评估配置：随机难度，关闭域随机化与观测噪声。"""

    viewer = VIEWER

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.episode_length_s = 60.0

        # 随机难度展示全部地形
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 2
            self.scene.terrain.terrain_generator.num_cols = 20
            self.scene.terrain.terrain_generator.random_difficulty = True
            self.scene.terrain.terrain_generator.difficulty_range = (0.2, 0.9)

        # 关闭训练期域随机化
        self.events.randomize_rigid_body_com = None
        self.events.randomize_rigid_body_mass = None
        self.events.randomize_actuator_gains = None
        self.events.randomize_motor_strength = None

        # 关闭观测噪声
        self.observations.policy.proprio_current_history.params["add_noise"] = False
