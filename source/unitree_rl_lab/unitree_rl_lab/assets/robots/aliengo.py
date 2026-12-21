# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Unitree Aliengo robot loaded from URDF.

Reference: https://github.com/unitreerobotics/unitree_ros

The URDF file and its meshes are located in the ``aliengo/`` sub-directory next to this file.
The URDF references its meshes via ``../meshes/*.dae`` / ``../meshes/*.STL``, so the layout is::

    assets/robots/aliengo/
    ├── aliengo.py
    ├── meshes/                 # *.dae / *.STL mesh files
    └── urdf/
        └── aliengo.urdf
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import configclass

_ALIENGO_DIR = os.path.dirname(os.path.abspath(__file__))
ALIENGO_URDF_PATH = os.path.join(_ALIENGO_DIR, "aliengo", "urdf", "aliengo.urdf")


@configclass
class UnitreeUrdfFileCfg(sim_utils.UrdfFileCfg):
    """URDF spawner tuned for the Aliengo robot."""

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


UNITREE_ALIENGO_CFG = ArticulationCfg(
    # spawn the robot from the local URDF (contains separate foot bodies)
    spawn=UnitreeUrdfFileCfg(
        asset_path=ALIENGO_URDF_PATH,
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
        "base_legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
            stiffness=40.0,
            damping=1,
            # effort/velocity limits are taken from the URDF per joint (matches the reference
            # torque clip: hip 35.278 / thigh 44 / calf 44.4, velocity 20 / 15.89)
        ),
    },
)