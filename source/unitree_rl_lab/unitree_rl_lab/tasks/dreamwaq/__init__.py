"""注册 DreamWaQ 原始实现任务（Aliengo + 混合地形 + 纯速度命令）。"""

import gymnasium as gym

_ENV_ENTRY_POINT = "unitree_rl_lab.parkour_isaaclab.envs:ParkourManagerBasedRLEnv"

gym.register(
    id="Unitree-Aliengo-DreamWaQ-v0",
    entry_point=_ENV_ENTRY_POINT,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "unitree_rl_lab.tasks.dreamwaq.dreamwaq_env_cfg:UnitreeAliengoDreamWaQEnvCfg"
        ),
        "play_env_cfg_entry_point": (
            "unitree_rl_lab.tasks.dreamwaq.dreamwaq_env_cfg:UnitreeAliengoDreamWaQEnvCfg_PLAY"
        ),
    },
)

gym.register(
    id="Unitree-Aliengo-DreamWaQ-Play-v0",
    entry_point=_ENV_ENTRY_POINT,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "unitree_rl_lab.tasks.dreamwaq.dreamwaq_env_cfg:UnitreeAliengoDreamWaQEnvCfg_PLAY"
        ),
        "play_env_cfg_entry_point": (
            "unitree_rl_lab.tasks.dreamwaq.dreamwaq_env_cfg:UnitreeAliengoDreamWaQEnvCfg_PLAY"
        ),
    },
)
