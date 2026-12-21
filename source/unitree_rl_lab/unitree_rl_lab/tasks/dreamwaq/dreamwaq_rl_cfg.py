"""DreamWaQ 原始实现训练配置（严格对齐 /home/lcf/workspace/DreamWaQ）。

与 ``parkour_rl_cfg.py`` / ``dreamwaq_pp_rl_cfg.py`` 一样是普通 dict
（vendored runner 读取 ``train_cfg["runner" / "algorithm" / "policy"]``）。

超参基本照搬参考 ``legged_robot_config.py`` 中学步配置的 PPO 部分
（唯一偏差：``entropy_coef`` 0.01 → 0.001，见下方注释）：
``num_steps_per_env=24``、``max_iterations=3000``、``save_interval=50``、
``lr=1e-3``（adaptive，``desired_kl=0.01``）、
``num_learning_epochs=5``、``num_mini_batches=4``、``clip_param=0.2``、
``gamma=0.99``、``lam=0.95``、``value_coef=1.0``、``max_grad_norm=1.0``、
``init_noise_std=1.0``、actor/critic 隐层 ``[512, 256, 128]`` + ELU。

网络结构与参考 ``ActorCritic_DWAQ`` 一致：
``policy = [当前 45 维本体感知] + [5 帧历史 × 45 维]`` = 270 维；
``critic`` = 特权观测（45 + 3 线速度 + 3N 接触力 + 187 高度 = 特权维度）。
"""

DREAMWAQ_TRAIN_CFG = {
    "runner": {
        "policy_class_name": "DreamWaQOriginalAC",
        "algorithm_class_name": "DreamWaQOriginalPPO",
        "num_steps_per_env": 24,
        "max_iterations": 3000,
        "save_interval": 50,
        "log_interval": 1,
        "experiment_name": "parkour_aliengo_dreamwaq",
    },
    "algorithm": {
        # --- PPO（照搬参考 legged_robot_config.py）---
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "clip_param": 0.2,
        "entropy_coef": 0.01,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "learning_rate": 1e-3,
        "schedule": "adaptive",
        "gamma": 0.99,
        "lam": 0.95,
        "desired_kl": 0.01,
        "max_grad_norm": 1.0,
        "optimizer_class_name": "Adam",
        # --- DreamWaQ 自编码辅助损失 ---
        # 参考 ``ActorCritic_DWAQ.act`` 中 autoenc_loss 的 KL 项系数 beta=1
        "vae_beta": 1.0,
    },
    "policy": {
        # actor / critic MLP（参考 ActorCritic_DWAQ）
        "actor_hidden_dims": [512, 256, 128],
        "critic_hidden_dims": [512, 256, 128],
        "activation": "elu",
        "init_noise_std": 1.0,
        # 观测布局（必须与 dreamwaq_observations.py 一致）
        "history_length": 5,
        "proprio_dim": 45,
        # 编码器 / 解码器
        "encoder_hidden_dims": [128, 64],
        "latent_dim": 16,
        "vel_dim": 3,
    },
}
