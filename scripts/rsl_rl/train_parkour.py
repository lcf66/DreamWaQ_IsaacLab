"""训练 Aliengo 上的 DreamWaQ（ICRA 2023）原始实现。

policy 观测 = 当前 45 维本体感知 + 5 帧历史（共 270 维），critic 使用特权观测
（线速度、全身接触力、高度扫描）；网络与 PPO 超参见
``tasks/dreamwaq/dreamwaq_rl_cfg.py``。

用法::

    python scripts/rsl_rl/train_parkour.py --task dreamwaq --num_envs 4096 --headless

    # 断点续训
    python scripts/rsl_rl/train_parkour.py --task dreamwaq --num_envs 4096 --headless \\
        --resume --checkpoint logs/parkour_rsl_rl/parkour_aliengo_dreamwaq/<run>/model_3000.pt
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
from collections import OrderedDict
from datetime import datetime

from isaaclab.app import AppLauncher

# --- cli ---
parser = argparse.ArgumentParser(description="Train Aliengo DreamWaQ (original implementation).")
parser.add_argument("--task", type=str, default="dreamwaq", choices=["dreamwaq"])
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--run_name", type=str, default="")
parser.add_argument("--resume", action="store_true", default=False, help="Resume from --checkpoint.")
parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path for --resume.")
parser.add_argument(
    "--ckpt_manipulator",
    type=str,
    default=None,
    help=(
        "resume 时先改写 checkpoint：取值是 parkour_rsl_rl.utils.ckpt_manipulator 里的函数名，"
        "例如 pad_obs_input_width（观测维度增加后给 LSTM 输入补零列）"
    ),
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- rest ---
import gymnasium as gym
import torch

import unitree_rl_lab.tasks  # noqa: F401  (registers the DreamWaQ task)
from unitree_rl_lab.parkour_rsl_rl.runners import OnPolicyRunner
from unitree_rl_lab.parkour_vec_env import ParkourVecEnvWrapper
from unitree_rl_lab.tasks.dreamwaq.dreamwaq_env_cfg import UnitreeAliengoDreamWaQEnvCfg
from unitree_rl_lab.tasks.dreamwaq.dreamwaq_rl_cfg import DREAMWAQ_TRAIN_CFG

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def main():
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    # DreamWaQ 的 policy / critic 观测维度在 env 创建后按实际观测管理器推导
    # （critic 的 contact_forces 维度随机器人 body 数变化）
    task_id = "Unitree-Aliengo-DreamWaQ-v0"
    env_cfg = UnitreeAliengoDreamWaQEnvCfg()
    train_cfg = copy.deepcopy(DREAMWAQ_TRAIN_CFG)

    # env overrides
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = device
    if args_cli.max_iterations is not None:
        train_cfg["runner"]["max_iterations"] = args_cli.max_iterations
    if args_cli.ckpt_manipulator is not None:
        train_cfg["runner"]["ckpt_manipulator"] = args_cli.ckpt_manipulator

    # log directory: logs/parkour_rsl_rl/<experiment_name>/<timestamp>[_run_name]
    log_dir = os.path.join(
        "logs",
        "parkour_rsl_rl",
        train_cfg["runner"]["experiment_name"],
        datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args_cli.run_name}" if args_cli.run_name else ""),
    )
    log_dir = os.path.abspath(log_dir)
    print(f"[INFO] Logging in: {log_dir}", flush=True)

    env = gym.make(task_id, cfg=env_cfg)
    # policy 组 = 270 维本体历史；critic 组 = 当前本体 + 线速度 + 接触力 + 高度
    policy_dim = tuple(env.unwrapped.observation_manager.group_obs_dim["policy"])
    obs_segments = OrderedDict([("obs", policy_dim)])
    critic_dim = tuple(env.unwrapped.observation_manager.group_obs_dim["critic"])
    privileged_obs_segments = OrderedDict([("critic", critic_dim)])
    env = ParkourVecEnvWrapper(
        env.unwrapped,
        obs_segments=obs_segments,
        privileged_obs_segments=privileged_obs_segments,
    )

    print(
        f"[INFO] task={task_id} | num_obs={env.num_obs} | "
        f"num_privileged_obs={env.num_privileged_obs} | num_actions={env.num_actions} | "
        f"num_envs={env.num_envs} | device={device}",
        flush=True,
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir=log_dir, device=device)
    if args_cli.resume:
        if args_cli.checkpoint is None:
            raise ValueError("--resume requires --checkpoint <model_*.pt>")
        runner.load(os.path.abspath(args_cli.checkpoint))
        print(f"[INFO] Resumed from: {args_cli.checkpoint}", flush=True)

    runner.learn(
        num_learning_iterations=train_cfg["runner"]["max_iterations"],
        init_at_random_ep_len=True,
    )
    # ``simulation_app.close()`` terminates the process without flushing stdout,
    # so flush explicitly to keep the last log blocks when output is redirected.
    sys.stdout.flush()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
