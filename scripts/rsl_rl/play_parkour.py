"""回放训练好的 Aliengo DreamWaQ（ICRA 2023）原始实现策略。

用法::

    python scripts/rsl_rl/play_parkour.py --task dreamwaq \\
        --checkpoint logs/parkour_rsl_rl/parkour_aliengo_dreamwaq/<run>/model_3000.pt \\
        --num_envs 16
"""

from __future__ import annotations

import argparse
import copy
import os
from collections import OrderedDict

from isaaclab.app import AppLauncher

# --- cli ---
parser = argparse.ArgumentParser(description="Play a trained Aliengo DreamWaQ policy.")
parser.add_argument("--task", type=str, default="dreamwaq", choices=["dreamwaq"])
parser.add_argument("--checkpoint", type=str, required=True, help="Path to the model_*.pt checkpoint.")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--num_steps", type=int, default=0, help="Stop playback after N steps (0 runs until closed).")
parser.add_argument("--seed", type=int, default=42)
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
from unitree_rl_lab.tasks.dreamwaq.dreamwaq_env_cfg import UnitreeAliengoDreamWaQEnvCfg_PLAY
from unitree_rl_lab.tasks.dreamwaq.dreamwaq_rl_cfg import DREAMWAQ_TRAIN_CFG

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def main():
    device = args_cli.device if args_cli.device is not None else "cuda:0"
    task_id = "Unitree-Aliengo-DreamWaQ-Play-v0"
    env_cfg = UnitreeAliengoDreamWaQEnvCfg_PLAY()
    train_cfg = copy.deepcopy(DREAMWAQ_TRAIN_CFG)

    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = device

    env = gym.make(task_id, cfg=env_cfg)
    # DreamWaQ 的 policy / critic 观测维度按实际观测管理器推导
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
        f"num_envs={env.num_envs}",
        flush=True,
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir=None, device=device)
    checkpoint = os.path.abspath(args_cli.checkpoint)
    print(f"[INFO] Loading checkpoint from: {checkpoint}", flush=True)
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device=device)

    # 注意：必须先 reset 一次拿到真实观测。构造 wrapper 时 obs_buf 初始化为全 0，
    # 直接 get_observations() 会把全 0 观测喂给策略，产生一个无意义的首帧动作。
    obs, _ = env.reset()
    step = 0
    while (not args_cli.num_steps or step < args_cli.num_steps) and simulation_app.is_running():
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, dones, _ = env.step(actions)
            # reset the recurrent hidden states of the terminated environments
            runner.alg.actor_critic.reset(dones)
            step += 1

    print(f"[INFO] Played {step} steps.", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
