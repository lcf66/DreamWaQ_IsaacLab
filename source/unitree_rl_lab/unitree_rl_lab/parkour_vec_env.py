"""Adapter that exposes an Isaac Lab ``ParkourManagerBasedRLEnv`` as the
original ``rsl_rl`` (v1.0.2 style) ``VecEnv`` interface.

The original runner expects:

* attributes: ``num_envs, num_obs, num_privileged_obs, num_actions,
  max_episode_length, obs_buf, privileged_obs_buf, rew_buf, reset_buf,
  episode_length_buf, extras, obs_segments, privileged_obs_segments``
* ``step(actions) -> (obs, privileged_obs, rewards, dones, infos)``
* ``reset() -> (obs, privileged_obs)``
* ``get_observations()`` / ``get_privileged_observations()``

``infos["time_outs"]`` must be a float tensor of shape ``(num_envs,)`` so that
``PPO.process_env_step`` can bootstrap time-out transitions.
"""

from __future__ import annotations

import numpy as np
import torch


class ParkourVecEnvWrapper:
    """Wrap ``ParkourManagerBasedRLEnv`` (dict observations, 5-tuple step)."""

    def __init__(
        self,
        env,
        obs_segments,
        privileged_obs_segments=None,
        policy_group: str = "policy",
        critic_group: str = "critic",
    ):
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs
        self.max_episode_length = env.max_episode_length
        self.obs_segments = obs_segments
        self.privileged_obs_segments = privileged_obs_segments
        self.policy_group = policy_group
        self.critic_group = critic_group

        self.num_obs = int(sum(np.prod(shape) for shape in obs_segments.values()))
        self.num_privileged_obs = (
            None
            if privileged_obs_segments is None
            else int(sum(np.prod(shape) for shape in privileged_obs_segments.values()))
        )
        self.num_actions = int(env.action_manager.total_action_dim)

        self.obs_buf = torch.zeros(self.num_envs, self.num_obs, device=self.device)
        self.privileged_obs_buf = (
            None
            if self.num_privileged_obs is None
            else torch.zeros(self.num_envs, self.num_privileged_obs, device=self.device)
        )
        self.rew_buf = torch.zeros(self.num_envs, device=self.device)
        self.reset_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.extras = {}

    @property
    def episode_length_buf(self):
        """Episode counters of the underlying env (read-through)."""
        return self.env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        # ``OnPolicyRunner.learn(init_at_random_ep_len=True)`` reassigns this
        # attribute with a tensor of random episode lengths. Write it through to
        # the real env so time-outs actually happen (otherwise no episode ever
        # finishes and the reward buffer stays empty).
        self.env.episode_length_buf[:] = value

    def _split(self, obs_dict):
        obs = obs_dict[self.policy_group]
        if self.privileged_obs_segments is None:
            privileged = None
        else:
            privileged = obs_dict[self.critic_group]
        return obs, privileged

    def get_observations(self):
        return self.obs_buf

    def update_reward_curriculum(self, iteration: int):
        """把奖励课程更新透传到环境内的 reward manager（无课程配置时为 no-op）。"""
        manager = getattr(self.env, "reward_manager", None)
        if manager is not None and hasattr(manager, "update_reward_curriculum"):
            manager.update_reward_curriculum(iteration)

    def get_reward_curriculum_weights(self):
        """返回当前退火后的奖励课程权重（用于日志）。"""
        manager = getattr(self.env, "reward_manager", None)
        if manager is not None and hasattr(manager, "get_reward_curriculum_weights"):
            return manager.get_reward_curriculum_weights()
        return {}

    def get_privileged_observations(self):
        return self.privileged_obs_buf

    def reset(self, env_ids=None):
        obs_dict, self.extras = self.env.reset(env_ids=env_ids)
        self.obs_buf, self.privileged_obs_buf = self._split(obs_dict)
        self.rew_buf[:] = 0.0
        self.reset_buf[:] = False
        return self.obs_buf, self.privileged_obs_buf

    def step(self, actions):
        obs_dict, rewards, terminated, time_outs, extras = self.env.step(actions)
        self.obs_buf, self.privileged_obs_buf = self._split(obs_dict)
        self.rew_buf = rewards
        self.reset_buf = terminated | time_outs
        self.extras = extras
        infos = {"time_outs": time_outs.float()}
        # Expose the per-term episodic reward sums the way the original parkour
        # (legged_gym) env does, so the runner prints "Mean episode rew_<term>".
        # 注意：Isaac Lab 的 extras["log"] 只在 reset 时刷新，未 reset 的步会残留
        # 上一次的数据；原版只在有 episode 结束时记录，因此这里同样过滤。
        log = (extras or {}).get("log", {}) if self.reset_buf.any() else {}
        episode = {
            "rew_" + key[len("Episode_Reward/"):]: value
            for key, value in log.items()
            if key.startswith("Episode_Reward/")
        }
        # 与 /home/lcf/parkour 一致：地形课程开启时打印地形等级统计
        if self.reset_buf.any():
            terrain = self.env.scene.terrain
            levels = getattr(terrain, "terrain_levels", None)
            terrain_cfg = getattr(self.env.cfg.scene.terrain, "terrain_generator", None)
            if levels is not None and terrain_cfg is not None and getattr(terrain_cfg, "curriculum", False):
                episode["terrain_level"] = levels.float().mean()
                reset_levels = levels[self.reset_buf].float()
                episode["terrain_level_max"] = reset_levels.max()
                episode["terrain_level_min"] = reset_levels.min()
        if episode:
            infos["episode"] = episode
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, infos

    def close(self):
        self.env.close()
