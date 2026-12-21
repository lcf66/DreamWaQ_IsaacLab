
from __future__ import annotations

import torch
from typing import TYPE_CHECKING
import omni.kit.app
from isaaclab.managers import RewardManager

if TYPE_CHECKING:
    from unitree_rl_lab.parkour_isaaclab.envs import ParkourManagerBasedRLEnv

class ParkourRewardManager(RewardManager):
    _env: ParkourManagerBasedRLEnv

    def __init__(self, cfg: object, env: ParkourManagerBasedRLEnv):
        super().__init__(cfg, env)
        # 奖励课程（论文 Eq.15）：对选中的风格惩罚项按 w_i = w_0 · λ^i 指数退火。
        # 配置来自 env cfg 的 ``reward_curriculum``（可选）；未配置时为 no-op。
        self._curriculum_anneal_rate = 1.0
        self._curriculum_w0: dict[str, float] = {}
        curriculum_cfg = getattr(env.cfg, "reward_curriculum", None)
        if curriculum_cfg:
            self._curriculum_anneal_rate = float(curriculum_cfg.get("anneal_rate", 1.0))
            for term_name in curriculum_cfg.get("annealed_terms", []):
                if term_name in self._term_names:
                    self._curriculum_w0[term_name] = float(self.get_term_cfg(term_name).weight)
                else:
                    print(f"[WARN] reward_curriculum: 未找到奖励项 '{term_name}'，已跳过。")
            if self._curriculum_w0:
                print(
                    "[INFO] Reward curriculum enabled: "
                    f"λ={self._curriculum_anneal_rate} | "
                    + ", ".join(f"{k}={v:g}" for k, v in self._curriculum_w0.items()),
                    flush=True,
                )

    def update_reward_curriculum(self, iteration: int) -> None:
        """按论文 Eq.15 指数退火风格奖励权重：``w_i = w_0 · λ^i``。

        ``iteration`` 使用训练的全局迭代数，因此从 checkpoint 恢复训练时权重会
        自动接续，而不会从初始权重重新开始。
        """
        if not self._curriculum_w0 or self._curriculum_anneal_rate >= 1.0:
            return
        decay = self._curriculum_anneal_rate ** max(int(iteration), 0)
        for term_name, w0 in self._curriculum_w0.items():
            self.get_term_cfg(term_name).weight = w0 * decay

    def get_reward_curriculum_weights(self) -> dict[str, float]:
        """返回当前被退火项的权重（供日志记录）。"""
        return {name: self.get_term_cfg(name).weight for name in self._curriculum_w0}

    def compute(self, dt: float) -> torch.Tensor:
        """Parkour 奖励计算。

        - 默认：线性求和（legged_gym 风格），可选 ``only_positive_rewards`` 裁剪负值；
        - ``use_ji22_reward=True``：walk 任务同款 ji22 指数聚合
          ``reward = pos * exp(neg / sigma_rew_neg)``，结果恒 >= 0。
          负项只对正项做衰减，避免冷启动阶段长期负回报。
        """
        # reset computation
        self._reward_buf[:] = 0.0
        use_ji22 = bool(getattr(self._env.cfg, "use_ji22_reward", False))
        if use_ji22:
            reward_buf_pos = torch.zeros_like(self._reward_buf)
            reward_buf_neg = torch.zeros_like(self._reward_buf)
        # iterate over all the reward terms
        for term_idx, (name, term_cfg) in enumerate(zip(self._term_names, self._term_cfgs)):
            # skip if weight is zero (kind of a micro-optimization)
            if term_cfg.weight == 0.0:
                self._step_reward[:, term_idx] = 0.0
                continue
            # compute term's value
            value = term_cfg.func(self._env, **term_cfg.params) * term_cfg.weight * dt
            # update episodic sum
            self._episode_sums[name] += value
            # Update current reward for this step.
            self._step_reward[:, term_idx] = value / dt
            if use_ji22:
                # 与 WalkRewardManager 一致：按该项整体符号归入正/负缓冲
                if torch.sum(value) >= 0:
                    reward_buf_pos += value
                else:
                    reward_buf_neg += value
            else:
                # update total reward（原线性聚合）
                self._reward_buf += value
        if use_ji22:
            sigma_rew_neg = float(getattr(self._env.cfg, "sigma_rew_neg", 0.05))
            self._reward_buf[:] = reward_buf_pos * torch.exp(reward_buf_neg / sigma_rew_neg)
        elif getattr(self._env.cfg, "only_positive_rewards", True):
            # 对齐 legged_gym：只有 only_positive_rewards=True 时才丢弃负奖励
            self._reward_buf[:] = torch.clip(self._reward_buf[:], min=0.)
        return self._reward_buf
