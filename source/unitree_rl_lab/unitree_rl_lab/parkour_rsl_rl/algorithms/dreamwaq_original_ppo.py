"""DreamWaQ (ICRA 2023) 原始 PPO：标准 PPO + CENet 自编码辅助损失。

参考实现：``/home/lcf/workspace/DreamWaQ/rsl_rl-1.0.2/rsl_rl/algorithms/ppo.py``

参考 ``update()`` 中每个 mini-batch 的损失为::

    loss = surrogate_loss + value_coef * value_loss
           - entropy_coef * entropy.mean()
           + autoenc_loss

其中::

    autoenc_loss = ( MSE(code_vel, vel_target)
                     + MSE(decode, decode_target)
                     + beta * KL(q(z_latent) || N(0,1)) ) / num_mini_batches

注意参考实现的三个数值细节（全部保留）：

1. ``vel_target`` 取自**上一步**的 critic 特权观测 ``prev_critic_obs[:, 45:48]``
   （即真值基座线速度）；本项目在 ``init_storage`` 中额外分配了
   ``prev_privileged_observations`` 缓冲，并在 ``act()`` 里记录 ``env.step()``
   之前的 critic 观测，与参考 rollout 语义一致。
2. ``decode_target`` 是**当前帧**本体感知（45 维）。
3. KL 项对 batch 与 latent 维度整体求和，且整项只除以 ``num_mini_batches``
   （不再除以 batch size），与参考实现一致。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.distributions import Normal

from unitree_rl_lab.parkour_rsl_rl.algorithms.ppo import PPO


class DreamWaQOriginalPPO(PPO):
    """PPO + CENet β-VAE 自编码辅助损失（照搬参考实现）。"""

    def __init__(self, *args, vae_beta: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.vae_beta = float(vae_beta)
        # 参考实现中 autoenc_loss 以系数 1.0 直接加入总损失，
        # 这里显式暴露同名系数供基类 ``update()`` 使用。
        self.autoenc_loss_coef = 1.0

    # ------------------------------------------------------------------
    # rollout：记录「上一步 critic 观测」供 CENet 速度回归使用
    # ------------------------------------------------------------------
    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        super().init_storage(num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape)
        self.storage.prev_privileged_observations = torch.zeros(
            num_transitions_per_env, num_envs, *critic_obs_shape, device=self.device
        )
        self._prev_critic_obs = torch.zeros(num_envs, *critic_obs_shape, device=self.device)

    def act(self, obs, critic_obs):
        actions = super().act(obs, critic_obs)
        # 参考 ppo.act：在 env.step() 之前把上一帧 critic 观测写入 transition
        self.transition.prev_critic_observations = self._prev_critic_obs
        self._prev_critic_obs = critic_obs.detach().clone()
        return actions

    @staticmethod
    def _as_batch(x: torch.Tensor, dim: int) -> torch.Tensor:
        """非循环 mini-batch 会被 ``RolloutStorage`` 压成一维，这里恢复成 ``(B, dim)``。"""
        return x.reshape(-1, dim) if x.dim() == 1 else x

    def compute_losses(self, minibatch):
        # 非循环路径下 storage 会把每个样本压平，先恢复批量维度
        obs = self._as_batch(minibatch.obs, self.actor_critic.num_actor_obs_full)
        critic_obs = self._as_batch(minibatch.critic_obs, self.actor_critic.num_critic_obs)
        actions = self._as_batch(minibatch.actions, self.actor_critic.num_actions)
        old_actions_log_prob = self._as_batch(minibatch.old_actions_log_prob, 1)
        values = self._as_batch(minibatch.values, 1)
        returns = self._as_batch(minibatch.returns, 1)
        advantages = self._as_batch(minibatch.advantages, 1)
        old_mu = self._as_batch(minibatch.old_mu, self.actor_critic.num_actions)
        old_sigma = self._as_batch(minibatch.old_sigma, self.actor_critic.num_actions)

        # ------------------------------------------------------------------
        # 0. CENet 前向 + actor 前向（与 rollout 时的 act() 完全一致）
        # ------------------------------------------------------------------
        current, history = self.actor_critic.split_obs(obs)
        (code, code_vel, decode, _mean_vel, _logvar_vel, mean_latent, logvar_latent) = (
            self.actor_critic.cenet_forward(history)
        )
        mean = self.actor_critic.actor(torch.cat((code, current), dim=-1))
        distribution = Normal(mean, mean * 0.0 + self.actor_critic.std)
        self.actor_critic.distribution = distribution

        actions_log_prob = distribution.log_prob(actions).sum(dim=-1)
        value_batch = self.actor_critic.critic(critic_obs)
        entropy_batch = distribution.entropy().sum(dim=-1)

        # KL / 自适应学习率
        if self.desired_kl is not None and self.schedule == "adaptive":
            with torch.inference_mode():
                kl = torch.sum(
                    torch.log(distribution.stddev / old_sigma + 1.0e-5)
                    + (
                        torch.square(old_sigma)
                        + torch.square(old_mu - mean)
                    )
                    / (2.0 * torch.square(distribution.stddev))
                    - 0.5,
                    dim=-1,
                )
                kl_mean = torch.mean(kl)
                if kl_mean > self.desired_kl * 2.0:
                    self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                    self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = self.learning_rate

        # ------------------------------------------------------------------
        # 1. PPO 损失（非循环版本）
        # ------------------------------------------------------------------
        advantages_flat = advantages.squeeze(-1)
        ratio = torch.exp(actions_log_prob - old_actions_log_prob.squeeze(-1))
        surrogate = -advantages_flat * ratio
        surrogate_clipped = -advantages_flat * torch.clamp(
            ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
        )
        surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

        if self.use_clipped_value_loss:
            value_clipped = values + (value_batch - values).clamp(
                -self.clip_param, self.clip_param
            )
            value_losses = (value_batch - returns).pow(2)
            value_losses_clipped = (value_clipped - returns).pow(2)
            value_loss = torch.max(value_losses, value_losses_clipped).mean()
        else:
            value_loss = (returns - value_batch).pow(2).mean()

        losses = {
            "surrogate_loss": surrogate_loss,
            "value_loss": value_loss,
            "entropy": -entropy_batch.mean(),
        }

        # ------------------------------------------------------------------
        # 2. CENet 自编码损失（速度估计 + 当前帧重构 + β·KL）
        # ------------------------------------------------------------------
        # critic 特权观测布局：current_proprio(45) | lin_vel(3) | contact | heights
        vel_start = self.actor_critic.proprio_dim
        if minibatch.prev_critic_obs is not None:
            # 参考：vel_target = prev_critic_obs[:, 45:48]
            prev_critic_obs = self._as_batch(
                minibatch.prev_critic_obs, self.actor_critic.num_critic_obs
            )
            vel_target = prev_critic_obs[
                :, vel_start : vel_start + self.actor_critic.vel_dim
            ].detach()
        else:
            # 兼容未分配 prev 缓冲的调用方
            vel_target = critic_obs[:, vel_start : vel_start + self.actor_critic.vel_dim].detach()
        decode_target = current.detach()
        kl_latent = -0.5 * torch.sum(
            1.0 + logvar_latent - mean_latent.pow(2) - logvar_latent.exp()
        )
        vel_mse = F.mse_loss(code_vel, vel_target)
        decode_mse = F.mse_loss(decode, decode_target)
        # 参考实现：整项除以 num_mini_batches（不再除以 batch size）
        losses["autoenc_loss"] = (
            vel_mse + decode_mse + self.vae_beta * kl_latent
        ) / self.num_mini_batches

        stats = {
            "autoenc_vel_mse": vel_mse.detach(),
            "autoenc_decode_mse": decode_mse.detach(),
            "autoenc_kl": kl_latent.detach(),
        }
        return losses, {}, stats
