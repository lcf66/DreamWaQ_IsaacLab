"""DreamWaQ (ICRA 2023) 原始实现的 Actor-Critic（严格照搬参考仓库）。

参考实现：``/home/lcf/workspace/DreamWaQ/rsl_rl-1.0.2/rsl_rl/modules/actor_critic_DWAQ.py``

与参考完全一致的网络结构（Go1 → Aliengo 只改变 critic 输入维度）：

* ``encoder``：本体历史 ``5 × 45 = 225`` → 128 → 64（ELU）；
* ``encode_mean_latent / encode_logvar_latent``：64 → 16；
* ``encode_mean_vel / encode_logvar_vel``：64 → 3；
  ⚠ 参考实现里 ``logvar_vel = encode_mean_vel(distribution)``（误用均值层），
  导致速度码采样方差为 ``exp(mean_vel / 2)``（随均值指数变化）。
  本实现**严格照搬该写法**，``encode_logvar_vel`` 仅保留定义以对齐 checkpoint。
* ``code = cat(code_vel(3), code_latent(16)) = 19``；
* ``decoder``：19 → 64 → 128 → 45（重构当前帧本体感知）；
* ``actor``：``cat(code(19), current_obs(45)) = 64`` → 512 → 256 → 128 → 12（ELU）；
* ``critic``：``num_critic_obs`` → 512 → 256 → 128 → 1（ELU）。

观测布局（与 ``dreamwaq_observations.py`` 一致）：
``policy_obs(270) = current(45) | history(5 × 45)``，历史按时间从旧到新排列。
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
from torch.distributions import Normal

from unitree_rl_lab.parkour_rsl_rl.modules.actor_critic import ActorCritic, get_activation


class DreamWaQOriginalAC(ActorCritic):
    """DreamWaQ 原始非对称 Actor-Critic + CENet（β-VAE 上下文编码器）。"""

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        activation: str = "elu",
        init_noise_std: float = 1.0,
        obs_segments: OrderedDict | None = None,
        privileged_obs_segments: OrderedDict | None = None,
        # --- DreamWaQ 观测布局 ---
        history_length: int = 5,
        proprio_dim: int = 45,
        # --- CENet 维度 ---
        latent_dim: int = 16,
        vel_dim: int = 3,
        encoder_hidden_dims=(128, 64),
        **kwargs,
    ):
        # actor 真实输入是 code(latent+vel) ⊕ 当前本体感知，而不是 270 维完整观测
        self.code_dim = int(latent_dim) + int(vel_dim)  # 19
        super().__init__(
            num_actor_obs=self.code_dim + int(proprio_dim),  # 64
            num_critic_obs=num_critic_obs,
            num_actions=num_actions,
            actor_hidden_dims=list(actor_hidden_dims),
            critic_hidden_dims=list(critic_hidden_dims),
            activation=activation,
            init_noise_std=init_noise_std,
            obs_segments=obs_segments,
            privileged_obs_segments=privileged_obs_segments,
        )

        self.num_actor_obs_full = int(num_actor_obs)
        self.num_critic_obs = int(num_critic_obs)
        self.num_actions = int(num_actions)
        self.history_length = int(history_length)
        self.proprio_dim = int(proprio_dim)
        self.latent_dim = int(latent_dim)
        self.vel_dim = int(vel_dim)
        assert (self.history_length + 1) * self.proprio_dim == self.num_actor_obs_full, (
            f"policy obs dim mismatch: ({self.history_length}+1)×{self.proprio_dim} "
            f"!= {self.num_actor_obs_full}"
        )

        act = get_activation(activation)

        # CENet 编码器：225 -> 128 -> 64
        enc_layers: list[nn.Module] = []
        last = self.history_length * self.proprio_dim
        for h in encoder_hidden_dims:
            enc_layers += [nn.Linear(last, int(h)), act]
            last = int(h)
        self.encoder = nn.Sequential(*enc_layers)

        self.encode_mean_latent = nn.Linear(last, self.latent_dim)
        self.encode_logvar_latent = nn.Linear(last, self.latent_dim)
        self.encode_mean_vel = nn.Linear(last, self.vel_dim)
        # 参考实现中该层从未被使用（logvar_vel 误用了 encode_mean_vel）；
        # 保留定义以保证与参考 checkpoint 键一致，但不参与前向。
        self.encode_logvar_vel = nn.Linear(last, self.vel_dim)

        # 解码器：19 -> 64 -> 128 -> 45（参考固定为 64/128 两层）
        self.decoder = nn.Sequential(
            nn.Linear(self.code_dim, 64),
            act,
            nn.Linear(64, 128),
            act,
            nn.Linear(128, self.proprio_dim),
        )

        self._print_structure()

    # ------------------------------------------------------------------
    # CENet
    # ------------------------------------------------------------------
    @staticmethod
    def reparameterise(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        var = torch.exp(logvar * 0.5)
        code_temp = torch.randn_like(var)
        return mean + var * code_temp

    def cenet_forward(self, obs_history: torch.Tensor):
        """本体历史 -> (code, code_vel, decode, mean_vel, logvar_vel, mean_latent, logvar_latent)。"""
        distribution = self.encoder(obs_history)
        mean_latent = self.encode_mean_latent(distribution)
        logvar_latent = self.encode_logvar_latent(distribution)
        mean_vel = self.encode_mean_vel(distribution)
        # 严格照搬参考实现：参考此处误用 encode_mean_vel 作为 logvar（原样保留）。
        logvar_vel = self.encode_mean_vel(distribution)
        code_latent = self.reparameterise(mean_latent, logvar_latent)
        code_vel = self.reparameterise(mean_vel, logvar_vel)
        code = torch.cat((code_vel, code_latent), dim=-1)
        decode = self.decoder(code)
        return code, code_vel, decode, mean_vel, logvar_vel, mean_latent, logvar_latent

    def split_obs(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """270 维 policy 观测 -> (当前帧 45, 展平历史 225)。"""
        current = obs[..., : self.proprio_dim]
        history = obs[..., self.proprio_dim :].reshape(obs.shape[0], -1)
        return current, history

    # ------------------------------------------------------------------
    # rsl_rl 接口
    # ------------------------------------------------------------------
    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    def act(self, observations, masks=None, hidden_states=None, inference: bool = False):
        current, history = self.split_obs(observations)
        code, _, _, _, _, _, _ = self.cenet_forward(history)
        mean = self.actor(torch.cat((code, current), dim=-1))
        if inference:
            return mean
        self.distribution = Normal(mean, mean * 0.0 + self.std)
        return self.distribution.sample()

    def act_inference(self, observations):
        return self.act(observations, inference=True)

    def evaluate(self, critic_observations, **kwargs):
        return self.critic(critic_observations)

    # ------------------------------------------------------------------
    def _print_structure(self):
        """打印完整网络结构与参数量（便于核对复现是否与参考一致）。"""
        total = 0
        print("=" * 78)
        print("DreamWaQ 原始 Actor-Critic 网络结构")
        print(
            f"  actor 输入: code({self.code_dim}) ⊕ current_proprio({self.proprio_dim}) = "
            f"{self.code_dim + self.proprio_dim}"
        )
        print(
            f"  CENet 输入: {self.history_length} × {self.proprio_dim} = "
            f"{self.history_length * self.proprio_dim}"
        )
        print(f"  CENet code: vel({self.vel_dim}) ⊕ latent({self.latent_dim}) = {self.code_dim}")
        print(f"  critic 输入: {self.num_critic_obs}")
        for name, module in [
            ("encoder", self.encoder),
            ("encode_mean_latent", self.encode_mean_latent),
            ("encode_logvar_latent", self.encode_logvar_latent),
            ("encode_mean_vel", self.encode_mean_vel),
            ("encode_logvar_vel", self.encode_logvar_vel),
            ("decoder", self.decoder),
            ("actor", self.actor),
            ("critic", self.critic),
        ]:
            n_params = sum(p.numel() for p in module.parameters())
            total += n_params
            print(f"\n[{name}] params={n_params}")
            print(module)
        print("-" * 78)
        print(f"总参数量: {total}")
        print("=" * 78, flush=True)
