# rlte/agents/ln_actor_critic.py
# Logistic-Normal Actor-Critic (Policy & Value) in PyTorch 2.x
# Policy: x ~ N(μ(s), σ_i^2 I_K), a = h(x) ∈ S_K  (Eq. (6)-(8)); σ_i linear nach (11).
# Policy-Update: maximize sum log φθ(x|s) * A (Eq. (13)); Critic: MSE zu MC-Returns (Eq. (14)).
# Orthogonale Init, Bias b=(-1,..,-1) in der letzten Policy-Schicht, Gain 1e-5 (App. B & Table 5).
# :contentReference[oaicite:6]{index=6}
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import config as C
from ..utils import h_logistic_normal, h_inv_logistic_normal

def orthogonal_init_(layer: nn.Linear, gain: float = 1.0, bias: float = 0.0):
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, bias)

class LNPolicyNet(nn.Module):
    """
    Policy-NN: s -> μ(s) ∈ R^K  (K = C.K_SIMPLEX), Σ_i = σ_i^2 I_K (Skalar pro Trainingsiteration)
    Logistic-Normal-Policy via h(x).
    """
    def __init__(self, input_dim: int, hidden: int, K: int):
        super().__init__()
        self.K = K
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, K)  # μ(s) in R^K

        # Init: orthogonal, letzte Schicht Bias b=(-1,..,-1), Gain 1e-5 (App. B)
        orthogonal_init_(self.fc1, gain=0.01, bias=0.0)
        orthogonal_init_(self.fc2, gain=0.01, bias=0.0)
        orthogonal_init_(self.out, gain=1e-5, bias=0.0)
        with torch.no_grad():
            self.out.bias.fill_(-1.0)  # b=(-1,..,-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.fc1(x))
        z = torch.tanh(self.fc2(z))
        mu = self.out(z)  # R^K
        return mu

class ValueNet(nn.Module):
    def __init__(self, input_dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        orthogonal_init_(self.fc1, gain=0.01, bias=0.0)
        orthogonal_init_(self.fc2, gain=0.01, bias=0.0)
        orthogonal_init_(self.out, gain=0.01, bias=0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(self.fc1(x))
        z = torch.tanh(self.fc2(z))
        v = self.out(z)
        return v

@dataclass
class LNPolicyOutput:
    mu: torch.Tensor          # [B, K]
    x: torch.Tensor           # [B, K] sampled from N(mu, sigma^2 I)
    a: torch.Tensor           # [B, K+1] on simplex S_K
    log_phi: torch.Tensor     # [B] log-density of N(mu, sigma^2 I) at x (Eq. (7)-(8))

class LogisticNormalActorCritic(nn.Module):
    """
    Komplettes Actor-Critic-Modul:
      - policy: μ(s), sampling x ~ N(μ, σ^2 I), a=h(x)
      - value: V(s)
      - log φ(x|s) mit diagonaler Kovarianz σ^2 I (Skalar σ je Trainingsepoche).
    """
    def __init__(self, input_dim: int, hidden: int, K: int, device: str = "cpu"):
        super().__init__()
        self.policy = LNPolicyNet(input_dim, hidden, K)
        self.value = ValueNet(input_dim, hidden)
        self.K = K
        self._sigma = C.SIGMA_INIT
        self.device = device
        self.to(device)

    def set_sigma(self, sigma: float):
        self._sigma = float(sigma)

    def forward_policy(self, s: torch.Tensor) -> LNPolicyOutput:
        """
        s: [B, input_dim]
        Returns: LNPolicyOutput
        """
        mu = self.policy(s)  # [B, K]
        # Sample x ~ N(mu, sigma^2 I)
        eps = torch.randn_like(mu)
        x = mu + self._sigma * eps
        a = h_logistic_normal(x)  # [B, K+1]

        # log φ(x|s) mit diag Kovarianz: sum über K unabhängige 1D-N(μ_k, σ^2)
        var = (self._sigma ** 2)
        log_phi = -0.5 * ((x - mu) ** 2 / var + torch.log(torch.tensor(2.0 * torch.pi * var, device=x.device))).sum(dim=-1)
        return LNPolicyOutput(mu=mu, x=x, a=a, log_phi=log_phi)

    def forward_value(self, s: torch.Tensor) -> torch.Tensor:
        return self.value(s)

    # Loss-Funktionen gemäß Eqs. (13), (14)
    def policy_loss(self, log_phi: torch.Tensor, advantage: torch.Tensor) -> torch.Tensor:
        # maximize sum log_phi * A => minimize - mean(log_phi * A)
        return -(log_phi * advantage).mean()

    def value_loss(self, v_pred: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(v_pred.squeeze(-1), returns)
