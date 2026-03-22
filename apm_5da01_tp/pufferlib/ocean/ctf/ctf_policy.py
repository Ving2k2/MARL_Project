"""
ctf_policy.py — Role-Aware Policy for PufferLib CTF (puffer_ctf)
=================================================================

Architecture overview
---------------------
Observation vector per agent: 47 floats
  • [0:45]  — base features (bearing, distance, flag states, other agents…)
  • [45]    — role_attacker: +1.0 if attacker, –1.0 if defender
  • [46]    — role_defender: +1.0 if defender, –1.0 if attacker

The role-aware encoder:
  1. Encodes the base features through a shared trunk
  2. Adds a role embedding — a small learned table indexed by role (0/1)
  3. Combines trunk + role embedding → hidden state
  4. Optionally wraps with an LSTM (use_rnn=true in ctf.ini)

This lets one single policy learn specialised attacker and defender
behaviours without requiring separate networks or policy pools.

Usage (from ctf.ini):
  [base]
  policy_name = RolePolicy
  rnn_name    = Recurrent       ; keep as-is – LSTMWrapper wraps RolePolicy

Usage (from command line, overrides .ini):
  puffer train puffer_ctf --train.device cpu --base.policy_name RolePolicy
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import pufferlib
import pufferlib.pytorch


# ── Constants matching ctf.h / ctf.py ──────────────────────────────────────
BASE_OBS  = 45   # features before the role slots
ROLE_SLOTS = 2   # obs[45], obs[46]
OBS_SIZE  = BASE_OBS + ROLE_SLOTS   # 47

NUM_ROLES = 2    # attacker (0) and defender (1)


class RolePolicy(nn.Module):
    """
    Role-aware CTF policy.

    Parameters
    ----------
    env : pufferlib.PufferEnv
        The vectorized CTF environment (used to read obs/act spaces).
    hidden_size : int
        Width of the trunk MLP and the LSTM (when wrapping with LSTMWrapper).
    role_emb_size : int
        Dimension of the learned role embedding. Kept small (8) so it
        does not dominate the base-feature embedding.

    Forward contract
    ----------------
    encode_observations(obs)  → hidden   shape (B, hidden_size)
    decode_actions(hidden)    → (logits, value)
    """

    def __init__(
        self,
        env: pufferlib.PufferEnv,
        hidden_size: int = 128,
        role_emb_size: int = 8,
    ) -> None:
        super().__init__()
        self.hidden_size   = hidden_size
        self.role_emb_size = role_emb_size
        self.is_continuous = False  # required by LSTMWrapper

        num_actions = env.single_action_space.n

        # ── Shared trunk: encodes the 45 base observation features ──────────
        # Uses GELU activations (empirically better than ReLU in RL tasks).
        self.trunk = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(BASE_OBS, hidden_size)),
            nn.GELU(),
            pufferlib.pytorch.layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.GELU(),
        )

        # ── Role embedding table ─────────────────────────────────────────────
        # Two rows: row 0 = attacker embedding, row 1 = defender embedding.
        # These are learned parameters; the network discovers the optimal
        # representation for each role automatically.
        self.role_embedding = nn.Embedding(NUM_ROLES, role_emb_size)

        # ── Fusion layer: trunk output + role embedding → hidden ─────────────
        self.fusion = pufferlib.pytorch.layer_init(
            nn.Linear(hidden_size + role_emb_size, hidden_size)
        )

        # ── Action head ──────────────────────────────────────────────────────
        # std=0.01 → near-uniform initial distribution → better exploration
        self.actor = pufferlib.pytorch.layer_init(
            nn.Linear(hidden_size, num_actions), std=0.01
        )

        # ── Value head ───────────────────────────────────────────────────────
        self.critic = pufferlib.pytorch.layer_init(
            nn.Linear(hidden_size, 1), std=1.0
        )

    # ── Required by LSTMWrapper ────────────────────────────────────────────

    def encode_observations(
        self,
        observations: torch.Tensor,
        state: dict | None = None,
    ) -> torch.Tensor:
        """
        Encode a batch of observations into hidden states.

        Parameters
        ----------
        observations : torch.Tensor  shape (B, 47)
        state : dict | None          unused for non-recurrent forward

        Returns
        -------
        hidden : torch.Tensor  shape (B, hidden_size)
            To be passed into decode_actions or fed into the LSTM cell.
        """
        obs = observations.float()
        B   = obs.shape[0]

        # ── 1. Split obs into base features and role slots ───────────────────
        base_obs  = obs[:, :BASE_OBS]                  # (B, 45)
        role_raw  = obs[:, BASE_OBS:BASE_OBS + 2]      # (B, 2)  ±1.0 floats

        # ── 2. Convert role floats to integer indices for embedding lookup ────
        # obs[45] is +1.0 for attacker → role_idx = 0
        # obs[45] is –1.0 for defender → role_idx = 1
        # (1 – sign) / 2 maps: +1→0, –1→1
        role_idx = ((1.0 - role_raw[:, 0]) / 2.0).long().clamp(0, NUM_ROLES - 1)

        # ── 3. Forward passes ────────────────────────────────────────────────
        trunk_out  = self.trunk(base_obs)                   # (B, hidden_size)
        role_emb   = self.role_embedding(role_idx)          # (B, role_emb_size)

        # ── 4. Fuse trunk output with role embedding ─────────────────────────
        fused  = torch.cat([trunk_out, role_emb], dim=-1)   # (B, H + emb)
        hidden = torch.tanh(self.fusion(fused))              # (B, hidden_size)

        return hidden

    def decode_actions(
        self,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute action logits and state value from a hidden vector.

        Parameters
        ----------
        hidden : torch.Tensor  shape (B, hidden_size)

        Returns
        -------
        logits : torch.Tensor  shape (B, num_actions)
        value  : torch.Tensor  shape (B, 1)
        """
        logits = self.actor(hidden)    # (B, 17)
        value  = self.critic(hidden)   # (B, 1)
        return logits, value

    # ── Convenience forward (used when not wrapping with LSTM) ────────────

    def forward_eval(
        self,
        observations: torch.Tensor,
        state: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step inference (no LSTM). Used by pufferl eval loop."""
        hidden = self.encode_observations(observations, state=state)
        return self.decode_actions(hidden)

    def forward(
        self,
        observations: torch.Tensor,
        state: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_eval(observations, state)


# ── Alias so pufferlib can discover this class via config policy_name ───────
Policy   = RolePolicy   # default alias when policy_name = RolePolicy
Recurrent = None        # placeholder; LSTMWrapper is used from models.py


# ── Quick smoke test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    from pufferlib.ocean.ctf.ctf import CTF

    env  = CTF(num_envs=1)
    obs, _ = env.reset()
    print(f"obs shape : {obs.shape}  (expected: ({env.num_agents}, {OBS_SIZE}))")

    policy = RolePolicy(env, hidden_size=128, role_emb_size=8)
    print(f"Policy params: {sum(p.numel() for p in policy.parameters()):,}")

    obs_t  = torch.from_numpy(obs).float()
    logits, value = policy.forward_eval(obs_t)
    print(f"logits : {logits.shape}  value : {value.shape}")

    # Verify role signals
    roles  = obs[:, 45]
    labels = ["attacker" if r > 0 else "defender" for r in roles]
    for i, lbl in enumerate(labels):
        print(f"  Agent {i}: {lbl}  (obs[45]={obs[i,45]:+.1f}, obs[46]={obs[i,46]:+.1f})")
    env.close()
    print("PASS: ctf_policy smoke test")
