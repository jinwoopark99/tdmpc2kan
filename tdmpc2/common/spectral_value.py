"""
DPLR (Diagonal-Plus-Low-Rank) spectral value head for TD-MPC2.

Replaces the standard MLP Q-ensemble with a value head that embeds
the DPLR Koopman resolvent (I − γK)^{−1} as a feature transform:

    K = diag(λ) − P B^T         (DPLR operator)
    λ_i = sigmoid(ν_i) ∈ (0,1)  (stable by construction, no eigendecomp)
    (I−γK)^{−1} via Woodbury     (O(d·r) per forward pass)

Architecture per head:
    [z; a]  →  NormedLinear(in_dim, d)  →  φ (d)
    φ       →  DPLRResolvent            →  ψ = (I−γK)^{−1}φ  (d)
    ψ       →  LayerNorm + Linear        →  Q distribution (num_bins)

Motivation: Koopman diagnostics on dog-run MLP checkpoint show
    Henrici (non-normality) = 0.69  [FAIL]
    transient amplification = 9.6×  [FAIL]
Diagonal K misses the off-diagonal transient structure; DPLR captures it
with a rank-r low-rank update while keeping the resolvent closed-form.

References
----------
Gu et al. (2021) "Efficiently Modeling Long Sequences with Structured
    State Spaces" (S4) — DPLR is the core parameterization
Colbrook & Townsend (2024) "Rigorous data-driven computation of spectral
    properties of Koopman operators" — pseudospectra motivation
"""
import torch
import torch.nn as nn

from common.layers import NormedLinear


class DPLRResolvent(nn.Module):
    """
    Computes ψ = (I − γK)^{−1} φ  where  K = diag(λ) − P B^T.

    λ_i = sigmoid(ν_i) keeps all eigenvalues of γK inside (0, γ) ⊂ (0,1).
    Woodbury identity:
        (A + γ P B^T)^{−1} φ
          = A^{−1}φ − γ A^{−1}P (I_r + γ B^T A^{−1} P)^{−1} B^T A^{−1}φ
    where A = I − γ diag(λ)  is diagonal and cheap to invert.

    Cost: O(d·r) per forward pass (vs O(d²) for a dense operator).
    """

    def __init__(self, d: int, r: int, gamma: float, eps: float = 1e-3):
        super().__init__()
        self.d = d
        self.r = r
        self.gamma = gamma
        self.eps = eps  # numerical guard against 1/(1−γλ) → ∞

        # λ_i = sigmoid(ν_i) ∈ (0,1)
        self.nu = nn.Parameter(torch.zeros(d))

        # Low-rank factors: K = diag(λ) − P B^T
        # Small init → starts near pure-diagonal; low-rank part learned from data
        self.P = nn.Parameter(torch.empty(d, r))
        self.B = nn.Parameter(torch.empty(d, r))
        nn.init.normal_(self.P, std=0.01)
        nn.init.normal_(self.B, std=0.01)

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        """
        phi : (..., d)
        returns ψ = (I − γK)^{−1} φ  shape (..., d)
        """
        lam = torch.sigmoid(self.nu)                        # (d,)  ∈ (0,1)
        g   = self.gamma

        # A^{−1} = diag(1 / (1 − γλ + ε))
        D_inv = 1.0 / (1.0 - g * lam + self.eps)           # (d,)

        # A^{−1} φ
        D_inv_phi = phi * D_inv                             # (..., d)

        # A^{−1} P  (d × r)
        D_inv_P   = D_inv.unsqueeze(-1) * self.P            # (d, r)

        # inner = I_r + γ B^T A^{−1} P  ∈ ℝ^{r×r}
        inner = torch.eye(self.r, device=phi.device, dtype=phi.dtype) \
                + g * (self.B.T @ D_inv_P)                  # (r, r)

        # B^T A^{−1} φ  → (..., r)
        Bt_D_inv_phi = D_inv_phi @ self.B                   # (..., r)

        # Solve inner @ x = Bt_D_inv_phi  per batch element
        # torch.linalg.solve broadcasts: A (r,r), b (...,r,1) → x (...,r,1)
        x = torch.linalg.solve(
            inner,
            Bt_D_inv_phi.unsqueeze(-1),                     # (..., r, 1)
        ).squeeze(-1)                                        # (..., r)

        # correction = A^{−1} P x  = D_inv_P @ x   → (..., d)
        correction = x @ D_inv_P.T                          # (..., r) @ (r,d)

        return D_inv_phi - g * correction                    # (..., d)


class DPLRQHead(nn.Module):
    """
    Single DPLR Q-value head.
    Input:  [z; a; (task)]  of dimension in_dim
    Output: Q distribution of shape (num_bins,)
    """

    def __init__(
        self,
        in_dim: int,
        feature_dim: int,
        num_bins: int,
        rank: int,
        gamma: float,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.encoder  = NormedLinear(in_dim, feature_dim, dropout=dropout)
        self.resolvent = DPLRResolvent(feature_dim, rank, gamma)
        self.out_norm  = nn.LayerNorm(feature_dim)
        self.out_proj  = nn.Linear(feature_dim, num_bins)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phi  = self.encoder(x)              # (..., d)
        psi  = self.resolvent(phi)          # (..., d)
        psi  = self.out_norm(psi)
        return self.out_proj(psi)           # (..., num_bins)


class DPLRQEnsemble(nn.Module):
    """
    Ensemble of num_q independent DPLRQHead modules.
    forward(x) → (num_q, batch, num_bins)
    """

    def __init__(
        self,
        num_q: int,
        in_dim: int,
        feature_dim: int,
        num_bins: int,
        rank: int,
        gamma: float,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.heads = nn.ModuleList([
            DPLRQHead(in_dim, feature_dim, num_bins, rank, gamma, dropout)
            for _ in range(num_q)
        ])

    def __len__(self) -> int:
        return len(self.heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([h(x) for h in self.heads], dim=0)  # (num_q, ..., bins)

    def __repr__(self) -> str:
        h = self.heads[0]
        res = h.resolvent
        return (
            f"DPLRQEnsemble({len(self.heads)}× "
            f"d={res.d} r={res.r} γ={res.gamma:.3f})"
        )
