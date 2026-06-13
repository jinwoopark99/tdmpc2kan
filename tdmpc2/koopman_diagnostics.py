"""
Koopman operator diagnostics for TD-MPC2 latent dynamics.

Two complementary analyses:

A) GLOBAL linear fit  z' ≈ Kz + Ba  (least-squares over N samples)
   Reliable when R² is high.  If R² < 0.7, the dynamics are too nonlinear
   for a global linear model and results should be interpreted with caution.

B) LOCAL Jacobian analysis  J_i = ∂next/∂z  at M operating points
   Always meaningful: measures the local linear structure of the dynamics
   around the states the policy actually visits.  This is the mathematically
   correct object for Koopman analysis near the operating manifold.

Both analyses compute the same three checks:

(1) Henrici non-normality:  ||[K^T, K]||_F / ||K||_F^2
      < 0.1  -> nearly normal, eigenvalues represent dynamics well
      > 0.3  -> strongly non-normal, diagonal K misses transients

(2) Eigenvector condition number:  kappa(V)  where K = V Λ V^{-1}
      < 1e3  -> diagonalization is well-conditioned
      > 1e6  -> ill-conditioned, diagonal parameterization is numerically broken

(3) Transient amplification:  max_h  ||K^h||_op / rho(K)^h  (h = 1..max_h)
      < 2x   -> spectral radius predicts transient (normal-like)
      > 5x   -> strong non-normal transient, value underestimated by spectral K

Usage (from tdmpc2/ directory)
------
    python koopman_diagnostics.py \\
        task=dog-run \\
        checkpoint=logs/dog-run/50/default_buf_10000/models/final.pt \\
        model_size=null \\
        dynamics=mlp encoder=mlp Q=mlp reward=mlp pi=mlp \\
        All_KAN=False compile=false \\
        +n_samples=20000 +n_jac=100 +max_h=40 +save_K=false
"""
import os
os.environ["MUJOCO_GL"] = os.getenv("MUJOCO_GL", "egl")
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.parser import parse_cfg
from common.seed import set_seed
from envs import make_env
from tdmpc2 import TDMPC2


# ---------------------------------------------------------------------------
# Latent sampling
# ---------------------------------------------------------------------------

def sample_simnorm(n: int, latent_dim: int, simnorm_dim: int, device: str) -> torch.Tensor:
    """Sample n vectors from the SimNorm simplex structure (softmax groups)."""
    n_groups = latent_dim // simnorm_dim
    x = torch.randn(n, n_groups, simnorm_dim, device=device)
    return torch.softmax(x, dim=-1).reshape(n, latent_dim)


@torch.no_grad()
def collect_transitions_policy(
    agent: TDMPC2,
    n_samples: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collect latent transitions (z, a, z') using the trained policy.
    z is drawn from SimNorm simplex; a = π(z) uses the policy mean.
    This stays near the operating manifold rather than random a ~ U(-1,1).
    """
    cfg = agent.cfg
    z = sample_simnorm(n_samples, cfg.latent_dim, cfg.simnorm_dim, device)
    _, info = agent.model.pi(z, task=None)
    a = info["mean"]                              # policy mean action (deterministic)
    z_next = agent.model.next(z, a, task=None)
    return z, a, z_next


# ---------------------------------------------------------------------------
# Global linear fit
# ---------------------------------------------------------------------------

def fit_linear_koopman(
    z: torch.Tensor,
    a: torch.Tensor,
    z_next: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Fit z' ≈ K z + B a  via ordinary least squares.

    Returns K (d×d), B (d×m), MSE, R².
    """
    Z  = z.cpu().float().numpy()
    A  = a.cpu().float().numpy()
    Zp = z_next.cpu().float().numpy()

    X = np.hstack([Z, A])                             # (N, d+m)
    W, _, _, _ = np.linalg.lstsq(X, Zp, rcond=None)  # (d+m, d)

    d  = Z.shape[1]
    K  = W[:d, :].T    # (d, d)
    B  = W[d:, :].T    # (d, m)

    res   = X @ W - Zp
    mse   = float(np.mean(res ** 2))
    ss_tot = np.sum((Zp - Zp.mean(axis=0)) ** 2)
    r2    = float(1.0 - np.sum(res ** 2) / (ss_tot + 1e-12))
    return K, B, mse, r2


# ---------------------------------------------------------------------------
# Local Jacobian analysis
# ---------------------------------------------------------------------------

def compute_jacobians(
    agent: TDMPC2,
    n_points: int,
    device: str,
) -> np.ndarray:
    """
    Compute J_i = ∂next/∂z  at n_points operating points (z_i, π(z_i)).

    Returns an array of shape (n_points, d, d).
    """
    cfg = agent.cfg
    d   = cfg.latent_dim

    # Sample operating points and use policy actions
    with torch.no_grad():
        z_pts = sample_simnorm(n_points, d, cfg.simnorm_dim, device)
        _, info = agent.model.pi(z_pts, task=None)
        a_pts   = info["mean"]

    jacobians = np.empty((n_points, d, d), dtype=np.float32)

    for i in range(n_points):
        z_i = z_pts[i : i + 1].detach().requires_grad_(True)
        a_i = a_pts[i : i + 1].detach()

        z_next_i = agent.model.next(z_i, a_i, task=None)  # (1, d)

        # Compute full Jacobian row by row via autograd
        J = torch.zeros(d, d, device=device)
        for row in range(d):
            grad = torch.autograd.grad(
                z_next_i[0, row], z_i,
                retain_graph=(row < d - 1),
            )[0]
            J[row, :] = grad[0]

        jacobians[i] = J.detach().cpu().numpy()

        if (i + 1) % 10 == 0:
            print(f"    Jacobian {i+1}/{n_points}", end="\r", flush=True)

    print()
    return jacobians


# ---------------------------------------------------------------------------
# Diagnostics (shared for K from global fit or from local Jacobians)
# ---------------------------------------------------------------------------

_THRESHOLDS = {
    "henrici":             (0.1, 0.3),
    "kappa_V":             (1e3, 1e6),
    "transient_ratio_max": (2.0, 5.0),
}


def _verdict(key: str, val: float) -> str:
    w, f = _THRESHOLDS[key]
    if val < w:   return "OK  "
    if val < f:   return "WARN"
    return "FAIL"


def analyze_operator(K: np.ndarray, max_h: int = 40) -> dict:
    """Run the three diagnostics on a single d×d matrix K."""
    d = K.shape[0]

    # (1) Non-normality
    KtK = K.T @ K
    KKt = K @ K.T
    comm_F = float(np.linalg.norm(KtK - KKt, "fro"))
    K_F_sq = float(np.linalg.norm(K, "fro") ** 2)
    henrici = comm_F / (K_F_sq + 1e-12)

    # (2) Eigendecomposition
    eigenvalues, V = np.linalg.eig(K)
    rho    = float(np.max(np.abs(eigenvalues)))
    kappa  = float(np.linalg.cond(V))

    # (3) Transient
    op_norms: list[float] = []
    Kh = np.eye(d, dtype=np.float64)
    for _ in range(max_h):
        Kh = Kh @ K
        op_norms.append(float(np.linalg.norm(Kh, 2)))

    spec_pred = np.array([rho ** h for h in range(1, max_h + 1)])
    ratio     = np.array(op_norms) / (spec_pred + 1e-12)
    peak_h    = int(np.argmax(ratio)) + 1

    return {
        "henrici":               henrici,
        "commutator_norm":       comm_F,
        "K_frob_sq":             K_F_sq,
        "eigenvalues":           eigenvalues,
        "spectral_radius":       rho,
        "kappa_V":               kappa,
        "op_norms":              op_norms,
        "spectral_pred":         spec_pred.tolist(),
        "transient_ratio":       ratio.tolist(),
        "transient_ratio_max":   float(np.max(ratio)),
        "transient_ratio_peak_h": peak_h,
    }


def analyze_jacobians(jacobians: np.ndarray, max_h: int = 10) -> dict:
    """
    Compute per-point diagnostics on a batch of Jacobians (N, d, d).

    For the transient check we use a smaller max_h (local behavior
    is most relevant over a few steps, not long horizons).
    Returns median + percentile statistics across operating points.
    """
    n = jacobians.shape[0]
    henricis, kappas, rhos, trans_maxes = [], [], [], []

    for i in range(n):
        J = jacobians[i]
        KtK  = J.T @ J
        KKt  = J @ J.T
        comm = float(np.linalg.norm(KtK - KKt, "fro"))
        K_F2 = float(np.linalg.norm(J, "fro") ** 2)
        henricis.append(comm / (K_F2 + 1e-12))

        _, V  = np.linalg.eig(J)
        kappas.append(float(np.linalg.cond(V)))
        eigs  = np.linalg.eigvals(J)
        rho_i = float(np.max(np.abs(eigs)))
        rhos.append(rho_i)

        Jh  = np.eye(J.shape[0], dtype=np.float64)
        tr_max = 0.0
        for h in range(1, max_h + 1):
            Jh = Jh @ J
            pred = rho_i ** h
            tr_max = max(tr_max, float(np.linalg.norm(Jh, 2)) / (pred + 1e-12))
        trans_maxes.append(tr_max)

    def pct(arr, p):
        return float(np.percentile(arr, p))

    return {
        "henrici_median":   np.median(henricis),
        "henrici_p75":      pct(henricis, 75),
        "henrici_p90":      pct(henricis, 90),
        "kappa_V_median":   np.median(kappas),
        "kappa_V_p75":      pct(kappas, 75),
        "kappa_V_p90":      pct(kappas, 90),
        "rho_median":       np.median(rhos),
        "rho_p90":          pct(rhos, 90),
        "transient_median": np.median(trans_maxes),
        "transient_p75":    pct(trans_maxes, 75),
        "transient_p90":    pct(trans_maxes, 90),
        "all_henricis":     np.array(henricis),
        "all_kappas":       np.array(kappas),
        "all_rhos":         np.array(rhos),
        "all_transients":   np.array(trans_maxes),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _bar(key: str, val: float) -> str:
    v = _verdict(key, val)
    return f"{val:12.4g}  [{v}]"


def print_global_report(res: dict, mse: float, r2: float) -> None:
    print("\n── Global linear fit  z' ≈ Kz + Ba ─────────────────────────────")
    print(f"   MSE = {mse:.6f}   R² = {r2:.4f}", end="")
    if r2 < 0.5:
        print("  (low R²: dynamics are highly nonlinear; global K is a rough proxy)")
    elif r2 < 0.7:
        print("  (moderate R²: interpret with caution)")
    else:
        print()

    h  = res["henrici"]
    kv = res["kappa_V"]
    tr = res["transient_ratio_max"]

    print(f"   (1) Henrici               = {_bar('henrici', h)}")
    print(f"   (2) kappa(V)              = {_bar('kappa_V', kv)}")
    print(f"       spectral radius rho   = {res['spectral_radius']:.4f}")
    print(f"   (3) transient ratio max   = {_bar('transient_ratio_max', tr)}"
          f"  (peak at h={res['transient_ratio_peak_h']})")


def print_jac_report(jres: dict) -> None:
    hm  = jres["henrici_median"]
    h90 = jres["henrici_p90"]
    km  = jres["kappa_V_median"]
    k90 = jres["kappa_V_p90"]
    rm  = jres["rho_median"]
    tm  = jres["transient_median"]
    t90 = jres["transient_p90"]

    print("\n── Local Jacobian analysis  J = ∂next/∂z ─────────────────────────")
    print(f"   (1) Henrici  median={hm:.4f}  p90={h90:.4f}  [{_verdict('henrici', hm)}]")
    print(f"   (2) kappa(V) median={km:.2e}  p90={k90:.2e}  [{_verdict('kappa_V', km)}]")
    print(f"       rho(J)   median={rm:.4f}")
    print(f"   (3) transient (h≤10)  median={tm:.2f}x  p90={t90:.2f}x  "
          f"[{_verdict('transient_ratio_max', tm)}]")


def print_summary(jres: dict) -> None:
    """Final verdict based on local Jacobians (more reliable than global fit)."""
    hm  = jres["henrici_median"]
    km  = jres["kappa_V_median"]
    tm  = jres["transient_median"]

    n_fail = sum([
        hm  >= _THRESHOLDS["henrici"][1],
        km  >= _THRESHOLDS["kappa_V"][1],
        tm  >= _THRESHOLDS["transient_ratio_max"][1],
    ])
    n_warn = sum([
        _THRESHOLDS["henrici"][0]             <= hm  < _THRESHOLDS["henrici"][1],
        _THRESHOLDS["kappa_V"][0]             <= km  < _THRESHOLDS["kappa_V"][1],
        _THRESHOLDS["transient_ratio_max"][0] <= tm  < _THRESHOLDS["transient_ratio_max"][1],
    ])

    sep = "=" * 66
    print(f"\n{sep}")
    print("  SUMMARY  (based on local Jacobians)")
    print(sep)
    if n_fail == 0 and n_warn == 0:
        print("  PASS  — Diagonal Koopman is REASONABLE for this latent space.")
        print("  Block-diagonal still recommended for locomotion gait modes.")
    elif n_fail == 0:
        print(f"  WARN  — {n_warn}/3 checks borderline.")
        print("  Block-diagonal (2×2 rotation-scaling) recommended over scalar-diagonal.")
    elif n_fail == 1:
        print("  CAUTION  — 1/3 checks FAILED.")
        print("  Block-diagonal or DPLR recommended over scalar-diagonal Koopman.")
    else:
        print(f"  FAIL  — {n_fail}/3 checks FAILED.")
        print("  Diagonal Koopman is INAPPROPRIATE.")
        if km >= 1e6 or tm >= 5.0:
            print("  Recommended: DPLR (diagonal-plus-low-rank) or successor representation.")
        else:
            print("  Recommended: block-diagonal (locomotion) or DPLR (contact-rich).")
    print(sep + "\n")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def save_plots(
    global_res: dict,
    jres: dict,
    r2: float,
    save_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle(
        f"Koopman Diagnostics — dog-run MLP baseline\n"
        f"Global fit R²={r2:.3f}   "
        f"Jacobian Henrici (median)={jres['henrici_median']:.3f}   "
        f"κ(V) (median)={jres['kappa_V_median']:.1e}   "
        f"Transient (median)={jres['transient_median']:.1f}×",
        fontsize=10,
    )

    # --- Row 0: Global fit ---
    # 0,0: Eigenvalue spectrum
    ax = axes[0, 0]
    eigs  = global_res["eigenvalues"]
    theta = np.linspace(0, 2 * np.pi, 400)
    rho   = global_res["spectral_radius"]
    ax.plot(np.cos(theta), np.sin(theta), "k--", lw=0.7, label="unit circle")
    ax.plot(rho * np.cos(theta), rho * np.sin(theta), "r--", lw=0.7, label=f"ρ={rho:.2f}")
    ax.scatter(eigs.real, eigs.imag, s=4, alpha=0.3, c="steelblue")
    ax.set_aspect("equal")
    ax.set_xlabel("Re(λ)")
    ax.set_ylabel("Im(λ)")
    ax.set_title(f"Global K — eigenvalue spectrum\nR²={r2:.3f}  κ(V)={global_res['kappa_V']:.1e}")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.2)

    # 0,1: Transient (global)
    ax = axes[0, 1]
    h_vals = np.arange(1, len(global_res["op_norms"]) + 1)
    ax.semilogy(h_vals, global_res["op_norms"],  "b-",  lw=1.5, label="||K^h||_op")
    ax.semilogy(h_vals, global_res["spectral_pred"], "r--", lw=1.5, label="ρ^h")
    ax.set_xlabel("h")
    ax.set_ylabel("||K^h||")
    ax.set_title(f"Global K — transient\npeak = {global_res['transient_ratio_max']:.1f}× at h={global_res['transient_ratio_peak_h']}")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.2)

    # 0,2: Global summary bar
    ax = axes[0, 2]
    labels = ["Henrici", "log₁₀κ(V)", "log₁₀\ntransient"]
    vals = [
        global_res["henrici"],
        np.log10(max(global_res["kappa_V"], 1.0)),
        np.log10(max(global_res["transient_ratio_max"], 1.0)),
    ]
    fail_t = [
        np.log10(max(_THRESHOLDS["henrici"][1], 1e-9)),
        np.log10(_THRESHOLDS["kappa_V"][1]),
        np.log10(_THRESHOLDS["transient_ratio_max"][1]),
    ]
    warn_t = [
        np.log10(max(_THRESHOLDS["henrici"][0], 1e-9)),
        np.log10(_THRESHOLDS["kappa_V"][0]),
        np.log10(_THRESHOLDS["transient_ratio_max"][0]),
    ]
    log_vals = [np.log10(max(v, 1e-9)) if i > 0 else v for i, v in enumerate(vals)]
    # henrici not log, others log
    display = [vals[0], np.log10(max(vals[1], 1.0)), np.log10(max(vals[2], 1.0))]
    colors = ["#d62728" if d >= f else ("#ff7f0e" if d >= w else "#2ca02c")
              for d, w, f in zip(display, warn_t, fail_t)]
    ax.bar(labels, display, color=colors, alpha=0.8)
    for w, f in zip(warn_t, fail_t):
        ax.axhline(w, color="orange", ls="--", lw=0.8, alpha=0.7)
        ax.axhline(f, color="red",    ls="--", lw=0.8, alpha=0.7)
    ax.set_title("Global K — summary")
    ax.set_ylabel("value (log scale for κ, transient)")
    ax.grid(True, axis="y", alpha=0.2)

    # --- Row 1: Jacobian analysis ---
    # 1,0: Henrici distribution
    ax = axes[1, 0]
    ax.hist(jres["all_henricis"], bins=20, color="steelblue", alpha=0.7, edgecolor="white")
    ax.axvline(_THRESHOLDS["henrici"][0], color="orange", ls="--", label=f"warn={_THRESHOLDS['henrici'][0]}")
    ax.axvline(_THRESHOLDS["henrici"][1], color="red",    ls="--", label=f"fail={_THRESHOLDS['henrici'][1]}")
    ax.set_xlabel("Henrici index")
    ax.set_ylabel("count")
    ax.set_title(f"Jacobians — Henrici\nmedian={jres['henrici_median']:.4f}  p90={jres['henrici_p90']:.4f}")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.2)

    # 1,1: kappa_V distribution
    ax = axes[1, 1]
    log_kappas = np.log10(np.clip(jres["all_kappas"], 1.0, None))
    ax.hist(log_kappas, bins=20, color="steelblue", alpha=0.7, edgecolor="white")
    ax.axvline(np.log10(_THRESHOLDS["kappa_V"][0]), color="orange", ls="--")
    ax.axvline(np.log10(_THRESHOLDS["kappa_V"][1]), color="red",    ls="--")
    ax.set_xlabel("log₁₀ κ(V)")
    ax.set_ylabel("count")
    ax.set_title(f"Jacobians — κ(V)\nmedian={jres['kappa_V_median']:.2e}  p90={jres['kappa_V_p90']:.2e}")
    ax.grid(True, alpha=0.2)

    # 1,2: transient distribution
    ax = axes[1, 2]
    ax.hist(jres["all_transients"], bins=20, color="steelblue", alpha=0.7, edgecolor="white")
    ax.axvline(_THRESHOLDS["transient_ratio_max"][0], color="orange", ls="--",
               label=f"warn={_THRESHOLDS['transient_ratio_max'][0]}")
    ax.axvline(_THRESHOLDS["transient_ratio_max"][1], color="red",    ls="--",
               label=f"fail={_THRESHOLDS['transient_ratio_max'][1]}")
    ax.set_xlabel("transient amplification (×)")
    ax.set_ylabel("count")
    ax.set_title(f"Jacobians — transient ratio (h≤10)\nmedian={jres['transient_median']:.2f}×  p90={jres['transient_p90']:.2f}×")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    out = save_dir / "diagnostics.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(config_name="config", config_path=".", version_base=None)
def main(cfg: DictConfig) -> None:
    assert torch.cuda.is_available(), "CUDA required"

    n_samples = int(cfg.get("n_samples", 20000))
    n_jac     = int(cfg.get("n_jac",     100))
    max_h     = int(cfg.get("max_h",     40))
    save_K    = bool(cfg.get("save_K",   False))

    cfg = parse_cfg(cfg)
    set_seed(cfg.seed)
    make_env(cfg)        # populates obs_shape, action_dim, episode_length

    # --- Load agent ---
    agent = TDMPC2(cfg)
    ckpt  = cfg.checkpoint
    assert os.path.exists(ckpt), f"Checkpoint not found: {ckpt}"
    agent.load(ckpt)
    agent.model.eval()

    device = str(next(agent.model.parameters()).device)

    print(f"\nCheckpoint : {ckpt}")
    print(f"Task       : {cfg.task}   latent_dim={cfg.latent_dim}   action_dim={cfg.action_dim}")
    print(f"n_samples={n_samples}   n_jac={n_jac}   max_h={max_h}")

    # ── A) Global linear fit ──────────────────────────────────────────────
    print(f"\n[A] Collecting {n_samples} latent transitions (policy actions) ...")
    z, a, z_next = collect_transitions_policy(agent, n_samples, device)

    print("[A] Fitting global linear Koopman K ...")
    K, B, mse, r2 = fit_linear_koopman(z, a, z_next)
    print(f"    K shape = {K.shape}   MSE = {mse:.6f}   R² = {r2:.4f}")

    print("[A] Analyzing global K ...")
    global_res = analyze_operator(K, max_h=max_h)

    # ── B) Local Jacobian analysis ────────────────────────────────────────
    print(f"\n[B] Computing Jacobians at {n_jac} operating points ...")
    jacobians = compute_jacobians(agent, n_points=n_jac, device=device)

    print("[B] Analyzing per-point Jacobians ...")
    jres = analyze_jacobians(jacobians, max_h=min(10, max_h))

    # ── Report ────────────────────────────────────────────────────────────
    print_global_report(global_res, mse, r2)
    print_jac_report(jres)
    print_summary(jres)

    # ── Save ──────────────────────────────────────────────────────────────
    save_dir = Path(cfg.work_dir) / "koopman_diagnostics"
    save_dir.mkdir(parents=True, exist_ok=True)

    save_plots(global_res, jres, r2, save_dir)

    npz = {
        "r2":                    r2,
        "mse":                   mse,
        # global
        "global_henrici":        global_res["henrici"],
        "global_kappa_V":        global_res["kappa_V"],
        "global_rho":            global_res["spectral_radius"],
        "global_transient_max":  global_res["transient_ratio_max"],
        "global_op_norms":       np.array(global_res["op_norms"]),
        "global_spectral_pred":  np.array(global_res["spectral_pred"]),
        "global_eig_real":       global_res["eigenvalues"].real,
        "global_eig_imag":       global_res["eigenvalues"].imag,
        # jacobian
        "jac_henrici_all":       jres["all_henricis"],
        "jac_kappa_V_all":       jres["all_kappas"],
        "jac_rho_all":           jres["all_rhos"],
        "jac_transient_all":     jres["all_transients"],
    }
    if save_K:
        npz["K"] = K
        npz["B"] = B
        npz["jacobians"] = jacobians

    np.savez(save_dir / "results.npz", **npz)
    print(f"  Results saved: {save_dir / 'results.npz'}")


if __name__ == "__main__":
    main()
