"""Generate self-contained educational figures for Policy Gradient (REINFORCE).

Run from the repo root:
    .venv/bin/python src/rl_gym/algorithms/policy_gradient/make_visuals.py

Outputs (embedded in ./README.md):
    src/rl_gym/algorithms/policy_gradient/assets/pg_intuition.png
    src/rl_gym/algorithms/policy_gradient/assets/pg_why_baseline.png
    src/rl_gym/algorithms/policy_gradient/assets/pg_variance_bridge.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from rl_gym.algorithms.policy_gradient.reinforce import REINFORCE
from rl_gym.core.seed import seed_everything
from rl_gym.core.types import Transition
from rl_gym.envs.classic.box_adapter import GymBoxAdapter
from rl_gym.policies.mlp.agents import MLPPolicyAgent

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

# Colorblind-safe palette (Okabe–Ito inspired)
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
SLATE = "#4A5568"
LIGHT_GRAY = "#E2E8F0"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SLATE)
    ax.spines["bottom"].set_color(SLATE)
    ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def make_intuition_figure(out_path: Path) -> None:
    """Visual 1: How a policy gradient step shifts discrete & continuous policies."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel A: Discrete softmax policy shift
    actions = ["Left", "Stay", "Right"]
    x = np.arange(len(actions))
    width = 0.34
    logits_before = np.array([0.2, 0.5, 0.0])
    probs_before = np.exp(logits_before) / np.exp(logits_before).sum()

    # Exact policy gradient step on logits for sampled action a=2 ("Right") with A_t = +1.5
    chosen = 2
    adv = 1.5
    lr = 0.65
    one_hot = np.zeros_like(probs_before)
    one_hot[chosen] = 1.0
    grad_log_pi = one_hot - probs_before  # ∇_z log π(a|s)
    logits_after = logits_before + lr * adv * grad_log_pi
    probs_after = np.exp(logits_after) / np.exp(logits_after).sum()

    bars1 = ax1.bar(
        x - width / 2, probs_before, width, label=r"Before update $\pi_\theta(a \mid s)$",
        color="#94A3B8", edgecolor="white", linewidth=0.8, zorder=3,
    )
    bars2 = ax1.bar(
        x + width / 2, probs_after, width, label=r"After ($A_t = +1.5$ on 'Right')",
        color=BLUE, edgecolor="white", linewidth=0.8, zorder=3,
    )
    ax1.annotate(
        "Sampled action\n$A_t > 0$ pulls prob up",
        xy=(2 + width / 2, probs_after[2] + 0.03),
        xytext=(1.82, 0.66),
        arrowprops={"arrowstyle": "->", "color": GREEN, "lw": 1.6},
        fontsize=8.8, color=GREEN, fontweight="bold", ha="center",
    )
    ax1.annotate(
        "Other actions drop\n(sum stays 1)",
        xy=(1 + width / 2, probs_after[1] + 0.03),
        xytext=(0.52, 0.53),
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.3},
        fontsize=8.5, color=RED, ha="center",
    )
    for bar in (*bars1, *bars2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=8, color=SLATE)
    ax1.set_xticks(x, actions, fontsize=10)
    ax1.set_ylim(0, 0.80)
    ax1.set_ylabel(r"Probability $\pi_\theta(a \mid s)$", fontsize=10)
    ax1.set_title(
        "A. Discrete Policy (Softmax)\n"
        + r"$\nabla_z \ln \pi(a \mid s) = \mathbf{1}_a - \pi(\cdot \mid s)$",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_ax(ax1)

    # Panel B: Continuous Gaussian policy shift
    a_grid = np.linspace(-3.0, 3.5, 400)
    sigma = 0.75
    mu_before = 0.0
    mu_pos = 0.55
    mu_neg = -0.42
    sampled_a = 1.05

    def normal_pdf(z: np.ndarray, mu: float, sd: float) -> np.ndarray:
        return (1.0 / (sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((z - mu) / sd) ** 2)

    ax2.plot(a_grid, normal_pdf(a_grid, mu_before, sigma), color="#64748B", lw=2.0,
             linestyle="--", label=r"Before ($\mu = 0.0$)")
    ax2.plot(a_grid, normal_pdf(a_grid, mu_pos, sigma), color=GREEN, lw=2.2,
             label=r"If $A_t > 0$ (pull $\mu$ toward $a$)")
    ax2.plot(a_grid, normal_pdf(a_grid, mu_neg, sigma), color=RED, lw=2.0,
             linestyle="-.", label=r"If $A_t < 0$ (push $\mu$ away from $a$)")
    ax2.axvline(sampled_a, color=ORANGE, lw=2.0, linestyle=":", zorder=2)
    ax2.text(sampled_a + 0.10, 0.59, f"Sampled\n$a = {sampled_a}$",
             color="#B45309", fontsize=8.8, fontweight="bold", va="top")

    ax2.annotate("", xy=(mu_pos, 0.555), xytext=(mu_before, 0.555),
                 arrowprops={"arrowstyle": "->", "color": GREEN, "lw": 2.0})
    ax2.annotate("", xy=(mu_neg, 0.51), xytext=(mu_before, 0.51),
                 arrowprops={"arrowstyle": "->", "color": RED, "lw": 2.0})
    ax2.set_ylim(0, 0.72)
    ax2.set_xlabel(r"Continuous Action $a$", fontsize=10)
    ax2.set_ylabel(r"Density $\pi_\theta(a \mid s)$", fontsize=10)
    ax2.set_title(
        "B. Continuous Policy (Gaussian)\n"
        + r"$\nabla_\mu \ln \pi(a \mid s) = (a - \mu) / \sigma^2$",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_ax(ax2)

    fig.suptitle(
        r"Policy Gradient Intuition: "
        r"$\theta \leftarrow \theta + \alpha \, \hat{A}_t \, "
        r"\nabla_\theta \ln \pi_\theta(A_t \mid S_t)$",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def _run_cartpole_reinforce(
    *,
    use_baseline: bool,
    normalize_returns: bool,
    seeds: tuple[int, ...] = (0, 1, 2),
    num_episodes: int = 200,
    max_steps: int = 500,
) -> np.ndarray:
    """Run actual rl-gym REINFORCE on CartPole-v1 and return shape (len(seeds), num_episodes)."""
    all_returns = np.zeros((len(seeds), num_episodes), dtype=np.float32)
    for s_idx, seed in enumerate(seeds):
        seed_everything(seed)
        env = GymBoxAdapter("CartPole-v1")
        try:
            agent = MLPPolicyAgent(
                obs_dim=env.obs_dim,
                action_dim=env.action_dim,
                is_discrete=True,
                hidden_dims=(64, 64),
                activation="tanh",
                use_baseline=use_baseline,
                seed=seed,
            ).to("cpu")
            algo = REINFORCE(
                agent=agent,
                gamma=0.99,
                lr_policy=2e-3,
                lr_value=5e-3,
                normalize_returns=normalize_returns,
                entropy_coef=0.01,
            )
            for ep in range(num_episodes):
                obs, _ = env.reset(seed=seed + ep * 17)
                traj: list[Transition[np.ndarray, int]] = []
                ep_ret = 0.0
                for _ in range(max_steps):
                    out = agent.act(obs)
                    assert isinstance(out.action, int)
                    res = env.step(out.action)
                    traj.append(
                        Transition(
                            obs=obs,
                            action=out.action,
                            reward=res.reward,
                            next_obs=res.obs,
                            terminated=res.terminated,
                            truncated=res.truncated,
                            log_prob=out.log_prob,
                            value=out.value,
                        )
                    )
                    ep_ret += float(res.reward)
                    obs = res.obs
                    if res.done:
                        break
                algo.update(traj)
                all_returns[s_idx, ep] = ep_ret
        finally:
            env.close()
    return all_returns


def _smooth(arr: np.ndarray, window: int = 15) -> np.ndarray:
    kernel = np.ones(window, dtype=np.float32) / window
    return np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"), axis=1, arr=arr)


def make_baseline_figure(out_path: Path) -> None:
    """Visual 2: Why a baseline slashes variance (toy gradient distribution + real CartPole)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel A: Exact gradient variance on a 1D Gaussian bandit with positive rewards
    rng = np.random.default_rng(7)
    n_samples = 4000
    mu, sigma = 0.0, 1.0
    a = rng.normal(mu, sigma, size=n_samples)
    # True reward r(a) = 100 + 2.0 * a + noise (all positive, like CartPole!)
    r = 100.0 + 2.0 * a + rng.normal(0.0, 0.5, size=n_samples)
    score = (a - mu) / (sigma**2)
    g_raw = r * score
    g_base = (r - 100.0) * score

    # Plot raw gradient spread with a zoomed inset showing the baseline distribution clearly
    bins = np.linspace(-260, 260, 55)
    ax1.hist(g_raw, bins=bins, density=True, alpha=0.55, color=RED,
             label=f"No baseline: mean={g_raw.mean():.2f}, std={g_raw.std():.1f}")
    ax1.axvline(
        2.0, color="#111827", lw=1.5, linestyle="--", label=r"True $\nabla_\mu J(\mu) = 2.0$"
    )
    ax1.hist(g_base, bins=np.linspace(-25, 25, 35), density=True, alpha=0.80, color=GREEN,
             label=f"Baseline ($b=100$): mean={g_base.mean():.2f}, std={g_base.std():.1f}")
    ax1.set_xlim(-260, 260)
    ax1.set_ylim(0, 0.23)
    ax1.set_xlabel(r"Single-sample gradient estimate $\hat{g}$", fontsize=10)
    ax1.set_ylabel("Density", fontsize=10)
    ax1.set_title("A. Same Expected Gradient, ~35× Smaller Std\n"
                  + r"($R = 100 + 2a + \varepsilon$, all rewards positive)",
                  fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(frameon=False, fontsize=8.2, loc="upper left")
    _style_ax(ax1)

    # Zoomed inset for Panel A
    ax_in = ax1.inset_axes([0.57, 0.34, 0.40, 0.40])
    ax_in.hist(g_raw, bins=np.linspace(-15, 19, 30), density=True, alpha=0.45, color=RED)
    ax_in.hist(g_base, bins=np.linspace(-15, 19, 30), density=True, alpha=0.80, color=GREEN)
    ax_in.axvline(2.0, color="#111827", lw=1.2, linestyle="--")
    ax_in.set_xlim(-12, 16)
    ax_in.set_title("Zoom: [-12, 16]", fontsize=7.8, color=SLATE)
    ax_in.tick_params(labelsize=7)
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)

    # Panel B: Real CartPole-v1 learning curves from rl_gym REINFORCE
    num_episodes = 200
    window = 15
    x = np.arange(window, num_episodes + 1)

    configs = [
        ("No baseline, raw $G_t$", False, False, RED, "--"),
        ("Learned baseline $V_w(s)$", True, False, ORANGE, "-."),
        ("Baseline + standardize (default)", True, True, BLUE, "-"),
    ]
    for label, use_b, norm_r, color, ls in configs:
        rets = _run_cartpole_reinforce(
            use_baseline=use_b, normalize_returns=norm_r, seeds=(0, 1, 2), num_episodes=num_episodes
        )
        sm = _smooth(rets, window=window)
        mean = sm.mean(axis=0)
        std = sm.std(axis=0)
        ax2.plot(x, mean, color=color, lw=2.1, linestyle=ls, label=label)
        ax2.fill_between(x, mean - std, mean + std, color=color, alpha=0.14)

    ax2.set_xlabel("Episode", fontsize=10)
    ax2.set_ylabel(f"Return ({window}-ep moving avg)", fontsize=10)
    ax2.set_title("B. Real CartPole-v1 Ablation (3 seeds, mean ± std)\n"
                  "Directly from rl_gym REINFORCE",
                  fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(frameon=False, fontsize=8.4, loc="upper left")
    ax2.set_ylim(0, 560)
    _style_ax(ax2)

    fig.suptitle(
        r"Why Subtract a Baseline? "
        r"$\mathbb{E}[b(S_t)\nabla_\theta \ln \pi_\theta(A_t \mid S_t)] = 0$ "
        "(Unbiased, Much Lower Variance)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def make_variance_bridge_figure(out_path: Path) -> None:
    """Visual 3: Credit-assignment weight decay (1-step TD vs GAE(λ) vs MC/REINFORCE)."""
    fig, ax = plt.subplots(figsize=(10.2, 4.1), dpi=160)
    fig.patch.set_facecolor("white")

    k = np.arange(0, 21)
    gamma = 0.99
    curves = [
        (
            r"One-Step AC  ($\lambda = 0$): only $\delta_t$ — low variance, higher bias",
            0.0, RED, "o-",
        ),
        (r"A2C + GAE  ($\lambda = 0.90$): smooth blend of TD errors", 0.90, ORANGE, "s-"),
        (r"A2C + GAE  ($\lambda = 0.95$): repo default", 0.95, GREEN, "^-"),
        (
            r"REINFORCE / MC  ($\lambda = 1.0$): full return $G_t$ — unbiased, high variance",
            1.0, BLUE, "D-",
        ),
    ]
    for label, lam, color, fmt in curves:
        if lam == 0.0:
            weights = np.zeros_like(k, dtype=np.float64)
            weights[0] = 1.0
        else:
            weights = np.power(gamma * lam, k, dtype=np.float64)
        ax.plot(k, weights, fmt, color=color, lw=2.0, markersize=4.5, label=label)

    ax.annotate(
        "Future noise piles up here\n(why MC / REINFORCE is noisy)",
        xy=(15, (gamma * 1.0) ** 15),
        xytext=(14.0, 0.68),
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.4},
        fontsize=8.8, color=BLUE, ha="center",
    )
    ax.annotate(
        "Bootstraps immediately via $V_w(S_{t+1})$\n(why One-Step AC updates online)",
        xy=(0.2, 0.98),
        xytext=(4.3, 0.25),
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.4},
        fontsize=8.8, color=RED, ha="center",
    )

    ax.set_xticks(k[::2])
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel(
        r"Steps ahead $k$  (weight on TD error $\delta_{t+k}$ in $\hat{A}_t$)", fontsize=10
    )
    ax.set_ylabel(r"Weight $(\gamma \lambda)^k$   ($\gamma = 0.99$)", fontsize=10)
    ax.set_title(
        r"Bridge from Policy Gradient to Actor-Critic: "
        r"$\hat{A}_t^{\mathrm{GAE}(\gamma, \lambda)} = "
        r"\sum_{k=0}^{T-t-1} (\gamma \lambda)^k \delta_{t+k}$",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(
        frameon=False, fontsize=8.7, loc="upper center",
        bbox_to_anchor=(0.5, -0.17), ncol=2,
    )
    _style_ax(ax)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def main() -> None:
    torch.set_num_threads(1)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    make_intuition_figure(ASSETS_DIR / "pg_intuition.png")
    print("Saved assets/pg_intuition.png")
    make_baseline_figure(ASSETS_DIR / "pg_why_baseline.png")
    print("Saved assets/pg_why_baseline.png")
    make_variance_bridge_figure(ASSETS_DIR / "pg_variance_bridge.png")
    print("Saved assets/pg_variance_bridge.png")


if __name__ == "__main__":
    main()
