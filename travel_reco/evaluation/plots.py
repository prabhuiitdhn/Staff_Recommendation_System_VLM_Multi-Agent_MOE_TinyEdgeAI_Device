"""Charts for the metrics report (matplotlib, headless)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_methods(cold: pd.DataFrame, warm: pd.DataFrame, out: str | Path) -> None:
    order = [m for m in ["random", "popularity", "only_interest", "only_collab", "only_cost", "only_context",
                         "only_vision", "moe_hand_weights", "moe_tuned"] if m in cold.index]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, col, title in zip(axes[:2], ["NDCG@10", "HR@5"], ["NDCG@10 (higher = better)", "HitRate@5 (higher = better)"]):
        x = range(len(order))
        ax.bar([i - 0.2 for i in x], cold.loc[order, col], 0.4, label="cold users (primary)", color="#2b6cb0")
        ax.bar([i + 0.2 for i in x], warm.loc[order, col], 0.4, label="warm users", color="#a0aec0")
        ax.set_xticks(list(x))
        ax.set_xticklabels(order, rotation=45, ha="right")
        ax.set_title(title)
        ax.legend()
    ax = axes[2]
    ax.bar(range(len(order)), cold.loc[order, "BudgetViol@5"], color="#c53030")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha="right")
    ax.set_title("Budget violation@5 (cold users, lower = better)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_ablation(cold: pd.DataFrame, out: str | Path) -> None:
    names = [m for m in cold.index if m.startswith("moe_tuned") or m == "moe_hand_weights"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(names, cold.loc[names, "Objective"], color="#2f855a")
    ax.set_title("Ablations: objective = NDCG@10 - 0.5 x BudgetViol@5 - 0.3 x CostRatio@5 (cold users)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_latency(stage_ms: dict, out: str | Path) -> None:
    items = {k.replace("_p50_ms", ""): v for k, v in stage_ms.items() if k.endswith("_p50_ms") and not k.startswith("total")}
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(list(items), list(items.values()), color="#805ad5")
    ax.set_ylabel("p50 ms (mock LLM)")
    ax.set_title("Per-stage latency")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
