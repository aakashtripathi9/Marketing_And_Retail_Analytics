"""Publication-ready charts for revenue Pareto and market basket findings."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def _format_currency_k(value: float, _pos: int) -> str:
    if value >= 1_000_000:
        return f"${value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"${value / 1_000:.0f}K"
    return f"${value:.0f}"


def plot_category_pareto(category_pareto: pd.DataFrame, out_path: Path, top_n: int = 12) -> None:
    """Plot top product categories by item revenue alongside cumulative Pareto curve."""
    top = category_pareto.head(top_n).copy()
    fig, ax1 = plt.subplots(figsize=(12, 6))

    bars = ax1.bar(
        top["product_category_name"],
        top["item_revenue"],
        color="#2563eb",
        alpha=0.88,
        label="Item Revenue",
    )
    ax1.set_ylabel("Item Revenue (Currency Units)", color="#1e3a8a", fontweight="bold")
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(_format_currency_k))
    ax1.tick_params(axis="x", rotation=35)
    for label in ax1.get_xticklabels():
        label.set_ha("right")

    ax2 = ax1.twinx()
    ax2.plot(
        top["product_category_name"],
        top["cumulative_share_pct"],
        color="#dc2626",
        marker="o",
        linewidth=2.2,
        label="Cumulative Share (%)",
    )
    ax2.axhline(80.0, color="#64748b", linestyle="--", linewidth=1.2, label="80% Pareto Threshold")
    ax2.set_ylabel("Cumulative Revenue Share (%)", color="#991b1b", fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.grid(False)

    for bar, share in zip(bars, top["revenue_share_pct"]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{share:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#1e293b",
        )

    ax1.set_title(f"Top {top_n} Product Categories — Revenue Contribution & Pareto Curve", fontsize=13, fontweight="bold", pad=14)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_monthly_trends(monthly_df: pd.DataFrame, out_path: Path) -> None:
    """Plot monthly GMV bars and delivered order volume line."""
    fig, ax1 = plt.subplots(figsize=(13, 5.5))

    ax1.bar(
        monthly_df["order_month"],
        monthly_df["total_gmv"],
        color="#0ea5e9",
        alpha=0.82,
        label="Total GMV",
    )
    ax1.set_ylabel("Total GMV", color="#0369a1", fontweight="bold")
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(_format_currency_k))
    ax1.tick_params(axis="x", rotation=45)
    for label in ax1.get_xticklabels():
        label.set_ha("right")

    ax2 = ax1.twinx()
    ax2.plot(
        monthly_df["order_month"],
        monthly_df["orders"],
        color="#0f172a",
        marker="o",
        linewidth=2,
        label="Delivered Orders",
    )
    ax2.set_ylabel("Delivered Orders", color="#0f172a", fontweight="bold")
    ax2.grid(False)

    ax1.set_title("Monthly GMV & Delivered Order Volume", fontsize=13, fontweight="bold", pad=14)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_payment_methods(payment_df: pd.DataFrame, out_path: Path) -> None:
    """Plot payment value share by payment method."""
    df = payment_df.sort_values("total_payment_value", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.8))

    bars = ax.barh(df["payment_type"], df["total_payment_value"], color="#10b981", alpha=0.88)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(_format_currency_k))
    ax.set_xlabel("Total Payment Value", fontweight="bold")
    ax.set_title("Payment Value & Share by Payment Method (Delivered Orders)", fontsize=12.5, fontweight="bold", pad=12)

    max_val = df["total_payment_value"].max() if not df.empty else 1.0
    for bar, share, orders in zip(bars, df["value_share_pct"], df["order_count"]):
        ax.text(
            bar.get_width() + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{share:.1f}% ({orders:,} orders)",
            va="center",
            fontsize=9,
            color="#1e293b",
        )
    ax.set_xlim(0, max_val * 1.32)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_state_revenue(state_df: pd.DataFrame, out_path: Path, top_n: int = 10) -> None:
    """Plot top customer states by total GMV and share."""
    df = state_df.head(top_n).sort_values("total_gmv", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))

    bars = ax.barh(df["customer_state"], df["total_gmv"], color="#6366f1", alpha=0.88)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(_format_currency_k))
    ax.set_xlabel("Total GMV", fontweight="bold")
    ax.set_title(f"Top {top_n} Customer States by GMV", fontsize=12.5, fontweight="bold", pad=12)

    max_val = df["total_gmv"].max() if not df.empty else 1.0
    for bar, share, aov in zip(bars, df["gmv_share_pct"], df["aov"]):
        ax.text(
            bar.get_width() + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{share:.1f}% | AOV {aov:.0f}",
            va="center",
            fontsize=9,
            color="#1e293b",
        )
    ax.set_xlim(0, max_val * 1.32)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_association_rules(
    rules_df: pd.DataFrame,
    out_path: Path,
    top_n: int = 12,
    title: str = "Top Cross-Category Association Rules (Multi-Category Orders)",
) -> None:
    """Plot top market basket association rules ordered by lift."""
    if rules_df.empty:
        return

    df = rules_df.head(top_n).copy()
    df["rule"] = df["antecedents"] + "  ->  " + df["consequents"]
    df = df.iloc[::-1]

    fig, ax = plt.subplots(figsize=(11.5, 6))
    colors = plt.cm.YlGnBu(0.35 + 0.65 * (df["confidence"] / max(df["confidence"].max(), 1e-9)))
    bars = ax.barh(df["rule"], df["lift"], color=colors, edgecolor="#334155", linewidth=0.5)
    ax.axvline(1.0, color="#94a3b8", linestyle="--", linewidth=1.1, label="Independence Baseline (Lift = 1.0)")
    ax.set_xlabel("Lift", fontweight="bold")
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)

    max_lift = df["lift"].max()
    for bar, conf, cnt in zip(bars, df["confidence"], df["co_occurrence_count"]):
        ax.text(
            bar.get_width() + max_lift * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"Lift {bar.get_width():.2f} | Conf {conf * 100:.1f}% | n={cnt}",
            va="center",
            fontsize=8.5,
            color="#1e293b",
        )
    ax.set_xlim(0, max_lift * 1.42)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=1,
        frameon=True,
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_all_figures(
    category_pareto: pd.DataFrame,
    monthly_df: pd.DataFrame,
    payment_df: pd.DataFrame,
    state_df: pd.DataFrame,
    multi_cat_rules: pd.DataFrame,
    non_toys_rules: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Render all standard report charts and return generated file paths."""
    outputs = [
        figures_dir / "category_pareto.png",
        figures_dir / "monthly_revenue_trend.png",
        figures_dir / "payment_methods.png",
        figures_dir / "state_revenue.png",
        figures_dir / "market_basket_rules.png",
        figures_dir / "market_basket_non_toys.png",
    ]
    plot_category_pareto(category_pareto, outputs[0])
    plot_monthly_trends(monthly_df, outputs[1])
    plot_payment_methods(payment_df, outputs[2])
    plot_state_revenue(state_df, outputs[3])
    plot_association_rules(multi_cat_rules, outputs[4])
    plot_association_rules(
        non_toys_rules,
        outputs[5],
        title="Cross-Category Association Rules (Excluding 'toys' Catch-All)",
    )
    return [p for p in outputs if p.exists()]
