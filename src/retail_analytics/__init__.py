"""Modular revenue and market basket analytics for retail e-commerce data."""

from .loader import RetailDataset, build_order_line_items, load_retail_dataset
from .market_basket import generate_association_rules, prepare_baskets, run_apriori
from .revenue import (
    compute_kpis,
    compute_monthly_trends,
    compute_pareto_breakdown,
    compute_payment_summary,
    compute_state_summary,
)

__all__ = [
    "RetailDataset",
    "build_order_line_items",
    "compute_kpis",
    "compute_monthly_trends",
    "compute_pareto_breakdown",
    "compute_payment_summary",
    "compute_state_summary",
    "generate_association_rules",
    "load_retail_dataset",
    "prepare_baskets",
    "run_apriori",
]
