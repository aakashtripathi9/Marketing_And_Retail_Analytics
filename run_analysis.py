"""CLI runner for Marketing & Retail Revenue and Market Basket Analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Ensure src/ is importable when invoked directly as `python run_analysis.py`.
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retail_analytics.loader import (
    build_order_line_items,
    load_retail_dataset,
    read_xlsx_sheet,
)
from retail_analytics.market_basket import (
    generate_association_rules,
    prepare_baskets,
    run_apriori,
)
from retail_analytics.revenue import (
    compute_kpis,
    compute_monthly_trends,
    compute_pareto_breakdown,
    compute_payment_summary,
    compute_state_summary,
)
from retail_analytics.visuals import generate_all_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run revenue Pareto and market basket analysis on Retail_dataset.xlsx."
    )
    parser.add_argument(
        "--workbook",
        type=Path,
        default=PROJECT_ROOT / "Retail_dataset.xlsx",
        help="Path to the raw multi-sheet Excel workbook.",
    )
    parser.add_argument(
        "--cleaned-workbook",
        type=Path,
        default=PROJECT_ROOT / "Retail_Dataset_Cleaned.xlsx",
        help="Optional path to the cleaned flat Excel workbook for reconciliation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Directory where CSV tables, JSON summary, and charts are saved.",
    )
    parser.add_argument(
        "--min-support-all",
        type=float,
        default=0.0002,
        help="Minimum support for category Apriori across all delivered orders.",
    )
    parser.add_argument(
        "--min-support-multi",
        type=float,
        default=0.005,
        help="Minimum support for category Apriori within multi-category baskets.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading workbook: {args.workbook}")
    dataset = load_retail_dataset(args.workbook)
    line_items = build_order_line_items(dataset, delivered_only=True)

    kpis = compute_kpis(line_items, dataset.orders, dataset.payments)
    kpis["duplicate_customer_rows_in_raw"] = int(
        dataset.customers.duplicated(subset=["customer_id"]).sum()
    )
    kpis["line_item_duplicates"] = int(
        line_items.duplicated(subset=["order_id", "order_item_id"]).sum()
    )

    if args.cleaned_workbook.exists():
        cleaned_df = read_xlsx_sheet(args.cleaned_workbook, "Sheet1")
        kpis["cleaned_workbook_rows"] = int(len(cleaned_df))
        kpis["cleaned_workbook_unique_orders"] = int(cleaned_df["order_id"].nunique())

    category_pareto = compute_pareto_breakdown(line_items, group_col="product_category_name")
    product_pareto = compute_pareto_breakdown(line_items, group_col="product_id")
    monthly_trends = compute_monthly_trends(line_items)
    delivered_ids = set(line_items["order_id"].unique())
    payment_summary = compute_payment_summary(dataset.payments, valid_order_ids=delivered_ids)
    state_summary = compute_state_summary(line_items)

    # 1) All delivered orders — category level
    all_cat_baskets = prepare_baskets(line_items, item_col="product_category_name", min_basket_size=1)
    freq_all_cat = run_apriori(all_cat_baskets, min_support=args.min_support_all, max_len=3)
    rules_all_cat = generate_association_rules(freq_all_cat, min_confidence=0.02, min_lift=1.0, min_count=2)

    # 2) Multi-category orders (>= 2 distinct categories in same order)
    multi_cat_baskets = prepare_baskets(line_items, item_col="product_category_name", min_basket_size=2)
    freq_multi_cat = run_apriori(multi_cat_baskets, min_support=args.min_support_multi, max_len=3)
    rules_multi_cat = generate_association_rules(freq_multi_cat, min_confidence=0.05, min_lift=1.0, min_count=2)

    # 3) Multi-category orders excluding dominant catch-all 'toys' category
    non_toys_baskets = prepare_baskets(
        line_items,
        item_col="product_category_name",
        min_basket_size=2,
        exclude_items={"toys"},
    )
    freq_non_toys = run_apriori(non_toys_baskets, min_support=0.04, max_len=3)
    rules_non_toys = generate_association_rules(freq_non_toys, min_confidence=0.05, min_lift=1.0, min_count=2)

    # 4) Product SKU level across multi-product orders (>= 2 distinct product_ids)
    multi_prod_baskets = prepare_baskets(line_items, item_col="product_id", min_basket_size=2)
    freq_prod = run_apriori(multi_prod_baskets, min_support=0.001, max_len=2)
    rules_prod = generate_association_rules(freq_prod, min_confidence=0.05, min_lift=1.0, min_count=3)

    kpis["baskets_all_delivered"] = len(all_cat_baskets)
    kpis["baskets_multi_category"] = len(multi_cat_baskets)
    kpis["baskets_multi_category_non_toys"] = len(non_toys_baskets)
    kpis["baskets_multi_product"] = len(multi_prod_baskets)
    kpis["rules_all_orders_count"] = len(rules_all_cat)
    kpis["rules_multi_category_count"] = len(rules_multi_cat)
    kpis["rules_non_toys_count"] = len(rules_non_toys)
    kpis["rules_product_sku_count"] = len(rules_prod)

    # Export CSV outputs
    category_pareto.to_csv(output_dir / "category_pareto.csv", index=False)
    product_pareto.head(200).to_csv(output_dir / "top_products_pareto.csv", index=False)
    monthly_trends.to_csv(output_dir / "monthly_trends.csv", index=False)
    payment_summary.to_csv(output_dir / "payment_summary.csv", index=False)
    state_summary.to_csv(output_dir / "state_revenue.csv", index=False)
    rules_all_cat.to_csv(output_dir / "basket_rules_all_orders.csv", index=False)
    rules_multi_cat.to_csv(output_dir / "basket_rules_multi_category.csv", index=False)
    rules_non_toys.to_csv(output_dir / "basket_rules_non_toys.csv", index=False)
    rules_prod.to_csv(output_dir / "basket_rules_products.csv", index=False)

    with (output_dir / "summary_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(kpis, f, indent=2)

    generated_figs = generate_all_figures(
        category_pareto=category_pareto,
        monthly_df=monthly_trends,
        payment_df=payment_summary,
        state_df=state_summary,
        multi_cat_rules=rules_multi_cat if not rules_multi_cat.empty else rules_all_cat,
        non_toys_rules=rules_non_toys,
        figures_dir=figures_dir,
    )

    print("\n=== Executive KPIs ===")
    for key, val in kpis.items():
        print(f"  {key}: {val}")

    print("\n=== Top 10 Categories by Item Revenue ===")
    print(
        category_pareto[
            [
                "rank",
                "product_category_name",
                "item_revenue",
                "order_count",
                "revenue_share_pct",
                "cumulative_share_pct",
                "abc_tier",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )

    print("\n=== Top 10 Multi-Category Association Rules ===")
    if not rules_multi_cat.empty:
        print(
            rules_multi_cat[
                ["antecedents", "consequents", "co_occurrence_count", "support", "confidence", "lift"]
            ]
            .head(10)
            .to_string(index=False)
        )
    else:
        print("  No rules met thresholds.")

    print(f"\nGenerated {len(generated_figs)} charts in {figures_dir}")


if __name__ == "__main__":
    main()
