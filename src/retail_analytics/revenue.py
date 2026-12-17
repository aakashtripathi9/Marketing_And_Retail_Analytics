"""Revenue contribution, Pareto (ABC) segmentation, and trend calculations."""

from __future__ import annotations

import pandas as pd


def compute_kpis(
    line_items: pd.DataFrame,
    orders: pd.DataFrame,
    payments: pd.DataFrame,
) -> dict[str, float | int | str]:
    """Compute top-level commercial and operational KPIs."""
    delivered_orders = orders[orders["order_status"] == "delivered"]
    delivered_ids = set(delivered_orders["order_id"])
    delivered_payments = payments[payments["order_id"].isin(delivered_ids)]

    total_item_revenue = float(line_items["price"].sum())
    total_shipping = float(line_items["shipping_charges"].sum())
    total_gmv = float(line_items["gross_item_value"].sum())
    unique_orders = int(line_items["order_id"].nunique())
    total_items = int(len(line_items))

    return {
        "total_orders_raw": int(orders["order_id"].nunique()),
        "delivered_orders_in_orders_table": int(delivered_orders["order_id"].nunique()),
        "delivered_orders_with_items": unique_orders,
        "total_line_items": total_items,
        "unique_products_sold": int(line_items["product_id"].nunique()),
        "unique_categories": int(line_items["product_category_name"].nunique()),
        "unique_sellers": int(line_items["seller_id"].nunique()),
        "unique_customers": int(line_items["customer_id"].nunique()),
        "total_item_revenue": round(total_item_revenue, 2),
        "total_shipping_revenue": round(total_shipping, 2),
        "total_gmv": round(total_gmv, 2),
        "total_payments_recorded_delivered": round(
            float(delivered_payments["payment_value"].sum()), 2
        ),
        "avg_order_value_gmv": round(total_gmv / unique_orders, 2) if unique_orders else 0.0,
        "avg_item_price": round(total_item_revenue / total_items, 2) if total_items else 0.0,
        "avg_items_per_order": round(total_items / unique_orders, 3) if unique_orders else 0.0,
        "median_delivery_days": round(float(line_items["delivery_days"].median()), 2),
        "date_start": str(line_items["order_purchase_timestamp"].min().date()),
        "date_end": str(line_items["order_purchase_timestamp"].max().date()),
    }


def _assign_abc_tier(cumulative_pct: float) -> str:
    if cumulative_pct <= 80.0:
        return "A"
    if cumulative_pct <= 95.0:
        return "B"
    return "C"


def compute_pareto_breakdown(
    line_items: pd.DataFrame,
    group_col: str = "product_category_name",
    value_col: str = "price",
) -> pd.DataFrame:
    """Rank groups by revenue contribution and assign Pareto ABC tiers."""
    grouped = (
        line_items.groupby(group_col, as_index=False)
        .agg(
            item_revenue=("price", "sum"),
            shipping_revenue=("shipping_charges", "sum"),
            total_gmv=("gross_item_value", "sum"),
            order_count=("order_id", "nunique"),
            items_sold=("order_item_id", "count"),
            avg_unit_price=("price", "mean"),
        )
        .sort_values(by=["item_revenue", "order_count"], ascending=[False, False])
        .reset_index(drop=True)
    )

    metric_col = "item_revenue" if value_col == "price" else "total_gmv"
    total_val = grouped[metric_col].sum()
    if total_val > 0:
        grouped["revenue_share_pct"] = (grouped[metric_col] / total_val) * 100.0
    else:
        grouped["revenue_share_pct"] = 0.0
    grouped["cumulative_share_pct"] = grouped["revenue_share_pct"].cumsum()
    grouped["abc_tier"] = grouped["cumulative_share_pct"].apply(_assign_abc_tier)
    grouped["rank"] = grouped.index + 1

    for col in ("item_revenue", "shipping_revenue", "total_gmv", "avg_unit_price"):
        grouped[col] = grouped[col].round(2)
    for col in ("revenue_share_pct", "cumulative_share_pct"):
        grouped[col] = grouped[col].round(3)

    return grouped


def compute_monthly_trends(line_items: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly order volume, item revenue, and GMV."""
    df = line_items.dropna(subset=["order_purchase_timestamp"]).copy()
    df["order_month"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)

    monthly = (
        df.groupby("order_month", as_index=False)
        .agg(
            orders=("order_id", "nunique"),
            items_sold=("order_item_id", "count"),
            item_revenue=("price", "sum"),
            shipping_revenue=("shipping_charges", "sum"),
            total_gmv=("gross_item_value", "sum"),
        )
        .sort_values("order_month")
        .reset_index(drop=True)
    )
    monthly["aov"] = (monthly["total_gmv"] / monthly["orders"]).round(2)
    monthly["mom_gmv_growth_pct"] = (monthly["total_gmv"].pct_change() * 100.0).round(2)
    for col in ("item_revenue", "shipping_revenue", "total_gmv"):
        monthly[col] = monthly[col].round(2)
    return monthly


def compute_payment_summary(
    payments: pd.DataFrame,
    valid_order_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Summarize payment volume, order penetration, and average installments."""
    df = payments
    if valid_order_ids is not None:
        df = payments[payments["order_id"].isin(valid_order_ids)]

    summary = (
        df.groupby("payment_type", as_index=False)
        .agg(
            order_count=("order_id", "nunique"),
            payment_records=("payment_sequential", "count"),
            total_payment_value=("payment_value", "sum"),
            avg_installments=("payment_installments", "mean"),
        )
        .sort_values("total_payment_value", ascending=False)
        .reset_index(drop=True)
    )
    total_val = summary["total_payment_value"].sum()
    summary["value_share_pct"] = (
        ((summary["total_payment_value"] / total_val) * 100.0).round(2)
        if total_val > 0
        else 0.0
    )
    summary["total_payment_value"] = summary["total_payment_value"].round(2)
    summary["avg_installments"] = summary["avg_installments"].round(2)
    return summary


def compute_state_summary(line_items: pd.DataFrame) -> pd.DataFrame:
    """Rank customer states by GMV, order volume, and average order value."""
    state_df = (
        line_items.groupby("customer_state", as_index=False)
        .agg(
            orders=("order_id", "nunique"),
            customers=("customer_id", "nunique"),
            item_revenue=("price", "sum"),
            shipping_revenue=("shipping_charges", "sum"),
            total_gmv=("gross_item_value", "sum"),
        )
        .sort_values("total_gmv", ascending=False)
        .reset_index(drop=True)
    )
    total_gmv = state_df["total_gmv"].sum()
    state_df["gmv_share_pct"] = (
        ((state_df["total_gmv"] / total_gmv) * 100.0).round(2) if total_gmv > 0 else 0.0
    )
    state_df["aov"] = (state_df["total_gmv"] / state_df["orders"]).round(2)
    for col in ("item_revenue", "shipping_revenue", "total_gmv"):
        state_df[col] = state_df[col].round(2)
    return state_df
