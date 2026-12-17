# Marketing & Retail Analytics — Revenue Drivers & Market Basket Analysis

## Overview

End-to-end Python analytics pipeline identifying **top revenue-contributing product categories and SKUs (Pareto / ABC analysis)** and uncovering **cross-sell purchase patterns (Apriori market basket analysis)** across **99,441 e-commerce orders** (`2016-09-15` to `2018-08-29`).

---

## Executive KPIs (Delivered Orders)

| Metric | Value |
|---|---|
| Raw Orders (`orders` sheet) | 99,441 |
| Delivered Orders Analyzed | 96,478 |
| Delivered Line Items | 110,197 |
| Unique Products Sold | 32,216 |
| Unique Product Categories | 71 |
| Unique Customers / Sellers | 93,358 / 2,970 |
| Item Revenue | 13,221,498.11 |
| Shipping Revenue | 2,198,275.64 |
| Total Gross Merchandise Value (GMV) | 15,419,773.75 |
| Recorded Delivered Payments (Reconciled) | 15,422,461.77 |
| Average Order Value (GMV) | 159.83 |
| Average Items per Order | 1.142 |
| Median Delivery Lead Time | 10.18 days |

---

## Data Quality & Engineering Findings

1. **Duplicate Customer Keys (`customers` sheet):** Although the `Data Dictionary` labels `customers.customer_id` as a primary key, the table contains **99,441 rows** for only **96,096 unique `customer_id` values** (**3,345 duplicate rows** from repeat customers). Deduplicating `customers` prior to joining prevents inflating delivered line items from `110,197` to `119,469` and aligns calculated GMV (`15,419,773.75`) within `0.02%` of recorded payments (`15,422,461.77`).
2. **Payment Split-Tender Fan-Out Prevention:** `payments` contains `103,886` rows across `99,441` orders (e.g., split credit card + voucher payments). Aggregating `payments` by `order_id` before joining preserves exact item-level revenue.
3. **Excel Serial Timestamps & Missing Categories:** Order timestamps in `Retail_dataset.xlsx` are stored as Excel serial day offsets (converted via `1899-12-30` epoch), and missing product categories appear as the literal string `"NA"` (`324` delivered orders, `40,796.81` item revenue).
4. **Category Skew:** `toys` acts as a catch-all category covering **75.93%** of item revenue (`10,039,368.46`), so market basket analysis is run both across all multi-category orders and on a **non-`toys` subset** plus **SKU-level (`product_id`) baskets** to avoid masking genuine cross-sell signals.

---

## 1. Revenue Contribution & Pareto (ABC) Analysis

Across 71 product categories, **2 Tier-A categories** account for **78.18%** of item revenue, **14 Tier-B categories** bring cumulative revenue to **94.65%**, and the remaining **55 Tier-C categories** account for **5.35%**.

| Rank | Category | Item Revenue | Orders | Revenue Share | Cumulative Share | ABC Tier |
|---:|---|---:|---:|---:|---:|:---:|
| 1 | `toys` | 10,039,368.46 | 72,959 | 75.93% | 75.93% | A |
| 2 | `health_beauty` | 297,199.90 | 2,791 | 2.25% | 78.18% | A |
| 3 | `watches_gifts` | 274,673.67 | 1,465 | 2.08% | 80.26% | B |
| 4 | `sports_leisure` | 239,731.91 | 2,036 | 1.81% | 82.07% | B |
| 5 | `computers_accessories` | 234,000.74 | 1,887 | 1.77% | 83.84% | B |
| 6 | `bed_bath_table` | 231,912.15 | 2,315 | 1.75% | 85.60% | B |
| 7 | `cool_stuff` | 187,775.82 | 935 | 1.42% | 87.02% | B |
| 8 | `furniture_decor` | 182,224.64 | 1,721 | 1.38% | 88.39% | B |
| 9 | `housewares` | 156,380.24 | 1,440 | 1.18% | 89.58% | B |
| 10 | `auto` | 139,655.73 | 989 | 1.06% | 90.63% | B |

![Top Product Categories Pareto](outputs/figures/category_pareto.png)

### Regional, Temporal & Payment Drivers
- **Peak Month:** `2017-11` (Black Friday period) led volume with **7,289 delivered orders** and **1,153,364.20 GMV** (+53.55% MoM).
- **Top States:** `SP` (`37.43%` of GMV, `40,505` orders, AOV `142.49`), `RJ` (`13.32%`, AOV `166.43`), and `MG` (`11.80%`, AOV `160.17`) contribute **62.55%** of total GMV, while northern/northeastern states show higher AOVs (`CE` `207.97`, `PA` `224.13`, `PB` `266.36`) driven in part by higher shipping costs.
- **Payment Mix:** `credit_card` accounts for **78.46%** of payment value (`12,101,094.88`, avg `3.5` installments across `74,304` orders), followed by `wallet` (**17.96%**), `voucher` (**2.22%**), and `debit_card` (**1.35%**).

| Monthly Trend | Payment Methods | State Revenue |
|---|---|---|
| ![Monthly GMV Trend](outputs/figures/monthly_revenue_trend.png) | ![Payment Methods](outputs/figures/payment_methods.png) | ![Top Customer States](outputs/figures/state_revenue.png) |

---

## 2. Market Basket Analysis (Apriori Association Rules)

Out of **96,478 delivered orders**, **3,197 orders** contain `>= 2` distinct products and **1,300 orders** span `>= 2` distinct categories (`50` excluding `toys`).

### A. Cross-Category Baskets (All Multi-Category Orders, `n = 1,300`)
- **`bed_bath_table -> toys`** is the highest-volume pair (**291 co-occurrences**, `22.38%` basket support, `98.31%` confidence, lift `1.014`).
- **`watches_gifts -> toys`** (**73 co-occurrences**, `97.33%` confidence, lift `1.004`), **`fashion_bags_accessories -> toys`** (**41**, `97.62%` confidence, lift `1.007`), and **`auto -> toys`** (**39**, `97.50%` confidence, lift `1.006`) follow.

### B. Non-`toys` Cross-Category Sensitivity (`n = 50`)
Excluding the dominant `toys` category surfaces clean home-and-lifestyle affinities (`min_count >= 2`):

| Antecedent | Consequent | Co-Occurrences | Support | Confidence | Lift |
|---|---|---:|---:|---:|---:|
| `bed_bath_table` | `furniture_decor` | 6 | 0.12 | 60.0% | **2.14** |
| `furniture_decor` | `bed_bath_table` | 6 | 0.12 | 42.9% | **2.14** |
| `computers_accessories` | `housewares` | 2 | 0.04 | 28.6% | **2.04** |
| `health_beauty` | `sports_leisure` | 2 | 0.04 | 33.3% | **1.67** |
| `housewares` | `bed_bath_table` | 2 | 0.04 | 28.6% | **1.43** |
| `computers_accessories` | `garden_tools` | 2 | 0.04 | 28.6% | **1.30** |

### C. SKU-Level Product Bundles (`n = 3,197` multi-product orders, `min_count >= 3`)
Mining exact `product_id` co-occurrences uncovered **58 strong SKU association rules** (lift `45.7` to `532.8`), including exact paired items sold together in 100% of appearances (`6/6` co-occurrences, `lift = 532.83` for pairs such as `ad4b5def... <-> e6b314a2...`, `18486698... <-> dbb67791...`, and `5d790355... <-> 5fc3e6a4...`).

| Multi-Category Rules | Non-`toys` Rules |
|---|---|
| ![Multi-Category Association Rules](outputs/figures/market_basket_rules.png) | ![Non-Toys Association Rules](outputs/figures/market_basket_non_toys.png) |

---

## Business Recommendations

1. **Home & Decor Bundle Offers:** Pair `bed_bath_table` and `furniture_decor` (lift **2.14**, `60%` confidence from `bed_bath_table -> furniture_decor`) via "Frequently Bought Together" cart prompts and bundled shipping discounts.
2. **SKU-Level Multipacks & Accessories:** Productize the top co-purchased SKU pairs in `outputs/basket_rules_products.csv` (`co_occurrence_count >= 4`, lift `> 300`) into pre-configured bundles to raise average items per order above `1.142`.
3. **Catalog Taxonomy Cleanup:** Re-classify the `toys` catch-all (`75.9%` of revenue) and `"NA"` (`324` orders) into granular sub-categories so recommendation models and merchandising teams have sharper signal.
4. **Installment & Peak-Season Merchandising:** Highlight `3–4x` credit card installment options (`78.46%` payment share) ahead of Q4/November spikes, and explore regional fulfillment hubs or free-shipping thresholds for high-AOV outer states (`CE`, `PA`, `PB`).

---

## Project Structure

```text
Marketing_And_Retail_Analytics/
├── .github/workflows/ci.yml           # Automated unit test workflow
├── src/retail_analytics/
│   ├── __init__.py
│   ├── loader.py                      # Stdlib .xlsx reader, serial date parser & deduplicated joins
│   ├── revenue.py                     # KPIs, Pareto ABC tiers, monthly, payment & state summaries
│   ├── market_basket.py               # Pure-Python Apriori & association rule mining
│   └── visuals.py                     # Matplotlib/Seaborn report figure generation
├── tests/
│   └── test_retail_analytics.py       # Unit tests for loader, fan-out prevention & Apriori math
├── outputs/
│   ├── summary_metrics.json           # Full KPI & reconciliation snapshot
│   ├── category_pareto.csv            # All 71 categories with ABC tiers
│   ├── top_products_pareto.csv        # Top 200 revenue-driving SKUs
│   ├── monthly_trends.csv
│   ├── payment_summary.csv
│   ├── state_revenue.csv
│   ├── basket_rules_*.csv             # Multi-category, non-toys, and SKU-level rules
│   └── figures/*.png                  # Generated charts
├── run_analysis.py                    # End-to-end CLI entrypoint
├── requirements.txt
├── Retail_dataset.xlsx                # Raw multi-sheet dataset
└── Retail_Dataset_Cleaned.xlsx        # Reference cleaned workbook
```

---

## Quickstart

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_analysis.py
```
