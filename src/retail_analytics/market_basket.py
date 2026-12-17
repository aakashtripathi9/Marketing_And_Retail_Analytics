"""Pure-Python Apriori frequent itemset mining and association rule generation."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Iterable

import pandas as pd


def prepare_baskets(
    line_items: pd.DataFrame,
    item_col: str = "product_category_name",
    min_basket_size: int = 1,
    exclude_items: Iterable[str] | None = None,
) -> list[frozenset[str]]:
    """Group order lines into unique item baskets per order_id."""
    df = line_items[["order_id", item_col]].dropna(subset=[item_col]).copy()
    df[item_col] = df[item_col].astype(str)

    if exclude_items:
        excluded = set(exclude_items)
        df = df[~df[item_col].isin(excluded)]

    grouped = df.groupby("order_id")[item_col].apply(frozenset)
    return [basket for basket in grouped if len(basket) >= min_basket_size]


def _generate_candidates(prev_frequents: list[frozenset[str]], k: int) -> set[frozenset[str]]:
    """Generate k-itemset candidates using the Apriori join-and-prune step."""
    prev_set = set(prev_frequents)
    candidates: set[frozenset[str]] = set()
    n = len(prev_frequents)
    for i in range(n):
        for j in range(i + 1, n):
            union = prev_frequents[i] | prev_frequents[j]
            if len(union) == k and all(
                frozenset(sub) in prev_set for sub in combinations(union, k - 1)
            ):
                candidates.add(union)
    return candidates


def run_apriori(
    transactions: list[frozenset[str]],
    min_support: float = 0.001,
    max_len: int = 3,
) -> pd.DataFrame:
    """Discover frequent itemsets meeting minimum support threshold."""
    n_tx = len(transactions)
    if n_tx == 0:
        return pd.DataFrame(columns=["itemset", "length", "count", "support"])

    item_counts: Counter[str] = Counter()
    for tx in transactions:
        for item in tx:
            item_counts[item] += 1

    support_map: dict[frozenset[str], tuple[int, float]] = {}
    current_frequents: list[frozenset[str]] = []
    for item, count in sorted(item_counts.items()):
        sup = count / n_tx
        if sup >= min_support:
            fs = frozenset((item,))
            support_map[fs] = (count, sup)
            current_frequents.append(fs)

    # Index transactions per frequent 1-item to accelerate candidate counting.
    tx_sets = transactions
    k = 2
    while current_frequents and k <= max_len:
        candidates = _generate_candidates(current_frequents, k)
        if not candidates:
            break

        cand_counts: Counter[frozenset[str]] = Counter()
        for tx in tx_sets:
            if len(tx) < k:
                continue
            for cand in candidates:
                if cand.issubset(tx):
                    cand_counts[cand] += 1

        next_frequents: list[frozenset[str]] = []
        for cand, count in cand_counts.items():
            sup = count / n_tx
            if sup >= min_support:
                support_map[cand] = (count, sup)
                next_frequents.append(cand)
        current_frequents = next_frequents
        k += 1

    records = [
        {
            "itemset": fs,
            "length": len(fs),
            "count": count,
            "support": sup,
        }
        for fs, (count, sup) in support_map.items()
    ]
    if not records:
        return pd.DataFrame(columns=["itemset", "length", "count", "support"])

    return (
        pd.DataFrame(records)
        .sort_values(by=["support", "length"], ascending=[False, True])
        .reset_index(drop=True)
    )


def generate_association_rules(
    frequent_itemsets: pd.DataFrame,
    min_confidence: float = 0.05,
    min_lift: float = 1.0,
    min_count: int = 1,
) -> pd.DataFrame:
    """Generate directional association rules A -> B from frequent itemsets."""
    columns = [
        "antecedents",
        "consequents",
        "co_occurrence_count",
        "antecedent_support",
        "consequent_support",
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction",
    ]
    if frequent_itemsets.empty:
        return pd.DataFrame(columns=columns)

    support_lookup = dict(
        zip(frequent_itemsets["itemset"], frequent_itemsets["support"])
    )
    count_lookup = dict(zip(frequent_itemsets["itemset"], frequent_itemsets["count"]))

    rules: list[dict[str, object]] = []
    for itemset in frequent_itemsets["itemset"]:
        if len(itemset) < 2:
            continue
        itemset_support = support_lookup[itemset]
        itemset_count = count_lookup[itemset]

        for r in range(1, len(itemset)):
            for ant_tuple in combinations(sorted(itemset), r):
                ant = frozenset(ant_tuple)
                cons = itemset - ant
                ant_sup = support_lookup.get(ant)
                cons_sup = support_lookup.get(cons)
                if not ant_sup or not cons_sup:
                    continue

                confidence = itemset_support / ant_sup
                lift = confidence / cons_sup
                if (
                    itemset_count < min_count
                    or confidence < min_confidence
                    or lift < min_lift
                ):
                    continue

                leverage = itemset_support - (ant_sup * cons_sup)
                conviction = (
                    (1.0 - cons_sup) / (1.0 - confidence)
                    if confidence < 1.0
                    else float("inf")
                )
                rules.append(
                    {
                        "antecedents": ", ".join(sorted(ant)),
                        "consequents": ", ".join(sorted(cons)),
                        "co_occurrence_count": int(itemset_count),
                        "antecedent_support": round(ant_sup, 6),
                        "consequent_support": round(cons_sup, 6),
                        "support": round(itemset_support, 6),
                        "confidence": round(confidence, 4),
                        "lift": round(lift, 4),
                        "leverage": round(leverage, 6),
                        "conviction": round(conviction, 4)
                        if conviction != float("inf")
                        else float("inf"),
                    }
                )

    if not rules:
        return pd.DataFrame(columns=columns)

    return (
        pd.DataFrame(rules)
        .sort_values(by=["lift", "confidence", "co_occurrence_count"], ascending=False)
        .reset_index(drop=True)
    )
