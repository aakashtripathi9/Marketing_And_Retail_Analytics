"""Unit tests for retail_analytics loader, revenue Pareto, and Apriori engine."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retail_analytics.loader import (
    RetailDataset,
    build_order_line_items,
    excel_serial_to_datetime,
    read_xlsx_sheet,
)
from retail_analytics.market_basket import (
    generate_association_rules,
    prepare_baskets,
    run_apriori,
)
from retail_analytics.revenue import compute_pareto_breakdown, compute_payment_summary


def _write_minimal_xlsx(path: Path, sheet_name: str, rows: list[list[str | int | float]]) -> None:
    """Create a valid minimal .xlsx workbook with shared strings for testing."""
    strings: list[str] = []
    str_idx: dict[str, int] = {}

    def intern(val: str) -> int:
        if val not in str_idx:
            str_idx[val] = len(strings)
            strings.append(val)
        return str_idx[val]

    row_xml_parts: list[str] = []
    for r_num, row in enumerate(rows, start=1):
        cells: list[str] = []
        for c_num, val in enumerate(row):
            col_letter = chr(ord("A") + c_num)
            ref = f"{col_letter}{r_num}"
            if isinstance(val, (int, float)):
                cells.append(f'<c r="{ref}"><v>{val}</v></c>')
            else:
                idx = intern(str(val))
                cells.append(f'<c r="{ref}" t="s"><v>{idx}</v></c>')
        row_xml_parts.append(f'<row r="{r_num}">{"".join(cells)}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{''.join(row_xml_parts)}</sheetData>"
        "</worksheet>"
    )
    ss_items = "".join(f"<si><t>{s}</t></si>" for s in strings)
    shared_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{ss_items}</sst>"
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{sheet_name}" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        "</Relationships>"
    )

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/sharedStrings.xml", shared_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)


class TestLoaderAndRevenue(unittest.TestCase):
    def test_excel_serial_conversion(self) -> None:
        serials = pd.Series(["43010.5", "43026"])
        dt = excel_serial_to_datetime(serials)
        self.assertEqual(dt.iloc[0], pd.Timestamp("2017-10-02 12:00:00"))
        self.assertEqual(dt.iloc[1], pd.Timestamp("2017-10-18 00:00:00"))

    def test_read_xlsx_sheet_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wb_path = Path(tmp) / "sample.xlsx"
            _write_minimal_xlsx(
                wb_path,
                "orders",
                [
                    ["order_id", "price"],
                    ["o1", 99.5],
                    ["o2", 40],
                ],
            )
            df = read_xlsx_sheet(wb_path, "orders")
            self.assertEqual(list(df.columns), ["order_id", "price"])
            self.assertEqual(len(df), 2)
            self.assertEqual(df.loc[0, "order_id"], "o1")
            self.assertEqual(float(df.loc[0, "price"]), 99.5)

    def test_no_payment_fanout_and_pareto_abc(self) -> None:
        orders = pd.DataFrame(
            {
                "order_id": ["o1", "o2", "o3"],
                "customer_id": ["c1", "c2", "c3"],
                "order_status": ["delivered", "delivered", "canceled"],
                "order_purchase_timestamp": pd.to_datetime(
                    ["2018-01-01", "2018-01-02", "2018-01-03"]
                ),
                "order_delivered_timestamp": pd.to_datetime(
                    ["2018-01-05", "2018-01-06", None]
                ),
                "order_estimated_delivery_date": pd.to_datetime(
                    ["2018-01-10", "2018-01-10", "2018-01-10"]
                ),
            }
        )
        order_items = pd.DataFrame(
            {
                "order_id": ["o1", "o2", "o3"],
                "order_item_id": [1, 1, 1],
                "product_id": ["p1", "p2", "p3"],
                "seller_id": ["s1", "s2", "s1"],
                "price": [80.0, 20.0, 500.0],
                "shipping_charges": [10.0, 5.0, 20.0],
            }
        )
        # o1 has two split payments; line_items must still keep 1 row for o1 with price=80.0
        payments = pd.DataFrame(
            {
                "order_id": ["o1", "o1", "o2", "o3"],
                "payment_sequential": [1, 2, 1, 1],
                "payment_type": ["credit_card", "voucher", "boleto", "credit_card"],
                "payment_installments": [2, 1, 1, 1],
                "payment_value": [60.0, 30.0, 25.0, 520.0],
            }
        )
        products = pd.DataFrame(
            {
                "product_id": ["p1", "p2", "p3"],
                "product_category_name": ["cat_a", "cat_b", "cat_c"],
                "product_weight_g": [100.0, 200.0, 300.0],
            }
        )
        customers = pd.DataFrame(
            {
                "customer_id": ["c1", "c1", "c2", "c3"],
                "customer_city": ["sp", "sp", "rj", "mg"],
                "customer_state": ["SP", "SP", "RJ", "MG"],
                "customer_zip_code_prefix": ["01000", "01000", "20000", "30000"],
            }
        )
        dataset = RetailDataset(
            orders=orders,
            order_items=order_items,
            customers=customers,
            payments=payments,
            products=products,
            data_dictionary=pd.DataFrame(),
        )

        lines = build_order_line_items(dataset, delivered_only=True)
        self.assertEqual(len(lines), 2)
        self.assertAlmostEqual(float(lines["price"].sum()), 100.0)
        self.assertAlmostEqual(
            float(lines.loc[lines["order_id"] == "o1", "order_payment_value"].iloc[0]),
            90.0,
        )

        pareto = compute_pareto_breakdown(lines, group_col="product_category_name")
        self.assertEqual(pareto.loc[0, "product_category_name"], "cat_a")
        self.assertEqual(pareto.loc[0, "abc_tier"], "A")
        self.assertEqual(pareto.loc[1, "abc_tier"], "C")

        pay_summary = compute_payment_summary(payments, valid_order_ids={"o1", "o2"})
        self.assertAlmostEqual(float(pay_summary["total_payment_value"].sum()), 115.0)


class TestMarketBasket(unittest.TestCase):
    def test_apriori_and_association_rules_exact_metrics(self) -> None:
        # 5 transactions:
        # T1: {bread, milk}
        # T2: {bread, milk, butter}
        # T3: {bread, milk}
        # T4: {bread, diaper}
        # T5: {milk, coffee}
        df = pd.DataFrame(
            {
                "order_id": [
                    "T1", "T1",
                    "T2", "T2", "T2",
                    "T3", "T3",
                    "T4", "T4",
                    "T5", "T5",
                ],
                "product_category_name": [
                    "bread", "milk",
                    "bread", "milk", "butter",
                    "bread", "milk",
                    "bread", "diaper",
                    "milk", "coffee",
                ],
            }
        )
        baskets = prepare_baskets(df, item_col="product_category_name", min_basket_size=2)
        self.assertEqual(len(baskets), 5)

        freq = run_apriori(baskets, min_support=0.4, max_len=2)
        pair_row = freq[freq["itemset"] == frozenset({"bread", "milk"})]
        self.assertEqual(len(pair_row), 1)
        self.assertEqual(int(pair_row["count"].iloc[0]), 3)
        self.assertAlmostEqual(float(pair_row["support"].iloc[0]), 0.6)

        rules = generate_association_rules(freq, min_confidence=0.5, min_lift=0.5)
        bread_to_milk = rules[
            (rules["antecedents"] == "bread") & (rules["consequents"] == "milk")
        ].iloc[0]
        # sup(bread)=0.8, sup(milk)=0.8, sup(bread,milk)=0.6 => conf=0.75, lift=0.75/0.8=0.9375
        self.assertAlmostEqual(float(bread_to_milk["confidence"]), 0.75, places=4)
        self.assertAlmostEqual(float(bread_to_milk["lift"]), 0.9375, places=4)

        strict_rules = generate_association_rules(freq, min_confidence=0.5, min_lift=0.5, min_count=4)
        self.assertTrue(strict_rules.empty)

        filtered = prepare_baskets(
            df, item_col="product_category_name", min_basket_size=2, exclude_items={"butter"}
        )
        self.assertTrue(all("butter" not in b for b in filtered))


if __name__ == "__main__":
    unittest.main()
