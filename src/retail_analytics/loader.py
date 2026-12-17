"""Excel dataset loading, schema validation, and order-line assembly."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_EXCEL_EPOCH = pd.Timestamp("1899-12-30")


@dataclass(frozen=True)
class RetailDataset:
    """Container for normalized tables loaded from Retail_dataset.xlsx."""

    orders: pd.DataFrame
    order_items: pd.DataFrame
    customers: pd.DataFrame
    payments: pd.DataFrame
    products: pd.DataFrame
    data_dictionary: pd.DataFrame


def _column_ref_to_index(cell_ref: str) -> int:
    """Convert an Excel cell reference like 'AB12' into a zero-based column index."""
    idx = 0
    for ch in cell_ref:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
        else:
            break
    return max(idx - 1, 0)


def _read_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    """Extract the shared strings table from an .xlsx archive if present."""
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    strings: list[str] = []
    for si in root.findall(f"{{{_MAIN_NS}}}si"):
        text = "".join(t.text or "" for t in si.iter() if t.tag.endswith("}t"))
        strings.append(text)
    return strings


def _resolve_sheet_target(archive: zipfile.ZipFile, sheet_name: str) -> str:
    """Map a worksheet name to its internal XML path inside the .xlsx archive."""
    wb = ET.fromstring(archive.read("xl/workbook.xml"))
    rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}

    for sheet in wb.findall(f".//{{{_MAIN_NS}}}sheet"):
        if sheet.attrib.get("name") == sheet_name:
            rel_id = sheet.attrib[f"{{{_REL_NS}}}id"]
            target = rel_map[rel_id].lstrip("/")
            return target if target.startswith("xl/") else f"xl/{target}"

    raise ValueError(f"Worksheet '{sheet_name}' not found in workbook.")


def read_xlsx_sheet(workbook_path: str | Path, sheet_name: str) -> pd.DataFrame:
    """Stream-read an Excel worksheet using the standard library.

    Avoids external Excel engine dependencies while supporting large sheets.
    """
    path = Path(workbook_path)
    with zipfile.ZipFile(path) as archive:
        shared_strings = _read_shared_strings(archive)
        target = _resolve_sheet_target(archive, sheet_name)

        rows: list[dict[int, Any]] = []
        max_col = -1
        with archive.open(target) as sheet_file:
            for _, elem in ET.iterparse(sheet_file, events=("end",)):
                if not elem.tag.endswith("}row"):
                    continue
                row_values: dict[int, Any] = {}
                for cell in elem:
                    col_idx = _column_ref_to_index(cell.attrib.get("r", "A1"))
                    max_col = max(max_col, col_idx)
                    cell_type = cell.attrib.get("t")

                    v_el = next((ch for ch in cell if ch.tag.endswith("}v")), None)
                    is_el = next((ch for ch in cell if ch.tag.endswith("}is")), None)
                    if v_el is not None and v_el.text is not None:
                        if cell_type == "s":
                            val: Any = shared_strings[int(v_el.text)]
                        elif cell_type == "b":
                            val = v_el.text == "1"
                        else:
                            val = v_el.text
                    elif is_el is not None:
                        val = "".join(
                            t.text or "" for t in is_el.iter() if t.tag.endswith("}t")
                        )
                    else:
                        val = None
                    row_values[col_idx] = val
                if row_values:
                    rows.append(row_values)
                elem.clear()

    if not rows:
        return pd.DataFrame()

    width = max_col + 1
    headers = [str(rows[0].get(i, f"col_{i}")).strip() for i in range(width)]
    records = [[row.get(i) for i in range(width)] for row in rows[1:]]
    return pd.DataFrame(records, columns=headers)


def excel_serial_to_datetime(series: pd.Series) -> pd.Series:
    """Convert Excel serial timestamps (or ISO strings) into pandas datetimes."""
    numeric = pd.to_numeric(series, errors="coerce")
    parsed_serial = _EXCEL_EPOCH + pd.to_timedelta(numeric, unit="D")
    if numeric.notna().sum() >= len(series) * 0.5:
        return parsed_serial
    return pd.to_datetime(series, errors="coerce")


def load_retail_dataset(workbook_path: str | Path) -> RetailDataset:
    """Load and type-cast all tables from the multi-sheet retail workbook."""
    orders = read_xlsx_sheet(workbook_path, "orders")
    for col in (
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_timestamp",
        "order_estimated_delivery_date",
    ):
        if col in orders.columns:
            orders[col] = excel_serial_to_datetime(orders[col])

    order_items = read_xlsx_sheet(workbook_path, "order_items")
    for col in ("order_item_id", "price", "shipping_charges"):
        if col in order_items.columns:
            order_items[col] = pd.to_numeric(order_items[col], errors="coerce")

    customers = read_xlsx_sheet(workbook_path, "customers")
    payments = read_xlsx_sheet(workbook_path, "payments")
    for col in ("payment_sequential", "payment_installments", "payment_value"):
        if col in payments.columns:
            payments[col] = pd.to_numeric(payments[col], errors="coerce")

    products = read_xlsx_sheet(workbook_path, "products")
    for col in (
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ):
        if col in products.columns:
            products[col] = pd.to_numeric(products[col], errors="coerce")

    data_dictionary = read_xlsx_sheet(workbook_path, "Data Dictionary")
    return RetailDataset(
        orders=orders,
        order_items=order_items,
        customers=customers,
        payments=payments,
        products=products,
        data_dictionary=data_dictionary,
    )


def build_order_line_items(
    dataset: RetailDataset,
    delivered_only: bool = True,
) -> pd.DataFrame:
    """Join order items with orders, products, customers, and aggregated payments.

    Payments are aggregated at the order level before joining so multi-installment
    or split-tender payments do not duplicate item-level revenue.
    """
    orders = dataset.orders.copy()
    if delivered_only:
        orders = orders[orders["order_status"] == "delivered"].copy()

    payment_agg = (
        dataset.payments.groupby("order_id", as_index=False)
        .agg(
            order_payment_value=("payment_value", "sum"),
            payment_records=("payment_sequential", "count"),
            max_installments=("payment_installments", "max"),
        )
    )

    customers_unique = dataset.customers[
        ["customer_id", "customer_city", "customer_state", "customer_zip_code_prefix"]
    ].drop_duplicates(subset=["customer_id"], keep="first")

    line_items = (
        dataset.order_items.merge(
            orders[
                [
                    "order_id",
                    "customer_id",
                    "order_status",
                    "order_purchase_timestamp",
                    "order_delivered_timestamp",
                    "order_estimated_delivery_date",
                ]
            ],
            on="order_id",
            how="inner",
        )
        .merge(
            dataset.products[["product_id", "product_category_name", "product_weight_g"]],
            on="product_id",
            how="left",
        )
        .merge(
            customers_unique,
            on="customer_id",
            how="left",
        )
        .merge(payment_agg, on="order_id", how="left")
    )

    line_items["product_category_name"] = line_items["product_category_name"].fillna(
        "unknown"
    )
    line_items["price"] = line_items["price"].fillna(0.0)
    line_items["shipping_charges"] = line_items["shipping_charges"].fillna(0.0)
    line_items["gross_item_value"] = line_items["price"] + line_items["shipping_charges"]
    line_items["delivery_days"] = (
        line_items["order_delivered_timestamp"] - line_items["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    line_items["delivery_days"] = np.where(
        line_items["delivery_days"] >= 0, line_items["delivery_days"], np.nan
    )
    return line_items
