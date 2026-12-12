"""
Teammate Module (Member 2): Mandi Price Comparator.
Adapted from agricultural_engine/mandi/mandi_comparison.py.
"""

from __future__ import annotations

from tools.mandi.mandi_prices import get_prices_by_crop


def compare_mandi_prices(
    commodity,
    district=None,
    variety=None,
    limit=10,
):
    """
    Compare mandi prices for a commodity.
    Returns markets sorted by modal price descending.
    """
    if limit is not None and (
        not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0
    ):
        raise ValueError("Limit must be a positive integer or None.")

    df = get_prices_by_crop(commodity, district=district)

    if df.empty:
        return {
            "status": "no_data",
            "message": f"No records found for {commodity}.",
            "commodity": commodity,
            "records": [],
            "best_market": None,
        }

    if variety:
        df = df[df["variety"].str.casefold() == variety.strip().casefold()]

    if df.empty:
        return {
            "status": "no_data",
            "message": "No matching variety found.",
            "commodity": commodity,
            "records": [],
            "best_market": None,
        }

    df = df.sort_values(by="modal_price", ascending=False)
    selected_df = df.head(limit) if limit is not None else df

    records = []
    for _, row in selected_df.iterrows():
        records.append(
            {
                "market": row["market"],
                "district": row["district"],
                "state": row["state"],
                "commodity": row["commodity"],
                "variety": row["variety"],
                "grade": row["grade"] if "grade" in row.index else None,
                "min_price": float(row["min_price"]),
                "max_price": float(row["max_price"]),
                "modal_price": float(row["modal_price"]),
                "arrival_date": row["arrival_date"].strftime("%Y-%m-%d"),
            }
        )

    return {
        "status": "success",
        "commodity": commodity,
        "district": district,
        "total_markets": len(df),
        "records": records,
        "best_market": records[0],
        "ranking_basis": "modal_price",
    }
