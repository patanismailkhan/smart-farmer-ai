"""Teammate Module (Member 2): Response Formatter from agricultural_engine."""

from __future__ import annotations

import json


def find_latest_date(records):
    dates = [str(record.get("arrival_date")) for record in records if record.get("arrival_date")]
    return max(dates) if dates else None


def format_mandi_response(
    intent,
    commodity,
    status,
    result=None,
    records=None,
    message=None,
):
    records = records or []
    response = {
        "tool_name": "mandi_tool",
        "status": status,
        "intent": intent,
        "query": {"commodity": commodity},
        "data_metadata": {
            "source": "Andhra Pradesh mandi dataset",
            "data_date": find_latest_date(records),
        },
        "result": result,
        "limitations": [],
        "message": message,
    }
    if status == "no_data":
        response["limitations"].append("Requested crop was not found in the available dataset.")
    elif status == "no_routes":
        response["limitations"].append("Prices are available, but no valid routes were evaluated.")
    elif status == "partial_success":
        response["limitations"].append("Some markets could not be evaluated.")

    json.dumps(response, ensure_ascii=False, allow_nan=False)
    return response


def to_json(response):
    return json.dumps(response, ensure_ascii=False, allow_nan=False, indent=2)
