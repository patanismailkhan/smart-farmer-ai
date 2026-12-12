"""Formats structured UI cards and simultaneous text outputs from tool call traces."""

from __future__ import annotations

from typing import Any

from shared.schemas import ToolCallTrace


def build_structured_cards(tool_calls: list[ToolCallTrace]) -> list[dict[str, Any]]:
    """Convert raw tool call outputs into rich structured cards for UI display."""
    cards: list[dict[str, Any]] = []
    for trace in tool_calls:
        if not trace.success or not trace.result:
            continue

        if trace.tool_name == "calculate_best_mandi":
            cards.append(
                {
                    "type": "best_mandi",
                    "title": f"Max Profit Mandi — {trace.result.get('crop', '')}",
                    "source": trace.source,
                    "data": trace.result,
                }
            )
        elif trace.tool_name == "get_mandi_prices":
            cards.append(
                {
                    "type": "mandi_prices",
                    "title": f"Live Mandi Prices — {trace.result.get('crop', '')}",
                    "source": trace.source,
                    "data": trace.result,
                }
            )
        elif trace.tool_name == "get_weather":
            cards.append(
                {
                    "type": "weather",
                    "title": f"Weather & Alerts — {trace.result.get('location', '')}",
                    "source": trace.source,
                    "data": trace.result,
                }
            )
        elif trace.tool_name == "search_scheme":
            cards.append(
                {
                    "type": "schemes",
                    "title": "Government Schemes",
                    "source": trace.source,
                    "data": trace.result,
                }
            )
        elif trace.tool_name == "check_farmer_eligibility":
            cards.append(
                {
                    "type": "schemes_eligibility",
                    "title": "Personalized Scheme Recommendations",
                    "source": trace.source,
                    "data": trace.result,
                }
            )

    return cards
