"""
Teammate Module (Member 2): Itemized Expense Estimator.
Exact module from agricultural_engine/mandi/expense_estimator.py.
"""

from __future__ import annotations


def estimate_other_expenses(
    loading_cost=None,
    unloading_cost=None,
    labour_cost=None,
    weighing_cost=None,
    other_cost=None,
):
    """
    Calculate itemized expenses apart from transportation.

    Values must be supplied in INR.
    Unknown expenses remain unavailable, not zero.
    """
    expenses = {
        "loading": loading_cost,
        "unloading": unloading_cost,
        "labour": labour_cost,
        "weighing": weighing_cost,
        "other": other_cost,
    }

    known_expenses = {}
    missing_expenses = []

    for name, amount in expenses.items():
        if amount is None:
            missing_expenses.append(name)
            continue

        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
            raise ValueError(f"{name} cost must be numeric or None.")

        if amount < 0:
            raise ValueError(f"{name} cost cannot be negative.")

        known_expenses[name] = round(amount, 2)

    known_total = round(sum(known_expenses.values()), 2)

    return {
        "known_expenses": known_expenses,
        "known_expenses_total": known_total,
        "missing_expenses": missing_expenses,
        "all_expenses_available": len(missing_expenses) == 0,
    }
