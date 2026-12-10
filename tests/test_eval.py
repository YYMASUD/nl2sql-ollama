"""Evaluation comparison tests (no database or Ollama required)."""

from __future__ import annotations

from eval.run_eval import normalize_cell, rows_match


def test_rows_match_ignores_order_when_unordered() -> None:
    assert rows_match([[1], [2], [3]], [[3], [1], [2]], ordered=False)


def test_rows_match_respects_order_when_ordered() -> None:
    assert not rows_match([[1], [2], [3]], [[3], [1], [2]], ordered=True)
    assert rows_match([[1], [2], [3]], [[1], [2], [3]], ordered=True)


def test_rows_match_handles_duplicates() -> None:
    assert not rows_match([[1], [1]], [[1], [2]], ordered=False)


def test_float_values_are_rounded() -> None:
    assert normalize_cell(1.23456) == 1.23
    assert rows_match([[1.234]], [[1.23]], ordered=True)
