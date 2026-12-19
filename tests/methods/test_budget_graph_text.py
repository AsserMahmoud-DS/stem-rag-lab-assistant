"""Graph-description packing preserves native defaults and v2's whole entries."""

from dataclasses import replace

import pytest

from stem_rag_lab_assistant.methods import common


def _budget(monkeypatch: pytest.MonkeyPatch, entity: int, relation: int, combined: int) -> None:
    cfg = replace(common.get_config(), lh_max_entity_tokens=entity,
                  lh_max_relation_tokens=relation, lh_max_graph_tokens=combined)
    monkeypatch.setattr(common, "get_config", lambda: cfg)


def test_oversized_first_entry_skips_only_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    _budget(monkeypatch, 12, 12, 24)
    entities = [("oversized", "X" * 100), ("fits", "short")]
    relations = [("oversized", "target", "X" * 100), ("fits", "target", "short")]
    assert common.budget_graph_text(entities, relations) == ""
    assert common.budget_graph_text(entities, relations, skip_unfitting=True) == (
        "ENTITIES:\n- fits: short\n\nRELATIONS:\n- fits -> target: short"
    )


@pytest.mark.parametrize("block", ["entity", "relation"])
def test_later_whole_description_can_fill_remaining_budget(monkeypatch: pytest.MonkeyPatch, block: str) -> None:
    _budget(monkeypatch, 10, 10, 20)
    if block == "entity":
        entities = [("first", "a" * 12), ("middle", "b" * 20), ("last", "ok")]
        relations = []
    else:
        entities = []
        relations = [("A", "B", "a" * 12), ("C", "D", "b" * 20), ("E", "F", "ok")]
    default = common.budget_graph_text(entities, relations)
    packed = common.budget_graph_text(entities, relations, skip_unfitting=True)
    assert "a" * 12 in default and "ok" not in default
    assert "a" * 12 in packed and "ok" in packed and "b" not in packed


def test_combined_cap_removes_relation_tail_before_entities(monkeypatch: pytest.MonkeyPatch) -> None:
    _budget(monkeypatch, 20, 20, 8)
    entities = [("A", "aaaa"), ("B", "bbbb")]
    relations = [("A", "B", "cccc"), ("B", "C", "dddd")]
    expected = "ENTITIES:\n- A: aaaa\n- B: bbbb\n\nRELATIONS:\n- A -> B: cccc"
    assert common.budget_graph_text(entities, relations) == expected
    assert common.budget_graph_text(entities, relations, skip_unfitting=True) == expected


def test_exact_budget_boundary_and_empty_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    entities = [("A", "123456")]
    relations = [("A", "B", "123456")]
    _budget(monkeypatch, 2, 4, 6)
    expected = "ENTITIES:\n- A: 123456\n\nRELATIONS:\n- A -> B: 123456"
    assert common.budget_graph_text(entities, relations) == expected
    assert common.budget_graph_text(entities, relations, skip_unfitting=True) == expected
    assert common.budget_graph_text([], [], skip_unfitting=True) == ""


def test_multiline_description_is_budgeted_as_one_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    _budget(monkeypatch, 8, 8, 16)
    description = "first line\nsecond line\nthird line"
    assert common.budget_graph_text([("A", description)], [], skip_unfitting=True) == ""
    assert common.budget_graph_text([("A", description), ("B", "fits")], [], skip_unfitting=True) == "ENTITIES:\n- B: fits"


@pytest.mark.parametrize("skip", [False, True])
def test_zero_budgets_return_empty_text(monkeypatch: pytest.MonkeyPatch, skip: bool) -> None:
    _budget(monkeypatch, 0, 0, 0)
    assert common.budget_graph_text([("A", "text")], [("A", "B", "text")], skip_unfitting=skip) == ""
