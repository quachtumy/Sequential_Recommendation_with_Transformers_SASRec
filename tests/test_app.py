# Project: CineNext AI — Team 39
# File: tests/test_app.py
# Responsible Student: Both students
# Purpose: Verify Stitch UI actions reach real inference safely and preserve session isolation

import pytest
from streamlit.testing.v1 import AppTest

from app.main import ROOT, _artifacts, _handle_event, _initial_state, _screen_html
from src.inference.recommend_movies import recommend_movies


@pytest.fixture(scope="module")
def artifacts():
    return _artifacts()


def test_browser_actions_match_direct_model_predictions(artifacts):
    state = _initial_state(artifacts)
    state = _handle_event(state, {"action": "model", "value": "comparison"}, artifacts)
    state = _handle_event(state, {"action": "generate"}, artifacts)
    assert not state["dirty"]
    for name, result in state["results"].items():
        direct = recommend_movies(state["history"], name, artifacts)
        assert result["recommendations"] == direct["recommendations"]
        assert not set(state["history"]) & {r["item_id"] for r in result["recommendations"]}


def test_editor_isolation_and_cold_start(artifacts):
    original = _initial_state(artifacts)
    state = _handle_event(original, {"action": "up", "value": 1}, artifacts)
    assert state["history"][:2] == original["history"][:2][::-1]
    state = _handle_event(state, {"action": "preset", "value": "empty"}, artifacts)
    assert original["history"]
    state = _handle_event(state, {"action": "generate"}, artifacts)
    assert state["results"]["sasrec"]["fallback_used"]
    assert state["results"]["sasrec"]["model_used"] == "popularity"
    state = _handle_event(state, {"action": "add", "value": 1}, artifacts)
    duplicate = _handle_event(state, {"action": "add", "value": 1}, artifacts)
    assert duplicate["history"] == [1]
    assert duplicate["notice"]
    assert duplicate["dirty"]


def test_user_load_keeps_train_only_and_long_history_exclusion(artifacts):
    state = _handle_event(_initial_state(artifacts), {"action": "load_user", "value": "4126"}, artifacts)
    assert state["history"] == artifacts["splits"]["4126"]["train"]
    state = _handle_event(state, {"action": "generate"}, artifacts)
    result = state["results"]["sasrec"]
    assert result["truncated_to"] == artifacts["max_seq_lens"]["sasrec"]
    assert not set(state["history"]) & {r["item_id"] for r in result["recommendations"]}


@pytest.mark.parametrize("event", [
    {"action": "add", "value": 0}, {"action": "add", "value": True},
    {"action": "remove", "value": -1}, {"action": "model", "value": "fake"},
    {"action": "navigate", "value": 2}, {"action": "load_user", "value": "missing"},
    {"action": "preset", "value": "unknown"}, {"action": "delete_files"},
])
def test_invalid_browser_actions_are_rejected(artifacts, event):
    state = _initial_state(artifacts)
    before = list(state["history"])
    with pytest.raises(ValueError):
        _handle_event(state, event, artifacts)
    assert state["history"] == before


def test_live_template_contains_no_mock_scripts():
    source = _screen_html(0)
    assert "tailwind.config" in source
    assert "const top10Recommendations" not in source
    assert "Math.random" not in source
    assert "<script" not in source.split("<body", 1)[1]


def test_streamlit_entrypoint_registers_live_component(artifacts):
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=30).run()
    assert not app.exception
    # AppTest verifies registration; browser transport needs a live browser check.
    component = app.get("component_instance")[0]
    assert component.proto.component_name.endswith("cinenext_stitch")
    assert app.session_state["stitch_state"]["page"] == 0


def test_component_event_is_consumed_once_across_reruns(monkeypatch, artifacts):
    import streamlit.components.v1 as components

    event = {"id": "remove-once", "action": "remove", "value": 0}
    monkeypatch.setattr(components, "declare_component", lambda *args, **kwargs: lambda **props: event)
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=30).run()
    assert not app.exception
    expected = _initial_state(artifacts)["history"][1:]
    assert app.session_state["stitch_state"]["history"] == expected
    app.run()
    assert not app.exception
    assert app.session_state["stitch_state"]["history"] == expected
