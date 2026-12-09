# Project: CineNext AI — Team 39
# File: app/main.py
# Responsible Student: Both students
# Purpose: Connect the Stitch recommendations screen to local Python inference

import copy
from pathlib import Path
import sys

import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.recommend_movies import load_inference_artifacts, recommend_movies

SCREENS = ("2_recommendations",)
MODELS = ("sasrec", "gru4rec", "popularity")
FRONTEND = Path(__file__).resolve().parent / "frontend"


@st.cache_resource
def _artifacts():
    return load_inference_artifacts(ROOT / "data/processed", ROOT / "checkpoints", device="cpu")


def _presets(artifacts):
    mapping = {meta["raw_movie_id"]: iid for iid, meta in artifacts["movie_lookup"].items()}
    return {"scifi": [mapping[i] for i in (260, 1196, 1240, 589, 2571) if i in mapping],
            "drama": [mapping[i] for i in (912, 1307, 215, 1721, 2858) if i in mapping], "empty": []}


def _initial_state(artifacts):
    return {"page": 0, "history": _presets(artifacts)["scifi"], "model": "sasrec",
            "results": {}, "dirty": True, "notice": "", "input_mode": "custom", "last_event": None}


def _handle_event(state, event, artifacts):
    """Validate a browser action before changing this session's authoritative state."""
    updated = copy.deepcopy(state)
    updated["notice"] = ""
    action = event.get("action")
    value = event.get("value")
    history = updated["history"]
    if action == "mode":
        if value not in ("custom", "user"):
            raise ValueError("Unknown history mode.")
        updated["input_mode"] = value
    elif action == "model":
        if value not in (*MODELS, "comparison"):
            raise ValueError("Unknown recommendation model.")
        updated["model"] = value
        updated["dirty"] = True
    elif action == "preset":
        if value not in _presets(artifacts):
            raise ValueError("Unknown preset.")
        updated["history"] = _presets(artifacts)[value]
        updated["dirty"] = True
    elif action == "load_user":
        user = artifacts["splits"].get(str(value))
        if user is None:
            raise ValueError("Select an existing MovieLens user.")
        # Only training interactions belong in the demo history, never held-out targets.
        updated["history"] = list(user["train"])
        updated["dirty"] = True
    elif action == "add":
        if type(value) is not int or value not in artifacts["movie_lookup"]:
            raise ValueError("Select a movie from the catalog.")
        if value in history:
            updated["notice"] = "This movie is already in your watch history."
        else:
            history.append(value)
            updated["dirty"] = True
    elif action in ("up", "down", "remove"):
        if type(value) is not int or not 0 <= value < len(history):
            raise ValueError("This history item no longer exists.")
        if action == "remove":
            history.pop(value)
        else:
            target = value + (-1 if action == "up" else 1)
            if 0 <= target < len(history):
                history[value], history[target] = history[target], history[value]
        updated["dirty"] = True
    elif action == "generate":
        names = MODELS if updated["model"] == "comparison" else (updated["model"],)
        updated["results"] = {name: recommend_movies(history, name, artifacts, top_k=10, exclude_seen=True)
                              for name in names}
        updated["dirty"] = False
    else:
        raise ValueError("Unknown interface action.")
    return updated


def _screen_html(page):
    """Load a page template; live behavior is provided by frontend/screen.js."""
    return (FRONTEND / "screens" / f"{SCREENS[page]}.html").read_text(encoding="utf-8")


def main():
    st.set_page_config(page_title="CineNext AI", page_icon="🎬", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown("""<style>
        [data-testid="stSidebar"], [data-testid="stHeader"] {display:none}
        .block-container {padding:0!important; max-width:100%!important}
        iframe {border:0} .stMainBlockContainer {padding-top:0}
        </style>""", unsafe_allow_html=True)
    try:
        artifacts = _artifacts()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        st.error(f"Unable to load CineNext artifacts: {exc}")
        st.info("Prepare data with `python -m scripts.prepare_data` and restore the canonical checkpoints, then reload.")
        st.stop()
    if "stitch_state" not in st.session_state:
        st.session_state.stitch_state = _initial_state(artifacts)
    state = st.session_state.stitch_state
    state["page"] = 0
    payload = {
        "state": state, "catalog": artifacts["movies_catalog"].to_dict("records"),
        "users": artifacts["sample_users"], "max_seq_lens": artifacts["max_seq_lens"],
    }
    component = components.declare_component("cinenext_stitch", path=str(FRONTEND))
    event = component(payload=payload, source=_screen_html(state["page"]), key="stitch_ui", default=None)
    if isinstance(event, dict) and event.get("id") and event["id"] != state["last_event"]:
        try:
            state = _handle_event(state, event, artifacts)
        except (ValueError, TypeError, RuntimeError) as exc:
            state["notice"] = str(exc)
        state["last_event"] = event["id"]
        st.session_state.stitch_state = state
        st.rerun()


if __name__ == "__main__":
    main()
