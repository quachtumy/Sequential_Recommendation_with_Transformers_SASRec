# CineNext AI — Web App

Interactive Streamlit app for the sequential movie recommender. Build a watch history, pick a model, and get a live top-10 ranking from the trained checkpoints.

## Run

```powershell
py -3.12 -m streamlit run app/main.py
```

`app/main.py` is the only entry point. Open the local URL Streamlit prints.

Requires the project dependencies (`requirements.txt`), the processed dataset in `data/processed/`, and the trained models in `checkpoints/`. No Node build is needed. The page styling loads Tailwind and Google Fonts from public CDNs, so full styling needs an internet connection.

If the `py` launcher is unavailable, run the same command with the full path to your Python 3.12.

## Screen

`frontend/screens/2_recommendations.html`: search the MovieLens catalog, edit a history, choose a model, generate top-10.

## Layout

```text
app/
  main.py                  Streamlit entry: loads artifacts, holds session state, validates actions, calls inference
  frontend/
    index.html             Streamlit component host
    bridge.js              Passes state and browser events between Python and the page
    screen.js              Wires up buttons, search, model choice, result rendering
    live.css               Layout and responsive styling
    screens/               The recommendations page template
```

Read the files in this order: `main.py`, `index.html`, `bridge.js`, `screen.js`, then `screens/` and `live.css`. Model code lives in `src/`.

## Data flow

```text
page controls -> screen.js -> bridge.js -> main.py (validated action, per-session state)
  -> src/inference/recommend_movies.py (CPU checkpoints)
  -> rankings, scores, fallback status, latency, window length
```

Everything runs in one Streamlit process. There is no REST API or separate frontend server.

## Behavior

- **Search:** filters the real MovieLens catalog by title or genre.
- **History editing:** add, remove, reorder, presets, and clear update server-side session history using internal item IDs.
- **Existing users:** loading a user reads only their training split.
- **Models:** SASRec, GRU4Rec, Popularity, or a three-model comparison. Generate calls inference with `top_k=10` and `exclude_seen=True`.
- **Stale results:** changing the history or model hides old results until you generate again.
- **Empty history:** falls back to Popularity and shows the reason.
- **Scores:** raw model outputs, not percentages or probabilities, and not comparable across models.
- **Safety:** invalid actions are rejected, event IDs prevent duplicate actions on reruns, and each browser session keeps its own history.

## Tests

```powershell
py -3.12 -m pytest tests/test_app.py tests/test_inference.py -q -p no:cacheprovider
```

These cover ranking agreement across models, cold start, session isolation, duplicate selections, training-only user loading, long-history exclusion, invalid events, component registration, and event deduplication.

The tests do not replace a manual browser check of JavaScript transport and responsive layout, which has not been done.
