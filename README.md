# CineNext AI — Sequential Movie Recommendation with Transformers (SASRec)

<!--
Project: CineNext AI — Team 39
File: README.md
Responsible Student: Both students (Hoàng Ngọc So & Quách Tú Mỹ)
Purpose: Comprehensive technical documentation, end-to-end pipeline workflow, CLI reference, verified experimental results, error analysis, and application guide
-->

**Self-Attentive Sequential Recommendation (`SASRec`) vs. Recurrent (`GRU4Rec`) vs. Non-Personalized (`Popularity`) on MovieLens 1M**

- **Team 39**: Hoàng Ngọc So & Quách Tú Mỹ
- **Application**: **CineNext AI** — a Streamlit application with one connected HTML Recommendations screen and CPU inference
- **Academic Deliverables (Included in Repository)**:
  - Academic Report (18 pages, editable DOCX): [`docs/report/CineNext_AI_Team39_Report.docx`](docs/report/CineNext_AI_Team39_Report.docx)
  - Presentation Deck (5 slides + balanced speaker notes, editable PPTX): [`docs/presentation/CineNext_AI_Team39_Presentation.pptx`](docs/presentation/CineNext_AI_Team39_Presentation.pptx)

> **Headline Finding (MovieLens 1M Held-Out Test, `6,038 / 6,040` eligible users, full `3,704`-item catalog, 3-seed mean ± std across seeds `42, 123, 2026`):**
> **SASRec** achieves **`HR@10 = 0.2475 ± 0.0042`** and **`NDCG@10 = 0.1336 ± 0.0029`**, outperforming dimension-matched **GRU4Rec** (`0.2147 ± 0.0038` / `0.1125 ± 0.0030`) by **`+15.3%` relative HR@10** and **`+18.8%` relative NDCG@10** (canonical-checkpoint McNemar test: `χ² = 38.82, p = 4.64e-10`), and outperforming **Popularity** (`0.0353` / `0.0173`) by **`7.0×` HR@10** and **`7.7×` NDCG@10**, with a **`2.48×` lift on long-tail movies** (`0.1163` vs. `0.0469`).

---

## Quick start

Run commands from the repository root using a Python 3.11+ environment with the dependencies installed. The recorded local environment uses Python 3.12.

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 -m streamlit run app/main.py
```

Open the local URL printed by Streamlit. If the Windows `py` launcher is unavailable, use `python` from the same dependency-equipped environment or the full path to that interpreter.

The app requires `data/processed/movies.csv`, `item_mapping.json`, and `splits.json`, plus `checkpoints/sasrec_best.pt`, `gru4rec_best.pt`, and `popularity.json`. If these are missing, follow [setup and reproduction](#5-installation-hardware--full-cli-reference). Starting the app does not train models. There is no Node build; Tailwind and Google Fonts load from external CDNs, so full styling needs internet access.

## Table of Contents

1. [Problem Formulation & Research Question](#1-problem-formulation--research-question)
2. [End-to-End Pipeline Workflow](#2-end-to-end-pipeline-workflow)
   - [Runtime Execution Pipeline (Step-by-Step When Running)](#runtime-execution-pipeline-step-by-step-when-running)
   - [Visual System Pipeline](#visual-system-pipeline)
   - [Stage 1 — Data Acquisition & Zero-Leakage Preprocessing](#stage-1--data-acquisition--zero-leakage-preprocessing)
   - [Stage 2 — Sequence Batching, Left-Padding & Training-Only Negative Sampling](#stage-2--sequence-batching-left-padding--training-only-negative-sampling)
   - [Stage 3 — Model Architectures & Tensor Shape Flow](#stage-3--model-architectures--tensor-shape-flow)
   - [Stage 4 — Training Loop, Sampled BCE Loss & Checkpoint Protocol](#stage-4--training-loop-sampled-bce-loss--checkpoint-protocol)
   - [Stage 5 — Fair Full-Catalog Evaluation, OFAT Sweeps & Multi-Seed Benchmarking](#stage-5--fair-full-catalog-evaluation-ofat-sweeps--multi-seed-benchmarking)
   - [Stage 6 — Portable CPU Inference & CineNext AI Streamlit Application](#stage-6--portable-cpu-inference--cinenext-ai-streamlit-application)
3. [Repository Architecture & One-Responsibility-Per-File Map](#3-repository-architecture--one-responsibility-per-file-map)
4. [MovieLens 1M Dataset Statistics](#4-movielens-1m-dataset-statistics)
5. [Installation, Hardware & Full CLI Reference](#5-installation-hardware--full-cli-reference)
6. [Verified Experimental Results](#6-verified-experimental-results)
   - [Stage 1: Complete 16-Run OFAT Validation Sweep](#stage-1-complete-16-run-ofat-validation-sweep)
   - [Stage 2: Final 3-Seed Held-Out Test Benchmark](#stage-2-final-3-seed-held-out-test-benchmark)
7. [Stratified Error Analysis & Concrete Case Studies](#7-stratified-error-analysis--concrete-case-studies)
8. [CineNext AI Web Application](#8-cinenext-ai-web-application)
9. [Verification and Testing](#9-verification-and-testing)
10. [Known Limitations & Future Work](#10-known-limitations--future-work)
11. [Team 39 Responsibilities](#11-team-39-responsibilities)
12. [Academic References (IEEE Style)](#12-academic-references-ieee-style)

---

## 1. Problem Formulation & Research Question

Given a user $u \in \mathcal{U}$ and their chronologically ordered sequence of implicit movie interactions:

$$S_u = [i_1, i_2, \dots, i_{k-1}], \qquad i_t \in \mathcal{I} = \{1, 2, \dots, N\}$$

the **sequential next-item recommendation** task predicts the next movie $i_k$ that user $u$ will interact with by ranking all candidate movies $j \in \mathcal{I} \setminus S_u$ (excluding padding token `0` and previously watched movies) and returning the top-$K$ predictions ($K = 10$).

- **Research Question**: *Can self-attention-based sequential recommendation (SASRec) predict users' next movie interactions on MovieLens 1M more accurately than recurrent (GRU4Rec) and popularity-based methods?*
- **Core Project Objectives**:
  1. Engineer a **zero-leakage** chronological Leave-One-Out (LOO) preprocessing pipeline on MovieLens 1M (`PAD_ID = 0`, item vocabulary built strictly from training interactions).
  2. Implement **SASRec**, **GRU4Rec**, and **Popularity** with shared data and full-catalog evaluation. The two neural models also share the training loss and negative-sampling procedure; Popularity uses training-item counts.
  3. Conduct controlled one-factor-at-a-time (OFAT) validation sweeps, multi-seed held-out test benchmarking (`seeds = 42, 123, 2026`), and stratified error analysis to identify the user and item groups where model performance differs.
  4. Deliver **CineNext AI** — a Google Stitch MCP-designed, single-page Dark Cinematic Streamlit application supporting real-time CPU inference, editable chronological histories, side-by-side 3-model comparison, and transparent Popularity cold-start fallback.

---

## 2. End-to-End Pipeline Workflow

### Runtime Execution Pipeline (Step-by-Step When Running)

When you run the project from scratch (or launch the web app directly with existing checkpoints), code executes through five entry points in strict dependency order:

| Run Step | Command | Entry Point & Core Modules Called | Inputs | Outputs Produced |
|---|---|---|---|---|
| **1. Download** | `py -3.12 scripts/download_data.py` | [`scripts/download_data.py`](scripts/download_data.py) | Official GroupLens `ml-1m.zip` URL | `data/raw/ml-1m/{ratings.dat,movies.dat}` |
| **2. Preprocess** | `py -3.12 scripts/prepare_data.py` | [`scripts/prepare_data.py`](scripts/prepare_data.py) → [`load_movielens.py`](src/data/load_movielens.py) → [`build_sequences.py`](src/data/build_sequences.py) → [`split_leave_one_out.py`](src/data/split_leave_one_out.py) → [`compute_dataset_stats.py`](src/data/compute_dataset_stats.py) | `data/raw/ml-1m/` | `data/processed/{splits.json,item_mapping.json,user_mapping.json,movies.csv,dataset_stats.json}` |
| **3. Train (Single Run)** | `py -3.12 scripts/train.py --model sasrec --config configs/sasrec.yaml` | [`scripts/train.py`](scripts/train.py) → [`set_seed.py`](src/training/set_seed.py) → [`sequence_dataset.py`](src/training/sequence_dataset.py) ([`pad_sequence.py`](src/data/pad_sequence.py), [`sample_negatives.py`](src/data/sample_negatives.py)) → [`sasrec.py`](src/models/sasrec.py) / [`gru4rec.py`](src/models/gru4rec.py) / [`popularity.py`](src/models/popularity.py) → [`train_epoch.py`](src/training/train_epoch.py) ([`compute_bce_loss.py`](src/training/compute_bce_loss.py)) → [`evaluate_model.py`](src/evaluation/evaluate_model.py) → [`save_checkpoint.py`](src/training/save_checkpoint.py) / [`load_checkpoint.py`](src/training/load_checkpoint.py) | `data/processed/`, `configs/*.yaml` | `checkpoints/<run_id>.pt` (or `popularity.json`), `experiments/<run_id>_{history.csv,summary.json}` |
| **4. Full Benchmark** | `py -3.12 scripts/run_experiments.py --stage all` | [`scripts/run_experiments.py`](scripts/run_experiments.py) → `sweep` & `final` (via `scripts/train.py` + [`evaluate_model.py`](src/evaluation/evaluate_model.py)) → `analyze` ([`analyze_errors.py`](src/evaluation/analyze_errors.py)) → `plots` ([`plot_results.py`](src/evaluation/plot_results.py)) | `data/processed/`, `configs/*.yaml` | `checkpoints/{sasrec_best.pt,gru4rec_best.pt,popularity.json}`, `experiments/*.{csv,json}`, `experiments/figures/*.png` |
| **5. Evaluate / Serve App** | `py -3.12 scripts/evaluate.py --model all --split test --device cpu`<br/>`py -3.12 -m streamlit run app/main.py` | [`scripts/evaluate.py`](scripts/evaluate.py) → [`evaluate_model.py`](src/evaluation/evaluate_model.py) → [`compute_ranking_metrics.py`](src/evaluation/compute_ranking_metrics.py)<br/>[`app/main.py`](app/main.py) ↔ [`app/frontend/`](app/frontend/) → [`recommend_movies.py`](src/inference/recommend_movies.py) | `data/processed/`, `checkpoints/{sasrec_best.pt,gru4rec_best.pt,popularity.json}` | Evaluation JSON/table; live Top-10 CPU movie recommendations in browser |

#### Exact Runtime Call Flow

```text
[1] DATA PIPELINE  (scripts/download_data.py  ->  scripts/prepare_data.py)
    download_data.py:main()
      └─ downloads ml-1m.zip -> extracts data/raw/ml-1m/{ratings.dat, movies.dat}
    prepare_data.py:prepare_data()
      ├─ load_movielens(raw_dir)                  -> validates ints/ratings, deduplicates (user, movie)
      ├─ build_sequences(ratings_df, min=3)       -> sorts (user_id, timestamp, movie_id), keeps k >= 3
      ├─ split_leave_one_out(raw_sequences)       -> train [:-2], val [-2], test [-1]; train-only IDs 1..3704 (PAD=0)
      ├─ compute_dataset_stats(...)               -> sparsity, percentiles, coverage, train top-10
      └─ writes data/processed/{splits.json, item_mapping.json, user_mapping.json, movies.csv, dataset_stats.json}

[2] TRAINING PIPELINE  (scripts/train.py --model {popularity | gru4rec | sasrec})
    ├─ If --model popularity:
    │    PopularityRecommender().fit(train_seqs) -> evaluate_model(split="val") -> checkpoints/popularity.json
    └─ If --model gru4rec | sasrec:
         load YAML config -> set_seed(seed) -> build SequenceDataset(pad_fn=pad_sequence, sample_neg_fn=sample_negatives)
         -> build DataLoader + model (GRU4Rec or SASRec) + Adam + CUDA GradScaler
         -> for epoch in 1..max_epochs:
              1. dataset.set_epoch(epoch - 1)                                # deterministic fresh negatives
              2. train_epoch(..., loss_fn=compute_bce_loss, use_amp=True)    # forward -> masked BCE -> backward -> step
              3. evaluate_model(..., split_name="val")                       # full-catalog val HR@10 & NDCG@10
              4. append row to experiments/<run_id>_history.csv
              5. if (val_ndcg10, val_hr10) improved -> save_checkpoint(checkpoints/<run_id>.pt)
              6. stop early if no improvement for `patience` epochs (default 10)
         -> load_checkpoint(best) -> re-verify val metrics -> write experiments/<run_id>_summary.json

[3] EXPERIMENT & ANALYSIS PIPELINE  (scripts/run_experiments.py --stage {sweep | final | analyze | plots | all})
    ├─ sweep   : runs OFAT validation sweeps via scripts/train.py -> experiments/hyperparameter_sweep.{csv,json}
    ├─ final   : reads tuned configs/{sasrec,gru4rec}.yaml and trains Popularity + 3 seeds (42, 123, 2026)
    │            -> copies best val seed to checkpoints/{sasrec,gru4rec}_best.pt
    │            -> evaluates held-out test split on CPU -> experiments/model_comparison.{csv,json}
    ├─ analyze : loads canonical checkpoints -> analyze_errors(..., pad_fn=pad_sequence, rank_fn=compute_ranking_metrics)
    │            -> experiments/error_analysis.json
    └─ plots   : plot_results() -> experiments/figures/{model_comparison,training_curves,hyperparameter_sweep,error_analysis}.png

[4] STANDALONE EVALUATION  (scripts/evaluate.py --model all --split test --device cpu)
    loads splits.json & item_mapping.json -> loads popularity.json + load_checkpoint(*_best.pt)
      -> evaluate_model() -> compute_ranking_metrics() -> prints markdown table & writes output JSON

[5] LIVE STREAMLIT APP & CPU INFERENCE  (py -3.12 -m streamlit run app/main.py)
    Startup (cached once via @st.cache_resource):
      app/main.py:_artifacts() -> load_inference_artifacts("data/processed", "checkpoints", device="cpu")
        └─ loads movies.csv, item_mapping.json, splits.json, popularity.json, gru4rec_best.pt, sasrec_best.pt (.eval())
    Per browser session & user action:
      2_recommendations.html + screen.js -> bridge.js -> app/main.py:_handle_event(state, event, artifacts)
        ├─ edits history / selects preset / loads train-only MovieLens user / switches model (marks results dirty)
        └─ on action == "generate":
             recommend_movies(history, model_name, artifacts, top_k=10, exclude_seen=True)
               ├─ separates valid mapped IDs (1..3704) from invalid/0 -> ignored_ids
               ├─ empty valid history & neural model -> falls back to Popularity (fallback_used=True)
               ├─ left-truncates input window to max_seq_len (200) via pad_sequence() -> model.predict_all() on CPU
               ├─ masks PAD_ID=0 and ALL valid items from the full watch history -> -inf
               └─ deterministic rank via np.lexsort -> enriches Top-10 with title, genres, score, latency_ms
        └─ st.rerun() sends updated state & Top-10 rankings back through bridge.js -> screen.js renders cards
```

### Visual System Pipeline

```mermaid
flowchart TD
    subgraph S1["Stage 1: Data Acquisition & Zero-Leakage Preprocessing"]
        A1["GroupLens ml-1m.zip"] --> A2["scripts/download_data.py<br/>data/raw/ml-1m/{ratings,movies}.dat"]
        A2 --> A3["src/data/load_movielens.py<br/>Validate ints/ratings 1-5, dedup (u,m)"]
        A3 --> A4["src/data/build_sequences.py<br/>Sort by (user, timestamp, movie_id), k >= 3"]
        A4 --> A5["src/data/split_leave_one_out.py<br/>Train: [:-2] | Val: [-2] | Test: [-1]<br/>Train-only item vocab 1..3704, PAD=0"]
        A5 --> A6["src/data/compute_dataset_stats.py<br/>data/processed/{splits,mappings,stats,movies.csv}"]
    end

    subgraph S2["Stage 2: Training Data & Models"]
        A6 --> B1["src/training/sequence_dataset.py<br/>Injected pad_sequence + sample_negatives<br/>Yields (input_ids, pos_ids, neg_ids) [B, L]"]
        B1 --> B2["src/models/sasrec.py<br/>Pre-LN Causal Self-Attention (2L, 2H)"]
        B1 --> B3["src/models/gru4rec.py<br/>Padding-Invariant Packed GRU (1L)"]
        A6 --> B4["src/models/popularity.py<br/>Pure NumPy Train-Frequency Ranker"]
    end

    subgraph S3["Stage 3: Single-GPU Training & Validation Selection"]
        B2 & B3 --> C1["scripts/train.py + src/training/*<br/>CUDA AMP, Adam, Masked Sampled BCE<br/>Early Stopping strictly on Val NDCG@10"]
        B4 --> C3
        C1 --> C2["scripts/run_experiments.py --stage sweep<br/>Symmetric 7-pt OFAT + Combined Check (Val Only)<br/>Winners locked in configs/{sasrec,gru4rec}.yaml"]
        C2 --> C3["scripts/run_experiments.py --stage final<br/>Multi-Seed Training (42, 123, 2026)<br/>Canonical checkpoints/{sasrec,gru4rec}_best.pt"]
    end

    subgraph S4["Stage 4: Fair Held-Out Test Eval, Error Analysis & Plots"]
        C3 --> D1["src/evaluation/evaluate_model.py + compute_ranking_metrics.py<br/>Final Held-Out Evaluation (6,038 / 6,040 users, 3,704 items)<br/>Deterministic (score desc, item_id asc) tie-break"]
        D1 --> D2["src/evaluation/analyze_errors.py<br/>History bins, Popularity tiers, Genre shifts, Case studies"]
        D1 & D2 --> D3["src/evaluation/plot_results.py<br/>4 300-DPI figures in experiments/figures/"]
    end

    subgraph S5["Stage 5: CPU Inference & CineNext AI Web App"]
        C3 & A6 --> E1["src/inference/recommend_movies.py<br/>CPU .eval(), invalid-ID filter, empty->Popularity fallback<br/>Truncate window to 200, mask ALL seen items"]
        E1 --> E2["app/main.py + app/frontend/screens/2_recommendations.html<br/>Recommendations Screen + CPU Inference"]
    end
```

---

### Stage 1 — Data Acquisition & Zero-Leakage Preprocessing

Orchestrated by [`scripts/download_data.py`](scripts/download_data.py) and [`scripts/prepare_data.py`](scripts/prepare_data.py) calling 6 single-responsibility modules under [`src/data/`](src/data/):

1. **Download & Extraction** ([`scripts/download_data.py`](scripts/download_data.py)):
   - Fetches official MovieLens 1M (`https://files.grouplens.org/datasets/movielens/ml-1m.zip`) over verified SSL using atomic `.tmp` writes and zip-slip path traversal protection.
   - Extracts `ratings.dat` and `movies.dat` into `data/raw/ml-1m/` (idempotent: skips if already extracted; completely excluded from Git via [`.gitignore`](.gitignore)).
2. **Loading, Validation & Deduplication** ([`src/data/load_movielens.py`](src/data/load_movielens.py)):
   - Parses `ratings.dat` (`UserID::MovieID::Rating::Timestamp`) and `movies.dat` (`MovieID::Title::Genres`, `latin-1` encoding preserving all 47 non-ASCII movie titles).
   - Validates non-null integers, positive IDs, and ratings in `[1, 5]`.
   - Sorts stably (`mergesort`) by `(user_id, timestamp, movie_id)` and deduplicates repeated `(user_id, movie_id)` pairs keeping the earliest chronological interaction (`keep="first"`).
3. **Chronological Sequence Construction** ([`src/data/build_sequences.py`](src/data/build_sequences.py)):
   - Breaks equal timestamps deterministically by ascending `movie_id`.
   - Groups interactions into chronological lists per user and filters users with `< 3` interactions (ensuring every remaining user has at least 1 train, 1 validation, and 1 test item).
4. **Leave-One-Out Split & Training-Only Vocabulary** ([`src/data/split_leave_one_out.py`](src/data/split_leave_one_out.py)):

```text
User chronological history (k >= 3):   A  ->  B  ->  C  ->  D  ->  E  ->  F  ->  G
                                       |<--------- Train --------->|   Val   Test

  Training pairs:        (A -> B), (A,B -> C), (A,B,C -> D), (A,B,C,D -> E)
  Validation task:       Input [A, B, C, D, E]    ->  Predict F   (mask {0, A..E})
  Held-out test task:    Input [A, B, C, D, E, F] ->  Predict G   (mask {0, A..F})
```

   - **Strict Zero-Leakage Item Vocabulary**: Contiguous IDs `1 .. 3,704` (`PAD_ID = 0`) are assigned **exclusively from items appearing in `train` splits**. Two movies in MovieLens 1M (`raw_movie_id ∈ {2226, 3280}`) appear only in held-out test interactions; they are **never** added to the vocabulary and their corresponding test targets map to `null` (excluded uniformly across all models, reported transparently as `99.97%` test coverage).
5. **Statistics & Local Artifact Persistence** ([`src/data/compute_dataset_stats.py`](src/data/compute_dataset_stats.py)):
   - Saves 5 clean local artifacts under `data/processed/`:
     - `splits.json` — `{"<user_id>": {"train": [int, ...], "val": int | null, "test": int | null}}`
     - `item_mapping.json` — `{"pad_id": 0, "num_items": 3704, "raw_to_id": {...}, "id_to_raw": {...}}`
     - `user_mapping.json` — `{"num_users": 6040, "raw_to_id": {...}, "id_to_raw": {...}}`
     - `movies.csv` — `item_id,raw_movie_id,title,genres` (`3,704` rows, `0` nulls, UTF-8)
     - `dataset_stats.json` — counts, sparsity, sequence percentiles, coverage, and training-only top-10 popular movies.

**Data Leakage Prevention Checklist (Verified Automatically in Tests):**
- Item vocabulary (`1..3,704`) built strictly from `train` interactions only.
- Popularity counts computed strictly from `train` interactions only.
- Training negative samples exclude only `set(user_train_seq)` — **never** held-out `val` or `test` targets.
- `PAD_ID = 0` is reserved for sequence padding; it is excluded from the item vocabulary, valid loss positions, sampled negative items, and recommendation candidates. Padded target and negative tensors do contain zeros.
- Validation split (`val`) drives early stopping and hyperparameter selection; `test` targets are excluded from checkpoint and hyperparameter selection. Final evaluation and later error analysis read the held-out split.
- Causal self-attention mask blocks all future positions (`k > q`) in both forward activations and backward gradients.

---

### Stage 2 — Sequence Batching, Left-Padding & Training-Only Negative Sampling

Handled by [`src/data/pad_sequence.py`](src/data/pad_sequence.py), [`src/data/sample_negatives.py`](src/data/sample_negatives.py), and [`src/training/sequence_dataset.py`](src/training/sequence_dataset.py):

- **Left-Padding & Left-Truncation** ([`pad_sequence.py`](src/data/pad_sequence.py)): Sequences longer than `max_seq_len` (`L = 200` in final tuned configs) keep the most recent `L` items (`seq[-L:]`); shorter sequences are left-padded with `0` so the most recent item always sits at index `L - 1`.
  - Example (`L = 5`, history `[12, 45, 7]`): `[0, 0, 12, 45, 7]`.
- **Shifted Next-Item Training Pairs** ([`sequence_dataset.py`](src/training/sequence_dataset.py)): For each user's training sequence `[i_1, ..., i_T]` (`T >= 2`; users with `T < 2` are safely skipped):
  - `input_ids`: left-padded `[i_1, ..., i_{T-1}]` — shape `(B, L)`, dtype `torch.long`
  - `pos_ids`: left-padded `[i_2, ..., i_T]` — shape `(B, L)`, dtype `torch.long` (`0` at padded steps)
  - `neg_ids`: left-padded `[n_2, ..., n_T]` — shape `(B, L)`, dtype `torch.long` (`0` at padded steps), where each $n_t$ is sampled uniformly from $\{1, \dots, 3704\} \setminus \text{set}(\text{train}_u)$ via fast vectorized NumPy rejection sampling ([`sample_negatives.py`](src/data/sample_negatives.py)).
- **Reproducible Multi-Epoch Negatives**: Calling `dataset.set_epoch(epoch)` seeds per-item RNG deterministically via `seed + epoch * 1_000_003 + idx`, producing fresh negative samples each epoch with exact reproducibility.
- **Zero Sibling Imports**: `SequenceDataset` receives `pad_fn` and `sample_neg_fn` as injected callables from `scripts/train.py`, keeping every single-job `src/` file completely decoupled.

---

### Stage 3 — Model Architectures & Tensor Shape Flow

All three models follow a unified scoring and recommendation contract (`B` = batch size, `L` = `max_seq_len`, `D` = `embedding_dim`, `V = num_items + 1 = 3,705`):

#### 1. Main Model — SASRec ([`src/models/sasrec.py`](src/models/sasrec.py), `699,264` parameters at `L=200, D=128`)

```text
input_ids (B, L)
  ├─► item_emb(input_ids) * sqrt(D) + pos_emb(max_seq_len - L .. max_seq_len - 1)   [B, L, D]
  ├─► emb_dropout(·) * non_pad_mask                                                 [B, L, D]
  ├─► 2× Pre-LN _SASRecBlock:
  │     ├─ LayerNorm -> Causal MultiheadAttention (2 heads, 3D NaN-free bool mask) -> Dropout -> Residual -> * non_pad_mask
  │     └─ LayerNorm -> Pointwise FFN (Linear D->H -> ReLU -> Dropout -> Linear H->D) -> Dropout -> Residual -> * non_pad_mask
  ├─► final_norm(·) * non_pad_mask                                                  [B, L, D]
  └─► predict_all: seq_repr[:, -1, :] (B, D) @ item_emb.weight.T (D, V)             [B, V], col 0 = -inf
```

- **Scaled Dot-Product Causal Self-Attention**:
  $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V$$
- **NaN-Free 3D Causal + Padding Attention Mask**: Combining upper-triangular causal masking (`k > q`) with padding-key masking (`input_ids == 0`) leaves left-padded query positions with all keys masked (`softmax([-inf, ..., -inf]) = NaN`), which corrupts backward gradients via `0 * NaN = NaN`. `SASRec` solves this cleanly by unmasking **only the self-diagonal `(q, q)` for padded queries** (`attn_mask = (causal | pad_key) & ~(pad_query & eye)`), then multiplying outputs by `non_pad_mask` after every sub-layer. Real queries strictly attend only to past/present non-pad items, while padded and even all-zero sequences `[0, ..., 0]` remain 100% finite in forward and backward passes under both `fp32` and CUDA AMP `fp16`.
- **Right-Aligned Positional Embeddings**: Indexing `positions = torch.arange(max_seq_len - L, max_seq_len)` matches standard `0 .. max_seq_len - 1` when `L == max_seq_len` while guaranteeing strict left-padding invariance across arbitrary shorter sequence lengths `L < max_seq_len`.

#### 2. Baseline 1 — GRU4Rec ([`src/models/gru4rec.py`](src/models/gru4rec.py), `573,312` parameters at `L=200, D=128`)

- **Strict Left-Padding Invariance**: Because PyTorch `nn.GRU` carries nonzero recurrent bias terms, feeding leading zero vectors drifts hidden states before the first real item arrives. `GRU4Rec` compacts each sequence's non-pad embeddings, runs `pack_padded_sequence(..., enforce_sorted=False)` → `nn.GRU` → `pad_packed_sequence`, applies external output dropout (`nn.Dropout(0.2)` — necessary because PyTorch disables internal GRU dropout when `num_layers == 1`), and scatters real representations back into their original right-aligned positions while leaving padded slots strictly `0.0` (safely handling all-padding rows without crashing).
- **Documented Differences from Hidasi et al. (2016)**: Adapted from anonymous session-parallel mini-batches with BPR/TOP1 losses to user-level chronological MovieLens 1M sequences trained with Adam (`lr = 0.001`) and sampled BCE over tied item embeddings — identical to SASRec for a controlled, fair architectural comparison.

#### 3. Baseline 2 — Popularity ([`src/models/popularity.py`](src/models/popularity.py), Pure Python/NumPy)

- Counts item frequencies strictly across `train` splits (`PAD_ID = 0` set to `-inf`), excludes previously seen user history, and ranks deterministically via `np.lexsort((item_ids, -scores))` (descending score, ascending `item_id`). No neural network wrapper.

| Property | Popularity | GRU4Rec | SASRec |
|---|---|---|---|
| Implementation | Pure NumPy / Python | PyTorch `nn.GRU` (1 layer) | PyTorch Pre-LN Transformer (2 layers, 2 heads) |
| Tuned Parameters (`L=200, D=128`) | `3,704` frequency counts | `573,312` trainable params | `699,264` trainable params |
| Sequential Context Mechanism | None (global frequency) | Sequential recurrent state compression | Direct causal multi-head self-attention |
| Peak allocated GPU memory across final runs (RTX 4060) | N/A (CPU only) | `131.6 MB` | `329.1 MB` |
| Batch CPU Inference Latency | `0.0265 ms/user` | `0.2782 ± 0.0069 ms/user` | `0.7898 ± 0.0053 ms/user` |

---

### Stage 4 — Training Loop, Sampled BCE Loss & Checkpoint Protocol

Orchestrated by [`scripts/train.py`](scripts/train.py) combining 5 single-job training modules in [`src/training/`](src/training/):

- **Deterministic Seeding** ([`set_seed.py`](src/training/set_seed.py)): Seeds Python `random`, NumPy, PyTorch CPU, and CUDA.
- **Masked Sampled Binary Cross-Entropy** ([`compute_bce_loss.py`](src/training/compute_bce_loss.py)):

$$\mathcal{L} = -\frac{1}{2|\mathcal{M}|} \sum_{(b,t) \in \mathcal{M}} \Big[\log \sigma\!\big(s^+_{b,t}\big) + \log\!\big(1 - \sigma(s^-_{b,t})\big)\Big], \qquad \mathcal{M} = \{(b,t) : \text{pos}_{b,t} \neq 0\}$$

  where $s^+_{b,t} = \mathbf{h}_{b,t}^\top \mathbf{e}_{\text{pos}_{b,t}}$ and $s^-_{b,t} = \mathbf{h}_{b,t}^\top \mathbf{e}_{\text{neg}_{b,t}}$. The factor `2` matches the mean over concatenated positive and negative logits in `binary_cross_entropy_with_logits`. With no valid positions, the implementation returns `(pos_logits.float().sum() + neg_logits.float().sum()) * 0.0` to retain both gradient paths.
- **Mixed-Precision Epoch Runner** ([`train_epoch.py`](src/training/train_epoch.py)): Runs under `torch.amp.autocast("cuda")` + `GradScaler`, accepts `loss_fn` via dependency injection (zero sibling imports), rejects non-finite losses, and logs training-loop wall time excluding validation (`epoch_sec`) and peak GPU allocation (`gpu_mem_mb`).
- **Single-GPU Safety Progression**: Supports `--one-batch` smoke check → `--max-epochs 1` smoke check → full training (`batch_size=128`, `Adam lr=0.001`, `max_epochs=100`, `patience=10`), saving the best checkpoint strictly by **`(val_ndcg10, val_hr10)`**.
- **Standardized Portable Checkpoints** ([`save_checkpoint.py`](src/training/save_checkpoint.py), [`load_checkpoint.py`](src/training/load_checkpoint.py)):
  - Neural checkpoints (`checkpoints/*.pt`) store `model_name`, CPU-portable `model_state_dict`, full `config`, `num_items`, `pad_id`, `seed`, `best_epoch`, `best_val_ndcg10`, `best_val_hr10` and load with `map_location="cpu"` by default.
  - Popularity artifact (`checkpoints/popularity.json`) stores `model_name`, `num_items`, `pad_id`, and `item_counts`.

---

### Stage 5 — Fair Full-Catalog Evaluation, OFAT Sweeps & Multi-Seed Benchmarking

Orchestrated by [`scripts/run_experiments.py`](scripts/run_experiments.py) and [`scripts/evaluate.py`](scripts/evaluate.py) using [`src/evaluation/`](src/evaluation/):

- **Exact Full-Catalog Ranking Metrics** ([`compute_ranking_metrics.py`](src/evaluation/compute_ranking_metrics.py)):
  - Scores all `3,704` training-observed movies, masking `PAD_ID = 0` and all prior history (`train` for validation; `train + [val]` for test) to `-inf`, asserting the ground-truth target is unmasked.
  - Computes exact 1-indexed rank $r$ in $O(V)$ under deterministic `(score desc, item_id asc)` tie-breaking:
    $$r = 1 + \sum_{j} \mathbb{I}[s_j > s_{i^*}] + \sum_{j < i^*} \mathbb{I}[s_j = s_{i^*}]$$
    $$\text{HR@10} = \mathbb{I}[r \le 10], \qquad \text{NDCG@10} = \frac{\mathbb{I}[r \le 10]}{\log_2(r + 1)}$$
- **4-Stage Resumable Experimental Protocol** (`scripts/run_experiments.py --stage sweep | final | analyze | plots | all`):
  1. `sweep` runs symmetric 7-point OFAT sweeps on **`val`** with `seed=42`. It explicitly starts from `L=100`, `D=H=64`, and `dropout=0.2`, then varies one factor at a time. When at least two factors improve validation NDCG@10, it evaluates a combined candidate. The YAML files supply the tuned settings used for final training.
  2. `final`: Trains locked winning configs (`configs/sasrec.yaml`, `configs/gru4rec.yaml`) across seeds **`42, 123, 2026`** sequentially on the RTX 4060, copies the best validation seed per model to canonical `checkpoints/{sasrec,gru4rec}_best.pt`, and evaluates the held-out `test` split on CPU to compute `mean ± std (ddof=1)` and CPU latency.
  3. `analyze` ([`analyze_errors.py`](src/evaluation/analyze_errors.py)): Computes stratified held-out test breakdowns (history length, target popularity tiers, genre shift, win/loss partition, and 10 real anonymized case studies).
  4. `plots` ([`plot_results.py`](src/evaluation/plot_results.py)): Generates 4 publication-grade 300-DPI Matplotlib figures under `experiments/figures/`.

---

### Stage 6 — Portable CPU Inference & CineNext AI Streamlit Application

Handled by [`src/inference/recommend_movies.py`](src/inference/recommend_movies.py) and [`app/`](app/):

```text
User history_item_ids (from custom builder, preset, or MovieLens user)
  │
  ├─► Separate valid mapped IDs (1..3704) vs invalid/unknown/0 -> ignored_ids
  │
  ├─► Valid history empty & neural model requested?
  │     ├─ YES -> Transparent Popularity Fallback (fallback_used=True, model_used="popularity")
  │     └─ NO  -> Left-truncate input to last 200 items -> CPU .eval() predict_all()
  │
  ├─► Mask PAD_ID (0) + ALL valid items from FULL history (even beyond 200!) -> -inf
  ├─► Deterministic rank (score desc, item_id asc) -> Top-K enriched with title, genres, score, latency_ms
  └─► Render in single-page Dark Cinematic Streamlit UI (adapted from Google Stitch MCP tokens)
```

---

## 3. Repository Architecture & One-Responsibility-Per-File Map

Every module under `src/` performs **exactly one job** with **zero sibling single-job imports** and **no `utils.py` or `helpers.py` catch-all files**. Only designated orchestrators (`scripts/*.py`, `app/*.py`, `src/evaluation/evaluate_model.py`, `src/inference/recommend_movies.py`) connect single-job modules.

```text
Sequential-Recommendation-with-Transformer-SASRec/
├── README.md                                 # Complete technical documentation & workflow guide
├── requirements.txt                          # Minimal 7-package dependency specification
├── .gitignore                                # Excludes data/, *.dat, *.zip, venvs, caches, secrets
├── .streamlit/
│   └── config.toml                           # Native Streamlit dark cinematic navy/indigo theme
├── configs/
│   ├── sasrec.yaml                           # Validation-selected final SASRec config (L=200, D=128, 2H, 2L, drop=0.2)
│   └── gru4rec.yaml                          # Validation-selected final GRU4Rec config (L=200, D=128, 1L, drop=0.2)
├── src/
│   ├── data/                                 # Stage 1–2: Single-job MovieLens data modules
│   │   ├── load_movielens.py                 # Load, validate & deduplicate ratings.dat + movies.dat
│   │   ├── build_sequences.py                # Deterministic chronological sort & k>=3 user filtering
│   │   ├── split_leave_one_out.py            # Leave-one-out split + strict train-only ID mapping (PAD=0)
│   │   ├── pad_sequence.py                   # Left-pad / left-truncate sequences to max_seq_len
│   │   ├── sample_negatives.py               # Fast vectorized NumPy train-only negative sampler
│   │   └── compute_dataset_stats.py          # Dataset, coverage, sparsity & train-only popularity stats
│   ├── models/                               # Stage 3: Core recommendation architectures
│   │   ├── sasrec.py                         # Pre-LN causal self-attention Transformer (SASRec)
│   │   ├── gru4rec.py                        # Left-padding invariant packed GRU baseline (GRU4Rec)
│   │   └── popularity.py                     # Pure Python/NumPy training-frequency baseline
│   ├── training/                             # Stage 4: Single-job neural training modules
│   │   ├── set_seed.py                       # Deterministic Python / NumPy / PyTorch CPU & CUDA seed
│   │   ├── sequence_dataset.py               # PyTorch Dataset (injected pad_fn & sample_neg_fn)
│   │   ├── compute_bce_loss.py               # Masked sampled BCEWithLogitsLoss + zero-token guard
│   │   ├── train_epoch.py                    # Single-epoch CUDA AMP training loop + VRAM tracking
│   │   ├── save_checkpoint.py                # Standardized CPU-portable .pt checkpoint writer
│   │   └── load_checkpoint.py                # Standardized .pt checkpoint loader (CPU default)
│   ├── evaluation/                           # Stage 5: Fair evaluation, error analysis & charts
│   │   ├── compute_ranking_metrics.py        # Exact O(V) HR@K & NDCG@K with deterministic tie-break
│   │   ├── evaluate_model.py                 # Fair full-catalog evaluation orchestrator across models
│   │   ├── analyze_errors.py                 # Stratified test error analysis & win/loss case studies
│   │   └── plot_results.py                   # 300-DPI Matplotlib academic figure generator
│   └── inference/                            # Stage 6: Portable CPU recommendation engine
│       └── recommend_movies.py               # Artifact loader, edge-case handler, fallback & top-K ranker
├── scripts/                                  # Reproducible CLI orchestrators
│   ├── download_data.py                      # Official MovieLens 1M downloader (idempotent)
│   ├── prepare_data.py                       # Zero-leakage preprocessing pipeline CLI
│   ├── train.py                              # Model trainer CLI (--one-batch, smoke, full GPU training)
│   ├── evaluate.py                           # Fair multi-model checkpoint evaluator CLI
│   └── run_experiments.py                    # Resumable Single-GPU OFAT sweep, 3-seed & analysis runner
├── app/                                      # Connected CineNext AI UI
│   ├── main.py                              # Single Python UI orchestrator
│   ├── README.md                            # Launch and maintenance guide
│   └── frontend/
│       ├── index.html                       # Streamlit component host
│       ├── bridge.js                        # Python/browser messages
│       ├── screen.js                        # UI controls and rendering
│       ├── live.css                         # UI styles
│       └── screens/
│           └── 2_recommendations.html        # The current Recommendations screen
├── tests/                                    # Data, model, training, inference, and app checks
├── checkpoints/                              # Canonical and per-seed model artifacts
├── experiments/                              # Saved JSON summaries and CSV histories
│   └── figures/                              # Matplotlib experiment charts
│       ├── model_comparison.png
│       ├── training_curves.png
│       ├── hyperparameter_sweep.png
│       └── error_analysis.png
└── docs/
    ├── ARCHITECTURE.md                       # Data, model, and checkpoint contracts
    ├── PROJECT_PLAN.md                       # Original project plan
    ├── student_guides/                       # Student study documents
    ├── report/CineNext_AI_Team39_Report.docx             # 18-page editable academic DOCX report
    └── presentation/CineNext_AI_Team39_Presentation.pptx # 5-slide editable PPTX with speaker notes
```

`data/raw/`, `data/processed/`, archives, caches, virtual environments, and temporary files are ignored by Git. Checkpoints and experiment JSON/CSV files are generated artifacts, but the current `.gitignore` does not exclude them. A fresh checkout may need data preparation and model training before the app can run.

---

## 4. MovieLens 1M Dataset Statistics

Verified from local preprocessing (`data/processed/dataset_stats.json`):

| Statistic | Verified Value | Details |
|---|---:|---|
| Raw Ratings (`ratings.dat`) | `1,000,209` | Implicit interaction timestamps across 1–5 star ratings |
| Clean Deduplicated Interactions | `1,000,209` | `0` duplicate `(user_id, movie_id)` pairs found |
| Eligible Users (`k >= 3`) | `6,040` | Total sequence length: `min=20`, `median=96`, `mean=165.60`, `p90=400`, `max=2,314` |
| Distinct Rated Movies (Raw) | `3,706` | `3,704` observed in `train`; `2` test-only movies (`raw_movie_id ∈ {2226, 3280}`) excluded |
| Mapped Training Item Vocabulary | `3,704` | Contiguous IDs `1 .. 3,704`; `PAD_ID = 0` strictly reserved |
| Training Interactions | `988,129` | Train sequence length: `min=18`, `median=94`, `mean=163.60`, `p90=398`, `max=2,312` |
| Training Matrix Density / Sparsity | `4.42%` / `95.58%` | Computed strictly over `6,040 × 3,704` training matrix |
| Validation Evaluation Coverage | `6,040 / 6,040` (`100.00%`) | `0` unseen validation targets |
| Held-Out Test Evaluation Coverage | `6,038 / 6,040` (`99.97%`) | `2` unseen test targets mapped to `null`, excluded identically for all models |

**Top-5 Most Frequent Training Movies** (strictly from training split):
1. *American Beauty (1999)* (`Comedy|Drama`) — `3,377` interactions
2. *Star Wars: Episode IV - A New Hope (1977)* (`Action|Adventure|Fantasy|Sci-Fi`) — `2,978` interactions
3. *Star Wars: Episode V - The Empire Strikes Back (1980)* (`Action|Adventure|Drama|Sci-Fi|War`) — `2,978` interactions
4. *Star Wars: Episode VI - Return of the Jedi (1983)* (`Action|Adventure|Romance|Sci-Fi|War`) — `2,868` interactions
5. *Jurassic Park (1993)* (`Action|Adventure|Sci-Fi`) — `2,659` interactions

---

## 5. Installation, Hardware & Full CLI Reference

### Verified Environment & Minimal Dependencies

| Component | Verified Local Setup |
|---|---|
| Operating System | Windows 11 (`NT 10.0.26200.0`) |
| GPU (Training & Parity Checks) | NVIDIA GeForce RTX 4060 Laptop GPU (`8,188 MiB` VRAM, Driver `621.47`, CUDA `12.1`) |
| Python Interpreter | Python `3.12.10` (`py -3.12`; compatible with Python 3.11 / 3.12) |
| Core Libraries ([`requirements.txt`](requirements.txt)) | `torch>=2.5.0` (`2.5.1+cu121`), `numpy`, `pandas`, `PyYAML`, `pytest`, `streamlit`, `matplotlib` |

### Step 1 — Environment Setup

Use the same interpreter for installation, scripts, tests, and Streamlit. A virtual environment keeps project packages separate:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For the recorded CUDA 12.1 training setup, install the matching PyTorch build in that environment before the other requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The commands below use `py -3.12` for the existing local environment. If you created `.venv`, replace it with `.\.venv\Scripts\python.exe`. The web app uses CPU inference; CUDA is used for the recorded training runs. `requirements.txt` specifies minimum versions, not an exact environment lock.

### Step 2 — Prepare the Dataset

```powershell
py -3.12 scripts/download_data.py
py -3.12 scripts/prepare_data.py
```

### Step 3 — Reproduce the Benchmark When Models Are Missing

Run one training job at a time. First check a single batch and a short run, with temporary outputs:

```powershell
py -3.12 scripts/train.py --model sasrec --config configs/sasrec.yaml --one-batch --checkpoint-dir tmp/smoke --experiments-dir tmp/smoke
py -3.12 scripts/train.py --model sasrec --config configs/sasrec.yaml --max-epochs 1 --run-id smoke --checkpoint-dir tmp/smoke --experiments-dir tmp/smoke
```

The complete workflow runs validation sweeps, final training over three seeds, evaluation, error analysis, and plotting. It writes the canonical checkpoints required by the app and can reuse matching existing runs:

```powershell
py -3.12 scripts/run_experiments.py --stage all
```

To use the existing final configurations without repeating the sweep:

```powershell
py -3.12 scripts/run_experiments.py --stage final
py -3.12 scripts/run_experiments.py --stage analyze
```

To regenerate all four charts, run `py -3.12 scripts/run_experiments.py --stage plots`. This also requires `experiments/hyperparameter_sweep.json` from the sweep stage, in addition to final results, histories, and error analysis.

These commands write experiment artifacts. Preserve copies first if you need to retain a previous benchmark. Individual `scripts/train.py` runs create run-specific checkpoints; they do not perform the final stage's best-seed selection and canonical checkpoint copying.

### Step 4 — Evaluate or Launch Existing Models

Write an ad hoc evaluation to a separate output so it does not replace the saved multi-seed summary:

```powershell
py -3.12 scripts/evaluate.py --model all --split test --device cpu --output tmp/canonical_evaluation.json
py -3.12 -m streamlit run app/main.py
```

One Streamlit process serves the Python inference code and connected HTML UI. See [the app guide](app/README.md) for controls and data flow.

---

### Complete CLI Flag Reference

| Script | Key Arguments | Purpose |
|---|---|---|
| [`scripts/download_data.py`](scripts/download_data.py) | `--output-dir` (`data/raw`) | Downloads and extracts official `ml-1m.zip` idempotently |
| [`scripts/prepare_data.py`](scripts/prepare_data.py) | `--raw-dir` (`data/raw/ml-1m`), `--processed-dir` (`data/processed`), `--min-interactions` (`3`) | Runs the 6-module zero-leakage preprocessing pipeline |
| [`scripts/train.py`](scripts/train.py) | `--model {popularity,gru4rec,sasrec}`, `--config`, `--seed`, `--max-epochs`, `--max-seq-len`, `--embedding-dim`, `--hidden-dim`, `--dropout`, `--one-batch`, `--run-id`, `--eval-test`, `--no-amp`, `--data-dir`, `--checkpoint-dir`, `--experiments-dir` | Trains Popularity or neural models with CUDA AMP, early stopping on `val NDCG@10`, and portable checkpoints |
| [`scripts/evaluate.py`](scripts/evaluate.py) | `--model {popularity,gru4rec,sasrec,all}`, `--split {val,test,both}`, `--device {cpu,cuda}`, `--gru4rec-checkpoint` (`checkpoints/gru4rec_best.pt`), `--sasrec-checkpoint` (`checkpoints/sasrec_best.pt`), `--popularity-checkpoint` (`checkpoints/popularity.json`), `--output` (`experiments/model_comparison.json`) | Fair full-catalog evaluation and CPU latency measurement |
| [`scripts/run_experiments.py`](scripts/run_experiments.py) | `--stage {sweep,final,analyze,plots,all}`, `--data-dir`, `--configs-dir`, `--checkpoint-dir`, `--experiments-dir`, `--figures-dir` | Resumable sequential Single-GPU orchestrator for sweeps, multi-seed runs, error analysis, and 300-DPI figures |

### Final Tuned Model Configurations ([`configs/sasrec.yaml`](configs/sasrec.yaml) & [`configs/gru4rec.yaml`](configs/gru4rec.yaml))

| Parameter | `SASRec` (`configs/sasrec.yaml`) | `GRU4Rec` (`configs/gru4rec.yaml`) | Selection Source |
|---|---:|---:|---|
| `max_seq_len` (`L`) | `200` | `200` | Phase 5 OFAT validation sweep (`50 / 100 / 200`) |
| `embedding_dim` (`D`) / `hidden_dim` (`H`) | `128` / `128` | `128` / `128` | Phase 5 OFAT validation sweep (`32 / 64 / 128`) |
| `dropout` | `0.2` | `0.2` | Phase 5 OFAT validation sweep (`0.1 / 0.2 / 0.3`) |
| Architecture Depth / Width | `2` Pre-LN blocks, `2` attention heads | `1` packed GRU layer + external dropout | Controlled baseline design |
| Optimization | `Adam`, `lr=0.001`, `batch_size=128`, `1` neg/pos | `Adam`, `lr=0.001`, `batch_size=128`, `1` neg/pos | Identical training objective |
| Schedule & Precision | `max_epochs=100`, `patience=10`, `use_amp=true` | `max_epochs=100`, `patience=10`, `use_amp=true` | Early stop on `val NDCG@10` |

---

## 6. Verified Experimental Results

### Stage 1: Complete 16-Run OFAT Validation Sweep

All 16 runs were trained sequentially on the RTX 4060 (`seed = 42`, `val` split only — `6,040 / 6,040` users; held-out `test` split remained untouched). Both SASRec and GRU4Rec independently converged on the exact same winning configuration (`L = 200, D = 128, H = 128, dropout = 0.2`), giving both models the same sequence length, embedding dimension, and dropout. Parameter counts still differ: SASRec has `699,264`, compared with `573,312` for GRU4Rec.

| Model | Sweep Axis | `L` | `D` (`=H`) | `dropout` | Best Ep / Ran | Val HR@10 | Val NDCG@10 | Train Time | Peak VRAM | Winner |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| SASRec | Center (Default) | 100 | 64 | 0.2 | 97 / 100 | `0.2450` | `0.1274` | `229.1 s` | `101.4 MB` | |
| SASRec | `max_seq_len` | 50 | 64 | 0.2 | 84 / 94 | `0.2210` | `0.1143` | `171.4 s` | `62.1 MB` | |
| SASRec | `max_seq_len` | **200** | 64 | 0.2 | 97 / 100 | `0.2513` | `0.1314` | `238.3 s` | `202.9 MB` | |
| SASRec | `embedding_dim` | 100 | 32 | 0.2 | 97 / 100 | `0.2003` | `0.1014` | `201.7 s` | `66.7 MB` | |
| SASRec | `embedding_dim` | 100 | **128** | 0.2 | 59 / 69 | `0.2550` | `0.1361` | `139.0 s` | `173.9 MB` | |
| SASRec | `dropout` | 100 | 64 | 0.1 | 97 / 100 | `0.2402` | `0.1250` | `198.0 s` | `101.4 MB` | |
| SASRec | `dropout` | 100 | 64 | 0.3 | 97 / 100 | `0.2326` | `0.1209` | `192.0 s` | `101.4 MB` | |
| **SASRec** | **Combined** | **200** | **128** | **0.2** | **53 / 63** | **`0.2659`** | **`0.1414`** | **`178.5 s`** | **`329.1 MB`** | **Yes** |
| GRU4Rec | Center (Default) | 100 | 64 | 0.2 | 99 / 100 | `0.1760` | `0.0857` | `261.3 s` | `50.8 MB` | |
| GRU4Rec | `max_seq_len` | 50 | 64 | 0.2 | 99 / 100 | `0.1520` | `0.0753` | `212.5 s` | `35.1 MB` | |
| GRU4Rec | `max_seq_len` | **200** | 64 | 0.2 | 100 / 100 | `0.1858` | `0.0926` | `329.6 s` | `71.4 MB` | |
| GRU4Rec | `embedding_dim` | 100 | 32 | 0.2 | 99 / 100 | `0.1240` | `0.0608` | `260.1 s` | `33.1 MB` | |
| GRU4Rec | `embedding_dim` | 100 | **128** | 0.2 | 99 / 100 | `0.2214` | `0.1141` | `249.5 s` | `82.2 MB` | |
| GRU4Rec | `dropout` | 100 | 64 | 0.1 | 99 / 100 | `0.1737` | `0.0857` | `264.1 s` | `50.8 MB` | |
| GRU4Rec | `dropout` | 100 | 64 | 0.3 | 100 / 100 | `0.1654` | `0.0827` | `288.8 s` | `50.8 MB` | |
| **GRU4Rec** | **Combined** | **200** | **128** | **0.2** | **100 / 100** | **`0.2275`** | **`0.1182`** | **`504.5 s`** | **`130.1 MB`** | **Yes** |

![Controlled OFAT Hyperparameter Sweep](experiments/figures/hyperparameter_sweep.png)

---

### Stage 2: Final 3-Seed Held-Out Test Benchmark

Recorded evaluation on the held-out MovieLens 1M `test` split (`6,038 / 6,040 = 99.97%` eligible users, full `3,704`-item catalog, CPU inference, `ddof = 1` sample standard deviation across seeds `42, 123, 2026`):

#### Aggregated Multi-Seed Summary

| Model | Final Config | Val HR@10 | Val NDCG@10 | **Test HR@10** | **Test NDCG@10** | CPU Latency | Best Val Seed |
|---|---|---:|---:|---:|---:|---:|---|
| **Popularity** | Train counts | `0.0417` | `0.0206` | `0.0353` | `0.0173` | `0.0265 ms/user` | Deterministic |
| **GRU4Rec** | `L=200, D=128, 1L, drop=0.2` | `0.2316 ± 0.0053` | `0.1193 ± 0.0022` | `0.2147 ± 0.0038` | `0.1125 ± 0.0030` | `0.2782 ± 0.0069 ms/user` | `seed=2026` (`gru4rec_best.pt`) |
| **SASRec** | `L=200, D=128, 2L, 2H, drop=0.2` | **`0.2709 ± 0.0043`** | **`0.1446 ± 0.0028`** | **`0.2475 ± 0.0042`** | **`0.1336 ± 0.0029`** | `0.7898 ± 0.0053 ms/user` | `seed=123` (`sasrec_best.pt`) |

#### Per-Seed Held-Out Test Breakdown

| Model | Seed | Best Epoch | Val HR@10 | Val NDCG@10 | Test HR@10 | Test NDCG@10 | CPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRU4Rec | `42` | 100 | `0.2275` | `0.1182` | `0.2107` | `0.1091` | `0.2734 ms/user` |
| GRU4Rec | `123` | 100 | `0.2296` | `0.1178` | `0.2153` | `0.1137` | `0.2861 ms/user` |
| GRU4Rec | `2026` *(best val)* | 99 | `0.2376` | `0.1218` | `0.2181` | `0.1147` | `0.2750 ms/user` |
| SASRec | `42` | 53 | `0.2659` | `0.1414` | `0.2433` | `0.1320` | `0.7861 ms/user` |
| SASRec | `123` *(best val)* | 77 | `0.2732` | `0.1466` | `0.2517` | `0.1370` | `0.7959 ms/user` |
| SASRec | `2026` | 66 | `0.2735` | `0.1459` | `0.2474` | `0.1319` | `0.7874 ms/user` |

- **Statistical Significance**: Continuity-corrected McNemar's test comparing canonical `sasrec_best.pt` (`1,520` hits) vs. `gru4rec_best.pt` (`1,317` hits) across `6,038` users yields **`χ² = 38.82, p = 4.64e-10`**, showing a significant difference in paired hit outcomes for these two canonical checkpoints. This test is separate from the three-seed mean and standard deviation.

![Held-Out Test Model Comparison](experiments/figures/model_comparison.png)

![Training Loss and Validation NDCG@10 Curves](experiments/figures/training_curves.png)
*Note: In the training curves above, SASRec early-stopped at epochs `63` (seed `42`), `76` (seed `2026`), and `87` (seed `123`), so mean/std bands beyond epoch `63` average remaining active seeds while GRU4Rec ran the full 100-epoch budget.*

---

## 7. Stratified Error Analysis & Concrete Case Studies

Evaluated on canonical best checkpoints (`sasrec_best.pt` vs. `gru4rec_best.pt` vs. `popularity.json`, `6,038` held-out test users):

### Outcome Partition (`SASRec` vs. `GRU4Rec`)

| Outcome Category | Users | Share of Test Set | Interpretation |
|---|---:|---:|---|
| Both Hit (`SASRec ✓`, `GRU4Rec ✓`) | `893` | `14.79%` | Target appears in both top-10 lists |
| **SASRec Only Hit** (`SASRec ✓`, `GRU4Rec ✗`) | **`627`** | **`10.38%`** | Target appears only in the SASRec top-10 |
| GRU4Rec Only Hit (`SASRec ✗`, `GRU4Rec ✓`) | `424` | `7.02%` | Target appears only in the GRU4Rec top-10 |
| Both Miss (`SASRec ✗`, `GRU4Rec ✗`) | `4,094` | `67.80%` | Target appears in neither top-10 list |

### Stratified Performance Across User & Item Dimensions

| Stratification Dimension | Subgroup | Users (`n`) | Popularity HR@10 | GRU4Rec HR@10 | **SASRec HR@10** | SASRec vs. GRU4Rec |
|---|---|---:|---:|---:|---:|---:|
| **History Length** | Short (`< 50` train items) | `1,834` | `0.0398` | `0.2546` | **`0.3037`** | `+19.3%` |
| | Medium (`50–149` train items) | `2,132` | `0.0319` | `0.2167` | **`0.2542`** | `+17.3%` |
| | Long (`>= 150` train items) | `2,072` | `0.0347` | `0.1873` | **`0.2032`** | `+8.5%` |
| **Target Popularity** | Head (Top 10%, `>= 725` train) | `2,439` | `0.0873` | **`0.3670`** | `0.3579` *(NDCG `0.2031` > `0.2027`)* | `-2.5%` HR / `+0.2%` NDCG |
| | Mid (Next 30%, `185–724` train) | `2,533` | `0.0000` | `0.1469` | **`0.2065`** | **`+40.6%`** |
| | **Tail (Bottom 60%, `< 185` train)** | **`1,066`** | `0.0000` | `0.0469` | **`0.1163`** | **`2.48× (+148.0%)`** |
| **Genre Transition** | Consistent Genre (overlap w/ last 5) | `5,425` | `0.0354` | `0.2313` | **`0.2645`** | `+14.3%` |
| | **Genre Shift (0 overlap w/ last 5)** | **`613`** | `0.0343` | `0.1011` (`62/613`) | **`0.1387` (`85/613`)** | **`+37.1%`** |

![Held-Out Test Error Analysis Breakdown](experiments/figures/error_analysis.png)

### Interpretation and Case Studies

SASRec leads on mid-popularity targets (`+40.6%` HR@10), tail targets (`2.48×`), and genre shifts (`+37.1%`). GRU4Rec has slightly higher HR@10 on head targets (`0.3670` versus `0.3579`). These are descriptive differences; the experiment does not establish which attention weights, recurrent states, or popularity effects caused them.

Examples from `experiments/error_analysis.json`:

| User | Target | SASRec rank | GRU4Rec rank |
|---|---|---:|---:|
| 4126 | Young Guns II (1990) | 7 | 508 |
| 4168 | Mrs. Parker and the Vicious Circle (1994) | 5 | 304 |
| 4604 | Superman III (1983) | 193 | 1 |
| 1683 | Ghostbusters (1984) | 268 | 3 |

These are held-out test contexts, which include training history plus the validation item. Loading an existing user in the app uses only their training history, so the interactive ranking can differ.

---

## 8. CineNext AI Web Application

The current app has one Recommendations screen. Experiment charts are available in [`experiments/figures/`](experiments/figures/); there is no Evaluation, Overview, or About screen in the current app.

[`app/main.py`](app/main.py) loads CPU artifacts once through `st.cache_resource`, keeps history in session state, validates browser actions, and calls `recommend_movies()`. [`bridge.js`](app/frontend/bridge.js) transports component state and events; [`screen.js`](app/frontend/screen.js) connects the controls and renders responses. The HTML template is [`2_recommendations.html`](app/frontend/screens/2_recommendations.html), with styling in [`live.css`](app/frontend/live.css) and [Streamlit configuration](.streamlit/config.toml).

| Control | Behavior |
|---|---|
| Catalog search | Search movie titles or genres and add internal item IDs to an ordered history. |
| History editing | Add, remove, reorder, or clear items. Editing invalidates the previous results. |
| Presets | Load Sci-Fi Action, Drama/Romance, or an empty history. |
| Existing users | Load a MovieLens user's training split only. |
| Model selection | Choose SASRec, GRU4Rec, Popularity, or compare all three. |
| Generate | Request ten recommendations with all watched items excluded. |
| Empty history | Neural requests fall back to Popularity with an explanation. |

Scores are raw model outputs, not probabilities, and are not directly comparable across models. Displayed latency measures the backend recommendation call; it excludes browser messaging and rendering. The saved batched CPU benchmark is not an interactive-response guarantee.

For a manual check, load each preset, generate a three-model comparison, reorder a movie, and generate again. Confirm that watched movies are excluded, changed histories hide stale results, and the empty preset reports the Popularity fallback. Automated Python tests do not verify browser transport or responsive layout.

---

## 9. Verification and Testing

Run the complete suite from the repository root:

```powershell
py -3.12 -m pytest tests -q -p no:cacheprovider
```

The December 9, 2026 verification run collected **107 tests, all passing**.

The suite covers:

- Data validation, chronological splits, training-only vocabulary, and negative sampling.
- SASRec causal masking and finite gradients; GRU4Rec padding invariance; Popularity counts and tie-breaking.
- BCE masking, checkpoint serialization, ranking metrics, and CPU/CUDA parity where available.
- One-factor-at-a-time sweep settings and reuse of matching runs.
- Inference fallbacks, invalid IDs, full-history exclusion, and model ranking agreement.
- Python UI action validation, session isolation, event deduplication, and component registration.

CUDA checks can skip when no GPU is available. Browser JavaScript interactions and visual layout require a separate manual check; the Python app tests do not prove those behaviors.

---

## 10. Known Limitations & Future Work

### Honest Limitations

1. **Implicit Feedback Only**: Ratings (`1–5`) are binarized into chronological interaction events; explicit rating magnitude, timestamps intervals, and user demographics are not modeled.
2. **Cold-Start Items & Users**: Two MovieLens 1M test-only movies (`raw_movie_id ∈ {2226, 3280}`) never appear in training (`99.97%` test coverage), and completely empty user histories fall back to the non-personalized Popularity baseline.
3. **Training Budget & Loss Function**: GRU4Rec selected its best epochs at `99–100` under the 100-epoch cap, whereas SASRec selected its best epochs at `53`, `77`, and `66` and stopped after `63`, `87`, and `76` epochs for seeds `42`, `123`, and `2026`. A longer GRU4Rec training budget could change the comparison. Both neural models optimize 1-negative sampled BCE rather than multi-negative sampled softmax / InfoNCE.
4. **Unequal Parameter Counts**: Dimensions and tuning procedures are shared, but SASRec has more trainable parameters. The comparison does not isolate architecture from capacity.
5. **Context Window**: Neural models score only the most recent 200 items; 1,561 of 6,040 training histories exceed that length. Seen-item filtering still uses the full history.
6. **Offline Timing and Evaluation**: Reported latency is from the recorded batched CPU evaluation. It is hardware- and workload-dependent and excludes the browser interface.

### Future Directions

- **Time-Interval Aware Attention (TiSASRec)**: Incorporate real elapsed time gaps $\Delta t$ between consecutive movie interactions.
- **Side-Information Fusion**: Inject movie genres, release years, and cold-start content embeddings to handle unseen items and empty histories.
- **Contrastive / Multi-Negative Objectives**: Evaluate InfoNCE / full-softmax cross-entropy and compare unidirectional SASRec against bidirectional cloze-masked BERT4Rec under larger compute budgets.

---

## 11. Team 39 Responsibilities

The table records the stated responsibility allocation; it is not a measured authorship percentage.

| Student | Core Technical & Academic Responsibilities |
|---|---|
| **Hoàng Ngọc So** | Environment & CUDA verification; **SASRec** causal Transformer architecture & zero-leakage tests ([`src/models/sasrec.py`](src/models/sasrec.py), [`configs/sasrec.yaml`](configs/sasrec.yaml)); neural training pipeline, CUDA AMP & Single-GPU sweep orchestration ([`src/training/*`](src/training/), [`scripts/train.py`](scripts/train.py), [`scripts/run_experiments.py`](scripts/run_experiments.py)); **CPU inference engine** ([`src/inference/recommend_movies.py`](src/inference/recommend_movies.py)); end-to-end integration tests; live recommendation demonstration. |
| **Quách Tú Mỹ** | **MovieLens 1M** ingestion, chronological sorting & zero-leakage LOO pipeline ([`src/data/*`](src/data/), [`scripts/download_data.py`](scripts/download_data.py), [`scripts/prepare_data.py`](scripts/prepare_data.py)); **Popularity** & **GRU4Rec** baselines ([`src/models/popularity.py`](src/models/popularity.py), [`src/models/gru4rec.py`](src/models/gru4rec.py), [`configs/gru4rec.yaml`](configs/gru4rec.yaml)); full-catalog evaluator, error analysis & 300-DPI figures ([`src/evaluation/*`](src/evaluation/), [`scripts/evaluate.py`](scripts/evaluate.py)); **Google Stitch MCP** design system & **Streamlit app** ([`app/*`](app/)). |
| **Shared** | System architecture & interface contracts, code review, experimental interpretation, 18-page academic report ([`CineNext_AI_Team39_Report.docx`](docs/report/CineNext_AI_Team39_Report.docx)), 5-slide presentation ([`CineNext_AI_Team39_Presentation.pptx`](docs/presentation/CineNext_AI_Team39_Presentation.pptx)), and instructor demonstration. |

---

## 12. Academic References (IEEE Style)

1. W.-C. Kang and J. McAuley, "Self-Attentive Sequential Recommendation," in *Proc. IEEE Int. Conf. Data Mining (ICDM)*, Singapore, 2018, pp. 197–206.
2. B. Hidasi, A. Karatzoglou, L. Baltrunas, and D. Tikk, "Session-based Recommendations with Recurrent Neural Networks," in *Proc. Int. Conf. Learning Representations (ICLR)*, San Juan, Puerto Rico, 2016.
3. F. M. Harper and J. A. Konstan, "The MovieLens Datasets: History and Context," *ACM Trans. Interactive Intelligent Systems (TiiS)*, vol. 5, no. 4, pp. 1–19, Dec. 2015.
4. A. Vaswani et al., "Attention Is All You Need," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017, pp. 5998–6008.
5. F. Sun et al., "BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer," in *Proc. ACM Int. Conf. Information and Knowledge Management (CIKM)*, Beijing, China, 2019, pp. 1441–1450.
6. D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," in *Proc. Int. Conf. Learning Representations (ICLR)*, San Diego, CA, USA, 2015.
7. A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 32, 2019, pp. 8024–8035.
