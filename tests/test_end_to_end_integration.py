# Project: CineNext AI — Team 39
# File: tests/test_end_to_end_integration.py
# Responsible Student: Hoàng Ngọc So
# Purpose: End-to-end integration, checkpoint parity, edge-case matrix, and hygiene tests

import ast
from collections.abc import Iterator
import json
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader
import yaml

from src.data.build_sequences import build_sequences
from src.data.compute_dataset_stats import compute_dataset_stats
from src.data.load_movielens import load_movielens
from src.data.pad_sequence import pad_sequence
from src.data.sample_negatives import sample_negatives
from src.data.split_leave_one_out import split_leave_one_out
from src.evaluation.evaluate_model import evaluate_model
from src.inference.recommend_movies import load_inference_artifacts, recommend_movies
from src.models.gru4rec import GRU4Rec
from src.models.popularity import PopularityRecommender
from src.models.sasrec import SASRec
from src.training.compute_bce_loss import compute_bce_loss
from src.training.load_checkpoint import load_checkpoint
from src.training.save_checkpoint import save_checkpoint
from src.training.sequence_dataset import SequenceDataset
from src.training.set_seed import set_seed
from src.training.train_epoch import train_epoch

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
CONFIGS_DIR = REPO_ROOT / "configs"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"

_IMPORT_TO_PYPI = {
    "yaml": "pyyaml",
    "docx": "python-docx",
    "pptx": "python-pptx",
}


@pytest.fixture
def temp_dir() -> Iterator[Path]:
    """Create and clean up a temporary directory without shared basetemp permissions."""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def _require_real_artifacts() -> None:
    """Skip real-checkpoint tests only if local processed data or canonical checkpoints are absent."""
    if not (DATA_PROCESSED / "splits.json").is_file() or not (CHECKPOINTS_DIR / "sasrec_best.pt").is_file():
        pytest.skip("Real processed MovieLens data or canonical checkpoints not found locally.")


def _collect_non_optional_imports(tree: ast.AST) -> set[str]:
    """Collect top-level imported module names excluding guarded `except ImportError` fallbacks."""
    guarded_node_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            handles_import_error = any(
                handler.type is None
                or (isinstance(handler.type, ast.Name) and handler.type.id in {"ImportError", "ModuleNotFoundError"})
                for handler in node.handlers
            )
            if handles_import_error:
                for body_stmt in node.body:
                    for sub in ast.walk(body_stmt):
                        guarded_node_ids.add(id(sub))

    modules: set[str] = set()
    for node in ast.walk(tree):
        if id(node) in guarded_node_ids:
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def test_full_synthetic_data_to_recommendation_pipeline(temp_dir: Path) -> None:
    """Run synthetic ratings.dat -> split -> train all 3 models -> eval -> CPU inference."""
    raw_dir = temp_dir / "raw"
    proc_dir = temp_dir / "processed"
    ckpt_dir = temp_dir / "checkpoints"
    raw_dir.mkdir()
    proc_dir.mkdir()
    ckpt_dir.mkdir()

    # 6 eligible users (>= 5 ratings each), 1 duplicate rating, 1 short user (< 3 ratings).
    ratings_lines = [
        "1::10::5::100", "1::20::4::200", "1::30::5::300", "1::40::4::400", "1::50::5::500",
        "1::10::3::999",  # duplicate kept at t=100
        "2::20::5::100", "2::30::4::200", "2::40::5::300", "2::60::4::400", "2::70::5::500",
        "3::30::5::100", "3::40::4::200", "3::50::5::300", "3::80::4::400", "3::90::5::500",
        "4::10::5::100", "4::60::4::200", "4::70::5::300", "4::80::4::400", "4::100::5::500",
        "5::50::5::100", "5::100::4::150", "5::70::4::200", "5::80::5::300", "5::90::4::400", "5::10::5::500",
        "6::60::5::100", "6::80::4::200", "6::90::5::300", "6::100::4::400", "6::20::5::500",
        "7::10::5::100", "7::20::4::200",  # filtered out (< 3 interactions)
    ]
    movies_lines = [f"{mid}::Movie {mid}::Action|Drama" for mid in range(10, 101, 10)]
    (raw_dir / "ratings.dat").write_text("\n".join(ratings_lines) + "\n", encoding="latin-1")
    (raw_dir / "movies.dat").write_text("\n".join(movies_lines) + "\n", encoding="latin-1")

    ratings_df, movies_df, raw_count = load_movielens(raw_dir)
    raw_seqs = build_sequences(ratings_df, min_interactions=3)
    assert len(raw_seqs) == 6
    splits, item_mapping, _ = split_leave_one_out(raw_seqs)
    stats = compute_dataset_stats(raw_count, len(ratings_df), splits, item_mapping, movies_df)
    assert stats["num_users"] == 6
    assert stats["duplicates_removed"] == 1

    num_items = int(item_mapping["num_items"])
    movie_lookup = {int(r.movie_id): (str(r.title), str(r.genres)) for r in movies_df.itertuples(index=False)}
    movies_table = pd.DataFrame(
        [
            {
                "item_id": iid,
                "raw_movie_id": int(item_mapping["id_to_raw"][str(iid)]),
                "title": movie_lookup[int(item_mapping["id_to_raw"][str(iid)])][0],
                "genres": movie_lookup[int(item_mapping["id_to_raw"][str(iid)])][1],
            }
            for iid in range(1, num_items + 1)
        ]
    )
    (proc_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    (proc_dir / "item_mapping.json").write_text(json.dumps(item_mapping), encoding="utf-8")
    movies_table.to_csv(proc_dir / "movies.csv", index=False, encoding="utf-8")

    train_seqs = {uid: entry["train"] for uid, entry in splits.items()}
    pop = PopularityRecommender().fit(train_seqs, num_items=num_items)
    pop.save(ckpt_dir / "popularity.json")

    set_seed(42)
    dataset = SequenceDataset(
        train_sequences=train_seqs,
        num_items=num_items,
        max_seq_len=6,
        pad_fn=pad_sequence,
        sample_neg_fn=sample_negatives,
        seed=42,
    )
    loader = DataLoader(dataset, batch_size=3, shuffle=True)

    gru_cfg = {"max_seq_len": 6, "embedding_dim": 8, "hidden_dim": 8, "num_layers": 1, "dropout": 0.1}
    gru = GRU4Rec(num_items=num_items, **gru_cfg)
    gru_opt = torch.optim.Adam(gru.parameters(), lr=0.02)
    for ep in range(2):
        dataset.set_epoch(ep)
        train_epoch(gru, loader, gru_opt, compute_bce_loss, device="cpu")
    save_checkpoint(ckpt_dir / "gru4rec_best.pt", "gru4rec", gru, gru_cfg, num_items, 42, 2, 0.5, 0.5)

    sas_cfg = {"max_seq_len": 6, "embedding_dim": 8, "hidden_dim": 8, "num_heads": 2, "num_layers": 2, "dropout": 0.1}
    sas = SASRec(num_items=num_items, **sas_cfg)
    sas_opt = torch.optim.Adam(sas.parameters(), lr=0.02)
    for ep in range(2):
        dataset.set_epoch(ep)
        train_epoch(sas, loader, sas_opt, compute_bce_loss, device="cpu")
    save_checkpoint(ckpt_dir / "sasrec_best.pt", "sasrec", sas, sas_cfg, num_items, 42, 2, 0.5, 0.5)

    artifacts = load_inference_artifacts(data_dir=proc_dir, checkpoint_dir=ckpt_dir, device="cpu")
    for model_name in ("popularity", "gru4rec", "sasrec"):
        model_obj = artifacts["models"][model_name]
        for split_name in ("val", "test"):
            metrics = evaluate_model(model_obj, splits, num_items, split_name, max_seq_len=6, device="cpu")
            assert metrics["eligible_users"] == 6
            assert 0.0 <= metrics["hr10"] <= 1.0
            assert 0.0 <= metrics["ndcg10"] <= 1.0

        history = [1, 2]
        rec_out = recommend_movies(history, model_name, artifacts, top_k=5)
        rec_ids = [r["item_id"] for r in rec_out["recommendations"]]
        assert len(rec_ids) == 5
        assert 0 not in rec_ids
        assert not (set(history) & set(rec_ids))


def test_all_final_and_canonical_checkpoints_load_on_cpu() -> None:
    """Verify all 6 final multi-seed checkpoints, canonical best checkpoints, and popularity load on CPU."""
    _require_real_artifacts()

    sas_yaml = yaml.safe_load((CONFIGS_DIR / "sasrec.yaml").read_text(encoding="utf-8"))
    gru_yaml = yaml.safe_load((CONFIGS_DIR / "gru4rec.yaml").read_text(encoding="utf-8"))

    pop = PopularityRecommender.load(CHECKPOINTS_DIR / "popularity.json")
    assert pop.num_items == 3704 and pop.pad_id == 0
    pop_scores = pop.predict_scores()
    assert pop_scores.shape == (3705,) and pop_scores[0] == float("-inf")

    expected_checkpoints = [
        ("gru4rec", gru_yaml, CHECKPOINTS_DIR / "gru4rec_final_seed42.pt", 42),
        ("gru4rec", gru_yaml, CHECKPOINTS_DIR / "gru4rec_final_seed123.pt", 123),
        ("gru4rec", gru_yaml, CHECKPOINTS_DIR / "gru4rec_final_seed2026.pt", 2026),
        ("gru4rec", gru_yaml, CHECKPOINTS_DIR / "gru4rec_best.pt", None),
        ("sasrec", sas_yaml, CHECKPOINTS_DIR / "sasrec_final_seed42.pt", 42),
        ("sasrec", sas_yaml, CHECKPOINTS_DIR / "sasrec_final_seed123.pt", 123),
        ("sasrec", sas_yaml, CHECKPOINTS_DIR / "sasrec_final_seed2026.pt", 2026),
        ("sasrec", sas_yaml, CHECKPOINTS_DIR / "sasrec_best.pt", None),
    ]

    for model_name, ref_yaml, ckpt_path, expected_seed in expected_checkpoints:
        ckpt = load_checkpoint(ckpt_path, map_location="cpu")
        assert ckpt["model_name"] == model_name
        assert ckpt["num_items"] == 3704
        assert ckpt["pad_id"] == 0
        assert ckpt["best_epoch"] >= 1
        if expected_seed is not None:
            assert ckpt["seed"] == expected_seed
        else:
            assert ckpt["seed"] in {42, 123, 2026}

        cfg = ckpt["config"]
        assert cfg["max_seq_len"] == ref_yaml["max_seq_len"] == 200
        assert cfg["embedding_dim"] == ref_yaml["embedding_dim"] == 128
        assert cfg["hidden_dim"] == ref_yaml["hidden_dim"] == 128
        assert cfg["dropout"] == pytest.approx(ref_yaml["dropout"]) == pytest.approx(0.2)
        assert cfg["num_layers"] == ref_yaml["num_layers"]

        state = ckpt["model_state_dict"]
        for tensor in state.values():
            assert tensor.device.type == "cpu"
        assert torch.all(state["item_emb.weight"][0] == 0.0)

        if model_name == "gru4rec":
            model = GRU4Rec(
                num_items=3704,
                max_seq_len=cfg["max_seq_len"],
                embedding_dim=cfg["embedding_dim"],
                hidden_dim=cfg["hidden_dim"],
                num_layers=cfg["num_layers"],
                dropout=cfg["dropout"],
                pad_id=0,
            )
        else:
            assert cfg["num_heads"] == ref_yaml["num_heads"] == 2
            model = SASRec(
                num_items=3704,
                max_seq_len=cfg["max_seq_len"],
                embedding_dim=cfg["embedding_dim"],
                hidden_dim=cfg["hidden_dim"],
                num_heads=cfg["num_heads"],
                num_layers=cfg["num_layers"],
                dropout=cfg["dropout"],
                pad_id=0,
            )
        model.load_state_dict(state)


def test_cpu_vs_gpu_inference_parity() -> None:
    """Verify CPU and CUDA predict_all logits and Top-10 rankings match on canonical checkpoints."""
    _require_real_artifacts()
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available for CPU vs. GPU inference parity check.")

    seqs = [
        pad_sequence([1, 20, 50], 200, 0),
        pad_sequence(list(range(10, 35)), 200, 0),
        pad_sequence(list(range(100, 280)), 200, 0),
    ]
    cpu_input = torch.tensor(seqs, dtype=torch.long, device="cpu")
    gpu_input = cpu_input.to("cuda:0")

    for model_name, ckpt_name in (("gru4rec", "gru4rec_best.pt"), ("sasrec", "sasrec_best.pt")):
        ckpt = load_checkpoint(CHECKPOINTS_DIR / ckpt_name, map_location="cpu")
        cfg = ckpt["config"]
        common = dict(
            num_items=int(ckpt["num_items"]),
            max_seq_len=int(cfg["max_seq_len"]),
            embedding_dim=int(cfg["embedding_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg["num_layers"]),
            dropout=float(cfg["dropout"]),
            pad_id=int(ckpt["pad_id"]),
        )
        cls = GRU4Rec if model_name == "gru4rec" else SASRec
        extra = {} if model_name == "gru4rec" else {"num_heads": int(cfg["num_heads"])}

        cpu_model = cls(**common, **extra)
        cpu_model.load_state_dict(ckpt["model_state_dict"])
        cpu_model.eval()

        gpu_model = cls(**common, **extra)
        gpu_model.load_state_dict(ckpt["model_state_dict"])
        gpu_model.to("cuda:0").eval()

        with torch.no_grad():
            cpu_logits = cpu_model.predict_all(cpu_input)
            gpu_logits = gpu_model.predict_all(gpu_input).cpu()

        assert torch.all(cpu_logits[:, 0] == float("-inf"))
        assert torch.all(gpu_logits[:, 0] == float("-inf"))
        # SASRec matches within 1e-4; cuDNN's 180-step fused GRU kernel differs by ~1.6e-3 in fp32.
        atol = 1e-4 if model_name == "sasrec" else 5e-3
        assert torch.allclose(cpu_logits[:, 1:], gpu_logits[:, 1:], atol=atol)

        item_ids = np.arange(cpu_logits.shape[1], dtype=np.int64)
        for row_idx in range(len(seqs)):
            cpu_scores = cpu_logits[row_idx].numpy().astype(np.float64)
            gpu_scores = gpu_logits[row_idx].numpy().astype(np.float64)
            cpu_top10 = np.lexsort((item_ids, -cpu_scores))[:10].tolist()
            gpu_top10 = np.lexsort((item_ids, -gpu_scores))[:10].tolist()
            assert cpu_top10 == gpu_top10


def test_real_edge_case_matrix_across_all_models() -> None:
    """Verify recommend_movies edge cases across SASRec, GRU4Rec, and Popularity on real artifacts."""
    _require_real_artifacts()
    artifacts = load_inference_artifacts(
        data_dir=DATA_PROCESSED,
        checkpoint_dir=CHECKPOINTS_DIR,
        device="cpu",
    )

    long_history = list(range(1, 251))
    empty_pop = recommend_movies([], "popularity", artifacts, top_k=10)
    assert not empty_pop["fallback_used"]
    assert len(empty_pop["recommendations"]) == 10
    empty_pop_ids = [r["item_id"] for r in empty_pop["recommendations"]]

    for model_name in ("sasrec", "gru4rec", "popularity"):
        # (a) Empty history []
        res_empty = recommend_movies([], model_name, artifacts, top_k=10)
        assert res_empty["model_used"] == "popularity"
        assert res_empty["fallback_used"] is (model_name != "popularity")
        assert [r["item_id"] for r in res_empty["recommendations"]] == empty_pop_ids

        # (b) 1-item history [254]
        res_one = recommend_movies([254], model_name, artifacts, top_k=10)
        assert res_one["model_used"] == model_name
        assert not res_one["fallback_used"]
        rec_one_ids = [r["item_id"] for r in res_one["recommendations"]]
        assert len(rec_one_ids) == 10 and 254 not in rec_one_ids and 0 not in rec_one_ids

        # (c) Short 3-item history
        short_hist = [1, 254, 1024]
        res_short = recommend_movies(short_hist, model_name, artifacts, top_k=10)
        assert not res_short["fallback_used"]
        rec_short_ids = [r["item_id"] for r in res_short["recommendations"]]
        assert len(rec_short_ids) == 10 and not (set(short_hist) & set(rec_short_ids))

        # (d) Long 250-item history: truncates scoring window to 200, excludes ALL 250 seen items
        res_long = recommend_movies(long_history, model_name, artifacts, top_k=10)
        assert not res_long["fallback_used"]
        assert res_long["valid_history_count"] == 250
        if model_name != "popularity":
            assert res_long["truncated_to"] == 200
        rec_long_ids = [r["item_id"] for r in res_long["recommendations"]]
        assert len(rec_long_ids) == 10 and not (set(long_history) & set(rec_long_ids))

        # (e) Mixed unknown/invalid IDs [-1, 0, 999999, 254]
        res_mixed = recommend_movies([-1, 0, 999999, 254], model_name, artifacts, top_k=10)
        assert res_mixed["ignored_ids"] == [-1, 0, 999999]
        assert res_mixed["valid_history_count"] == 1
        assert not res_mixed["fallback_used"]
        assert 254 not in [r["item_id"] for r in res_mixed["recommendations"]]

        # (f) All-invalid IDs [0, -5, 999999]
        res_invalid = recommend_movies([0, -5, 999999], model_name, artifacts, top_k=10)
        assert res_invalid["ignored_ids"] == [0, -5, 999999]
        assert res_invalid["valid_history_count"] == 0
        assert res_invalid["model_used"] == "popularity"
        assert res_invalid["fallback_used"] is (model_name != "popularity")
        assert [r["item_id"] for r in res_invalid["recommendations"]] == empty_pop_ids


def test_dependency_and_path_hygiene_audit() -> None:
    """Verify third-party imports match requirements.txt, no utils/helpers files, and clean JSON paths."""
    req_lines = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    declared_pkgs: set[str] = set()
    for line in req_lines:
        clean = line.split("#", 1)[0].strip()
        if clean:
            pkg = re.split(r"[<>=!~\[\s]", clean, maxsplit=1)[0].lower()
            declared_pkgs.add(pkg)

    imported_third_party: set[str] = set()
    for folder in ("src", "scripts", "app"):
        for py_path in (REPO_ROOT / folder).rglob("*.py"):
            tree = ast.parse(py_path.read_text(encoding="utf-8"))
            mods = _collect_non_optional_imports(tree)
            for mod in mods:
                if mod in sys.stdlib_module_names or mod in {"src", "scripts", "app"}:
                    continue
                imported_third_party.add(_IMPORT_TO_PYPI.get(mod.lower(), mod.lower()))

    undeclared = imported_third_party - declared_pkgs
    assert not undeclared, f"Imports missing from requirements.txt: {sorted(undeclared)}"

    forbidden_names = {"utils.py", "helpers.py"}
    catch_alls = [
        p.relative_to(REPO_ROOT).as_posix()
        for p in REPO_ROOT.rglob("*.py")
        if p.name in forbidden_names and ".venv" not in p.parts
    ]
    assert not catch_alls, f"Forbidden catch-all files found: {catch_alls}"

    for json_path in sorted(EXPERIMENTS_DIR.glob("*.json")):
        raw_text = json_path.read_text(encoding="utf-8").lower()
        assert "c:\\users" not in raw_text and "c:\\\\users" not in raw_text and "c:/users" not in raw_text, (
            f"Absolute host user path found in {json_path.name}"
        )
