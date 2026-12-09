# Project: CineNext AI — Team 39
# File: tests/test_environment.py
# Responsible Student: Hoàng Ngọc So
# Purpose: Verify Phase 1 Python, PyTorch, CUDA, and repository sanity

import importlib
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent

PHASE_1_FILES = (
    "docs/PROJECT_PLAN.md",
    "docs/ARCHITECTURE.md",
    ".gitignore",
    "requirements.txt",
    "README.md",
    "src/__init__.py",
    "tests/test_environment.py",
)


def test_python_version() -> None:
    """Verify Python interpreter meets the minimum 3.11 requirement."""
    assert sys.version_info >= (3, 11), (
        f"Python >= 3.11 required (use `py -3.12` locally), got {sys.version}"
    )


@pytest.mark.parametrize(
    "module_name",
    ["torch", "numpy", "pandas", "yaml", "streamlit", "matplotlib"],
)
def test_core_imports(module_name: str) -> None:
    """Verify required Phase 1 core libraries are importable."""
    module = importlib.import_module(module_name)
    assert module is not None


def test_pytorch_cpu_tensor_op() -> None:
    """Verify basic PyTorch matrix multiplication works on CPU."""
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cpu")
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device="cpu")
    result = a @ b
    expected = torch.tensor([[19.0, 22.0], [43.0, 50.0]], device="cpu")
    assert result.device.type == "cpu"
    assert result.shape == (2, 2)
    assert torch.allclose(result, expected)


def test_pytorch_cuda_tensor_op() -> None:
    """Verify PyTorch tensor op executes on CUDA when a GPU is available."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available on this machine")
    device = torch.device("cuda:0")
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=device)
    result = a @ b
    assert result.device.type == "cuda"
    assert result.shape == (2, 2)
    assert torch.allclose(result.cpu(), torch.tensor([[19.0, 22.0], [43.0, 50.0]]))


def test_phase1_files_exist() -> None:
    """Verify all Phase 1 shared documentation and scaffold files exist."""
    missing = [rel_path for rel_path in PHASE_1_FILES if not (REPO_ROOT / rel_path).is_file()]
    assert not missing, f"Missing expected Phase 1 files: {missing}"


def test_no_raw_dat_files_in_repo_root() -> None:
    """Verify restricted raw MovieLens .dat files are not placed in the repository root."""
    root_dat_files = [
        path.name
        for path in REPO_ROOT.iterdir()
        if path.is_file() and path.suffix.lower() == ".dat"
    ]
    assert not root_dat_files, f"Found unexpected .dat files in repo root: {root_dat_files}"
