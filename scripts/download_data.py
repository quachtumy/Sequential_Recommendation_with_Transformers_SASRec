# Project: CineNext AI — Team 39
# File: scripts/download_data.py
# Responsible Student: Quách Tú Mỹ
# Purpose: Download and extract the official MovieLens 1M dataset locally

import argparse
import shutil
import ssl
import urllib.request
import zipfile
from pathlib import Path

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_ssl_context() -> ssl.SSLContext:
    """Create a verified SSL context, using certifi CA bundle when available."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _is_extracted(output_dir: Path) -> bool:
    """Return True if ml-1m ratings.dat and movies.dat already exist and are non-empty."""
    ml1m_dir = output_dir / "ml-1m"
    ratings_file = ml1m_dir / "ratings.dat"
    movies_file = ml1m_dir / "movies.dat"
    return (
        ratings_file.is_file()
        and ratings_file.stat().st_size > 0
        and movies_file.is_file()
        and movies_file.stat().st_size > 0
    )


def download_movielens(output_dir: Path) -> Path:
    """Download and extract MovieLens 1M into output_dir/ml-1m idempotently."""
    ml1m_dir = output_dir / "ml-1m"
    if _is_extracted(output_dir):
        print(f"MovieLens 1M already extracted at {ml1m_dir}; skipping download.")
        return ml1m_dir

    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "ml-1m.zip"
    tmp_zip_path = output_dir / "ml-1m.zip.tmp"

    if not (zip_path.is_file() and zipfile.is_zipfile(zip_path)):
        print(f"Downloading MovieLens 1M from {ML1M_URL} -> {zip_path} ...")
        req = urllib.request.Request(ML1M_URL, headers={"User-Agent": "Mozilla/5.0"})
        ssl_context = _build_ssl_context()
        try:
            with (
                urllib.request.urlopen(req, context=ssl_context, timeout=120) as response,
                open(tmp_zip_path, "wb") as out_f,
            ):
                shutil.copyfileobj(response, out_f)
            tmp_zip_path.replace(zip_path)
        finally:
            if tmp_zip_path.exists():
                tmp_zip_path.unlink()
    else:
        print(f"Using existing archive at {zip_path}.")

    print(f"Extracting {zip_path} -> {output_dir} ...")
    resolved_root = output_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            target_path = (resolved_root / member).resolve()
            if not target_path.is_relative_to(resolved_root):
                raise ValueError(f"Unsafe zip member path: {member}")
        zf.extractall(output_dir)

    if not _is_extracted(output_dir):
        raise FileNotFoundError(
            f"Extraction finished, but ratings.dat or movies.dat missing under {ml1m_dir}"
        )

    print(f"MovieLens 1M ready at {ml1m_dir}.")
    return ml1m_dir


def main() -> None:
    """Parse CLI arguments and download MovieLens 1M."""
    parser = argparse.ArgumentParser(description="Download and extract MovieLens 1M dataset.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "raw",
        help="Directory where ml-1m.zip and ml-1m/ will be stored (default: data/raw).",
    )
    args = parser.parse_args()
    download_movielens(args.output_dir)


if __name__ == "__main__":
    main()
