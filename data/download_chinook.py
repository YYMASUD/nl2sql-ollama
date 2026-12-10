"""Download the Chinook sample SQLite database used by the examples and eval."""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

SQLITE_HEADER = b"SQLite format 3\x00"

# Pinned to the last tag with the classic 2009-2013 invoice data. Newer master
# builds shift the sample dates to the current years, which would make the
# bundled 2013 examples and evaluation questions meaningless.
CHINOOK_TAG = "v1.4.4"
SOURCES = (
    f"https://raw.githubusercontent.com/lerocha/chinook-database/{CHINOOK_TAG}/"
    "ChinookDatabase/DataSources/Chinook_Sqlite.sqlite",
    f"https://github.com/lerocha/chinook-database/raw/{CHINOOK_TAG}/"
    "ChinookDatabase/DataSources/Chinook_Sqlite.sqlite",
)


def is_valid_sqlite(path: Path) -> bool:
    """Return ``True`` when the file starts with the SQLite magic header."""
    try:
        with path.open("rb") as handle:
            return handle.read(16) == SQLITE_HEADER
    except OSError:
        return False


def download_chinook(destination: Path, *, force: bool = False) -> Path:
    """Download Chinook to ``destination`` unless a valid copy already exists."""
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force and is_valid_sqlite(destination):
        print(f"Chinook already present at {destination}")
        return destination

    last_error: Exception | None = None
    for url in SOURCES:
        print(f"Downloading {url}")
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "nl2sql-ollama/1.0"})
            with (
                urllib.request.urlopen(request, timeout=60) as response,
                tempfile.NamedTemporaryFile(
                    delete=False, suffix=".db", dir=destination.parent
                ) as handle,
            ):
                shutil.copyfileobj(response, handle)
                temp_path = Path(handle.name)
            if not is_valid_sqlite(temp_path):
                temp_path.unlink(missing_ok=True)
                raise ValueError("Downloaded file is not a SQLite database")
            temp_path.replace(destination)
            print(f"Saved {destination} ({destination.stat().st_size / 1024:.0f} KB)")
            return destination
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            last_error = exc
            print(f"  failed: {exc}", file=sys.stderr)

    raise SystemExit(f"Could not download Chinook: {last_error}")


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Download the Chinook SQLite sample DB")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "chinook.db",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if present")
    args = parser.parse_args()
    download_chinook(args.output, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
