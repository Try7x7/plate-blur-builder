"""Download model weights defined in weights.lock and verify SHA256."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK_FILE = ROOT / "weights.lock"
WEIGHTS_DIR = ROOT / "weights"


def sha256_file(path: Path) -> str:
    """Compute hex SHA256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    """Download a URL to dest atomically via a temporary .part file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "plate-blur-builder/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify weights from weights.lock")
    parser.add_argument(
        "--update-lock",
        action="store_true",
        help="Populate empty sha256 fields in weights.lock after downloading.",
    )
    args = parser.parse_args()

    lock_data = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    lock_updated = False

    for entry in lock_data["weights"]:
        name = entry["name"]
        url = entry["url"]
        expected = (entry.get("sha256") or "").lower().strip()
        dest = WEIGHTS_DIR / name

        if dest.exists() and expected:
            actual = sha256_file(dest)
            if actual == expected:
                print(f"[ok] {name} (cached, sha256={actual})")
                continue
            print(f"[warn] {name} hash mismatch (got {actual}, expected {expected}), re-downloading")

        if not dest.exists():
            download_file(url, dest)

        actual = sha256_file(dest)
        if not expected:
            if not args.update_lock:
                print(
                    f"[error] {name} has empty sha256 in weights.lock (computed: {actual}). "
                    "Run with --update-lock or pin the hash in weights.lock.",
                    file=sys.stderr,
                )
                return 1
            entry["sha256"] = actual
            lock_updated = True
            print(f"[lock] {name} sha256={actual}")
        elif actual != expected:
            print(
                f"[error] {name} SHA256 mismatch! expected={expected}, actual={actual}",
                file=sys.stderr,
            )
            return 1
        else:
            print(f"[ok] {name} (verified, sha256={actual})")

    if lock_updated:
        LOCK_FILE.write_text(json.dumps(lock_data, indent=2) + "\n", encoding="utf-8")
        print(f"[lock] Updated {LOCK_FILE}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
