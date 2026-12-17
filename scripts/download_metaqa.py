#!/usr/bin/env python
"""Download the MetaQA dataset components needed by this project.

Source mirror: https://github.com/fil2405/multi-hop-kgqa-pra (original MetaQA files)
Original distribution: https://github.com/yuyuz/MetaQA (Google Drive link)

Downloads kb.txt, README/LICENSE, and the vanilla 1/2/3-hop QA splits.
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_URL = (
    "https://raw.githubusercontent.com/fil2405/multi-hop-kgqa-pra/main/src/dataset_raw_KG"
)

FILES = ["kb.txt", "README.txt", "LICENSE.txt"]
for _hop in (1, 2, 3):
    for _split in ("train", "dev", "test"):
        FILES.append(f"{_hop}-hop/vanilla/qa_{_split}.txt")


def _download(url: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[skip] {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[get ] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "metaqa-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r       {dest.name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB", end="")
        print()
    tmp.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "metaqa"))
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for rel in FILES:
        url = args.base_url.rstrip("/") + "/" + rel
        dest = data_dir / rel
        for attempt in range(1, 4):
            try:
                _download(url, dest, force=args.force)
                break
            except Exception as exc:  # noqa: BLE001
                print(f"\n[retry {attempt}/3] {rel}: {exc}")
                if attempt == 3:
                    raise SystemExit(f"Failed to download {url}: {exc}")
    print(f"\nDone. MetaQA files are in: {data_dir}")


if __name__ == "__main__":
    main()
