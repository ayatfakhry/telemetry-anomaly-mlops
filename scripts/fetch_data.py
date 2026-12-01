"""Download the SMAP/MSL benchmark into ./data (parquet mirror of the original release).

The original archive at the authors' S3 bucket is no longer publicly readable, so this uses
the parquet mirror on the Hugging Face Hub and the label file from the authors' repository.
Checksums are written to data/SHA256SUMS so a rerun can be verified.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HF = "https://huggingface.co/datasets/mumubai1021/telemanom"
LABELS = "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"


def get(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    urllib.request.urlretrieve(url, dest)


def main(out: str = "data") -> None:
    out_dir = Path(out)
    get(LABELS, out_dir / "labeled_anomalies.csv")
    import csv

    with open(out_dir / "labeled_anomalies.csv") as f:
        chans = list(dict.fromkeys(r["chan_id"] for r in csv.DictReader(f)))
    jobs = []
    for split in ("train", "test"):
        for c in chans:
            jobs.append((f"{HF}/resolve/main/data/{split}/{c}.parquet", out_dir / split / f"{c}.parquet"))
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: get(*j), jobs))
    sums = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            sums[str(p.relative_to(out_dir))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (out_dir / "SHA256SUMS").write_text(json.dumps(sums, indent=1))
    print(f"{len(chans)} channels, {len(sums)} files in {out_dir}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
