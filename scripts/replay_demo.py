"""Stream a test channel through a running API in 250-sample steps and print new alarms.

    telwatch serve &
    python scripts/replay_demo.py --channel P-1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from telwatch.data import load_channel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="P-1")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--data", default="data")
    ap.add_argument("--step", type=int, default=250)
    ap.add_argument("--window", type=int, default=2500)
    ap.add_argument("--max-steps", type=int, default=0, help="0 means the whole channel")
    a = ap.parse_args()
    ch = load_channel(a.channel, Path(a.data))
    seen: list[tuple[int, int]] = []
    print(f"channel {a.channel}: labelled anomalies {ch.anomalies}")
    with httpx.Client(base_url=a.url, timeout=30) as http:
        steps = 0
        for end in range(a.window, len(ch.test_values) + 1, a.step):
            lo = end - a.window
            r = http.post("/v1/detect", json={
                "channel": a.channel,
                "values": ch.test_values[lo:end].tolist(),
                "commands": ch.test_cmds[lo:end].tolist(),
            })
            r.raise_for_status()
            body = r.json()
            for an in body["anomalies"]:
                span = (lo + an["start"], lo + an["end"])
                if any(span[0] <= e and s <= span[1] for s, e in seen):
                    continue
                seen.append(span)
                flag = " (low confidence: input drift)" if an["low_confidence"] else ""
                print(f"t={end:6d}  alarm at samples {lo + an['start']}-{lo + an['end']}  peak {an['peak']:.3f}{flag}")
            steps += 1
            if a.max_steps and steps >= a.max_steps:
                break
    print(f"{len(seen)} distinct alarms")


if __name__ == "__main__":
    main()
