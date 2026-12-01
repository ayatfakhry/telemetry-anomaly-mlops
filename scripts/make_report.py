"""Build reports/results.md and the figures from the registry and the saved test reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telwatch import registry
from telwatch.data import load_channel
from telwatch.monitor import replay
from telwatch.pipeline import Bundle
from telwatch.thresholding import detect

DATA, OUT = Path("data"), Path("reports")
INK, BLUE, ORANGE, GREY = "#1f2937", "#2563eb", "#ea580c", "#9ca3af"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def table(rows):
    head = "| v | detector | gate | val F0.5 (injected) | val alarm rate | test P | test R | test F1 | point-adj. F1 | point F1 |"
    sep = "|" + "---|" * 10
    lines = [head, sep]
    for r in rows:
        star = " (champion)" if r["champion"] else ""
        lines.append(
            f"| {r['version']} | {r['detector']}{star} | {r['gate']} | {r['val_injected_f05']:.3f} | "
            f"{r['val_alarm_rate']:.4f} | {r['test_event_precision']:.2f} | {r['test_event_recall']:.2f} | "
            f"{r['test_event_f1']:.3f} | {r['test_point_adjusted_f1']:.3f} | {r['test_point_f1']:.3f} |"
        )
    return "\n".join(lines)


def fig_comparison(rows):
    names = [r["detector"] for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    w = 0.2
    for i, (key, label, col) in enumerate([
        ("test_event_precision", "event precision", BLUE),
        ("test_event_recall", "event recall", ORANGE),
        ("test_event_f1", "event F1", INK),
        ("test_point_adjusted_f1", "point-adjusted F1", GREY),
    ]):
        ax.bar(x + (i - 1.5) * w, [r[key] for r in rows], w, label=label, color=col)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.set_title("Labelled test split, 81 channels, 104 anomaly sequences")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "detector_comparison.png", dpi=160)
    plt.close(fig)


def fig_channel(bundle, report, cid):
    ch = load_channel(cid, DATA)
    scores = bundle.models[cid].score(ch.test_values, ch.test_cmds)
    smooth, thr, runs = detect(scores, bundle.threshold)
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    axes[0].plot(ch.test_values, color=INK, lw=0.7)
    axes[0].set_ylabel("telemetry")
    axes[1].plot(smooth, color=BLUE, lw=0.8, label="smoothed forecast error")
    axes[1].plot(np.where(np.isfinite(thr), thr, np.nan), color=ORANGE, lw=0.9, label="dynamic threshold")
    for a, b in ch.anomalies:
        for ax in axes:
            ax.axvspan(a, b, color="#dc2626", alpha=0.18, lw=0)
    for a, b in runs:
        axes[1].axvspan(a, b, ymin=0, ymax=0.08, color=BLUE, alpha=0.9, lw=0)
    axes[1].set_ylabel("error")
    axes[1].set_xlabel("test sample")
    axes[1].legend(fontsize=8, frameon=False, loc="upper right")
    c = report["channels"][cid]
    fig.suptitle(f"{cid} ({ch.spacecraft}): red = labelled anomaly, blue bar = detected run "
                 f"(TP {c['tp']}, FP {c['fp']}, FN {c['fn']})", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"example_{cid}.png", dpi=160)
    plt.close(fig)


def fig_drift(bundle):
    worst = (0.0, None, None)
    for cid in bundle.models:
        ch = load_channel(cid, DATA)
        rows = replay(bundle, cid, ch.test_values, ch.test_cmds, 500)
        m = max((r["psi"] for r in rows), default=0)
        if m > worst[0]:
            worst = (m, cid, rows)
    _, cid, rows = worst
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.plot([r["start"] for r in rows], [r["psi"] for r in rows], marker="o", color=BLUE, ms=3)
    ax.axhline(0.10, color=GREY, ls="--", lw=0.8)
    ax.axhline(0.25, color=ORANGE, ls="--", lw=0.8)
    ax.text(0, 0.255, "alarm 0.25", color=ORANGE, fontsize=8)
    ax.text(0, 0.105, "warn 0.10", color=GREY, fontsize=8)
    ax.set_xlabel("test sample (start of 500-sample window)")
    ax.set_ylabel("PSI vs training")
    ax.set_title(f"Input drift on the channel with the largest shift ({cid})")
    fig.tight_layout()
    fig.savefig(OUT / "drift_example.png", dpi=160)
    plt.close(fig)
    n_alarm = 0
    n_win = 0
    for c in bundle.models:
        ch = load_channel(c, DATA)
        for r in replay(bundle, c, ch.test_values, ch.test_cmds, 500):
            n_win += 1
            n_alarm += r["status"] == "alarm"
    return cid, round(worst[0], 2), n_alarm, n_win


def main():
    rows = [r for r in registry.list_versions() if "test_event_f1" in r]
    champ = next(r for r in rows if r["champion"])
    bundle = Bundle.load("models/champion/bundle.joblib")
    report = json.loads(next(OUT.glob(f"test_v{champ['version']}_*.json")).read_text())
    fig_comparison(rows)
    # an example with a detected anomaly and few false alarms
    cands = [(c, v) for c, v in report["channels"].items() if v["tp"] >= 1 and v["fp"] == 0 and v["fn"] == 0]
    cid = min(cands, key=lambda kv: -kv[1]["true"])[0]
    fig_channel(bundle, report, cid)
    hard = max(report["channels"].items(), key=lambda kv: kv[1]["fp"])[0]
    fig_channel(bundle, report, hard)
    d_cid, d_psi, d_alarm, d_win = fig_drift(bundle)
    sc = report["by_spacecraft"]
    text = f"""# Results

Generated by `scripts/make_report.py` from the MLflow registry and `reports/test_v*.json`.

Event-level scoring on the labelled test split of NASA SMAP and MSL (81 channels). A labelled
sequence counts as found if any detected run overlaps it; a detected run that overlaps no labelled
sequence is a false positive.

{table(rows)}

Validation columns come from the held-out last 20% of the nominal training data with synthetic
faults injected. Test columns are reporting only and played no part in the promotion gate.

Champion: v{champ['version']} ({champ['detector']}). By spacecraft: SMAP F1 {sc['SMAP']['f1']}
(P {sc['SMAP']['precision']}, R {sc['SMAP']['recall']}), MSL F1 {sc['MSL']['f1']}
(P {sc['MSL']['precision']}, R {sc['MSL']['recall']}).

Input drift monitoring, champion, 500-sample windows: {d_alarm} of {d_win} test windows reach the PSI
alarm level (0.25); the largest shift is on {d_cid} (PSI {d_psi}).

![comparison](detector_comparison.png)
An easy channel and the channel with the most false positives, both shown on purpose:

![example](example_{cid}.png)
![hard example](example_{hard}.png)
![drift](drift_example.png)
"""
    (OUT / "results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
