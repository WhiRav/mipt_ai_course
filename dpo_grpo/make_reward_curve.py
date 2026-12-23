#!/usr/bin/env python3
"""Plot the GRPO reward curve from results/train_grpo.json -> reward_curve.png."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    with open("results/train_grpo.json") as f:
        result = json.load(f)
    hist = [h for h in result["log_history"] if "step" in h and ("reward" in h or "rewards/reward_accuracy/mean" in h)]
    steps = [h["step"] for h in hist]
    acc = [h.get("rewards/reward_accuracy/mean") for h in hist]
    fmt = [h.get("rewards/reward_format/mean") for h in hist]
    total = [h.get("reward") for h in hist]
    # format reward is 0.1 per parsable answer -> convert to share
    fmt_share = [x / 0.1 * 100 if x is not None else None for x in fmt]

    def smooth(y, w=5):
        out = []
        for i in range(len(y)):
            lo = max(0, i - w // 2)
            hi = min(len(y), i + w // 2 + 1)
            vals = [v for v in y[lo:hi] if v is not None]
            out.append(sum(vals) / len(vals))
        return out

    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(steps, acc, label="accuracy reward (is_correct)", color="tab:blue", alpha=0.35, marker="o", ms=2)
    ax1.plot(steps, smooth(acc), label="accuracy reward (5-point rolling mean)", color="tab:blue", lw=2)
    ax1.plot(steps, smooth(total), label="total reward, smoothed", color="tab:green", ls=":", alpha=0.8)
    ax1.set_xlabel("GRPO optimizer step (2 prompts x 4 generations per step)")
    ax1.set_ylabel("reward")
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(steps, smooth(fmt_share), label="share with parsable '#### <number>' (%, smoothed)", color="tab:orange", linestyle="--")
    ax2.set_ylabel("format share, %")
    ax2.set_ylim(0, 105)
    lines = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax1.legend(lines, labels, loc="lower right", fontsize=8)
    ax1.set_title("GRPO reward by training step (Qwen3.5-0.8B, LoRA, 250 steps = 2000 generations)")
    fig.tight_layout()
    fig.savefig("reward_curve.png", dpi=140)
    print(f"saved reward_curve.png with {len(steps)} points, steps {steps[0]}..{steps[-1]}")

    import csv
    with open("reward_history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "reward_accuracy", "reward_format", "format_share", "reward_total"])
        for s, a, fm, fs, t in zip(steps, acc, fmt, fmt_share, total):
            w.writerow([s, a, fm, fs, t])


if __name__ == "__main__":
    main()
