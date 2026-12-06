"""Plots + summary tables for the IMDb experiments (DPO family and GRPO).

    python -m experiments.imdb_dpo.plot \
        --runs outputs/imdb_dpo/runs --grpo_runs outputs/imdb_grpo/runs \
        --out results/imdb_dpo --grpo_out results/imdb_grpo
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rlft.common.utils import read_jsonl

# Categorical hues in fixed order (blue, orange, aqua), at most 3 per scatter plot.
# Each method keeps its colour in every figure; the paper's two baselines are reference
# points, drawn in neutral grey and told apart by marker shape.
METHODS = {  # method: (label, color, marker)
    "dpo": ("DPO", "#257de0", "o"),
    "ipo": ("IPO", "#f47230", "o"),
    "grpo": ("GRPO", "#00b894", "o"),
    "drgrpo": ("Dr. GRPO", "#00b894", "^"),
    "preferred_ft": ("Preferred-FT", "#8a8a8a", "s"),
    "unlikelihood": ("Unlikelihood", "#8a8a8a", "^"),
}
SWEEP_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # per-run lines (adjacent pairs validated)
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#5c5c5c"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def method_of(cfg):
    if "loss_type" in cfg:
        return cfg["loss_type"]
    return "drgrpo" if cfg.get("scale_rewards") == "none" else "grpo"


def load_runs(root):
    runs = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.exists(os.path.join(d, "metrics.jsonl")):
            continue
        rows = read_jsonl(os.path.join(d, "metrics.jsonl"))
        cfg = json.load(open(os.path.join(d, "config.json")))
        runs.append({"name": os.path.basename(d), "dir": d, "cfg": cfg, "method": method_of(cfg),
                     "done": os.path.exists(os.path.join(d, "DONE")),
                     "eval": [r for r in rows if "eval_reward" in r],
                     "train": [r for r in rows if "loss" in r]})
    return runs


def hp(run):
    c, m = run["cfg"], run["method"]
    if m == "unlikelihood":
        return f"α={c['alpha']:g}"
    if m == "preferred_ft":
        return "—"
    if m in ("grpo", "drgrpo"):
        return f"β_KL={c['kl_coef']:g}"
    return f"β={c['beta']:g}"


def frontier(runs, methods, out, title):
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=160)
    style(ax)
    for method in methods:
        label, color, marker = METHODS[method]
        first = True
        for run in [r for r in runs if r["method"] == method]:
            pts = [p for p in run["eval"] if p["step"] > 0]
            if not pts:
                continue
            xs, ys = [p["eval_kl"] for p in pts], [p["eval_reward"] for p in pts]
            ax.plot(xs, ys, color=color, linewidth=0.8, alpha=0.35, zorder=2)
            ax.scatter(xs, ys, s=24, marker=marker, color=color, edgecolors="white", linewidths=0.6,
                       zorder=3, label=label if first else None)
            first = False
    sft = [r["eval_reward"] for run in runs for r in run["eval"] if r["step"] == 0]
    if sft:
        ax.scatter([0], [sum(sft) / len(sft)], s=60, marker="D", color=NEUTRAL, edgecolors="white",
                   linewidths=1, zorder=4, label="SFT (π_ref)")
    ax.set_xlabel("KL(π ‖ π_ref), sequence-level, nats", color=TEXT, fontsize=10)
    ax.set_ylabel("Mean reward, p(positive)", color=TEXT, fontsize=10)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def sweep_curves(runs, methods, panels, out, title, xlabel="training step"):
    sel = [r for r in runs if r["method"] in methods]
    sel.sort(key=lambda r: (methods.index(r["method"]), r["cfg"].get("beta", 0), r["cfg"].get("kl_coef", 0)))
    if not sel:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 3.8), dpi=160)
    for ax, (kind, key, ptitle) in zip(axes, panels):
        style(ax)
        for i, run in enumerate(sel):
            rows = [r for r in run[kind] if key in r]
            xs, ys = [r["step"] for r in rows], [r[key] for r in rows]
            if kind == "train":  # trailing mean over 5 logged points: per-step stats are noisy
                ys = [sum(ys[max(0, j - 4): j + 1]) / len(ys[max(0, j - 4): j + 1]) for j in range(len(ys))]
            name = hp(run) if len({r["method"] for r in sel}) == 1 else f"{METHODS[run['method']][0]} {hp(run)}"
            ax.plot(xs, ys, color=SWEEP_COLORS[i % len(SWEEP_COLORS)], linewidth=2, label=name)
        ax.set_title(ptitle, color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False, fontsize=9, labelcolor=TEXT)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)


def summary(runs, out):
    lines = ["| run | method | hyper-param | final reward | final KL | eval steps | status |",
             "|---|---|---|---|---|---|---|"]
    sft = [r["eval_reward"] for run in runs for r in run["eval"] if r["step"] == 0]
    if sft:
        lines.append(f"| sft | SFT (π_ref) | — | {sum(sft)/len(sft):.3f} | 0.00 | — | — |")
    order = list(METHODS)
    key = lambda r: (order.index(r["method"]), r["cfg"].get("beta", 0), r["cfg"].get("alpha", 0),
                     r["cfg"].get("kl_coef", 0))
    for run in sorted(runs, key=key):
        if not run["eval"]:
            continue
        last = run["eval"][-1]
        lines.append(f"| {run['name']} | {METHODS[run['method']][0]} | {hp(run)} | "
                     f"{last['eval_reward']:.3f} | {last['eval_kl']:.2f} | {last['step']} | "
                     f"{'done' if run['done'] else 'running/failed'} |")
    text = "\n".join(lines)
    open(out, "w").write(text + "\n")
    print(text)


def samples(runs, run_name, out, k=6):
    run = next((r for r in runs if r["name"] == run_name), None)
    if run is None:
        return
    rows = read_jsonl(os.path.join(run["dir"], "eval_samples.jsonl"))
    first, last = rows[0], rows[-1]
    lines = [f"Samples on the same held-out prompts: SFT (step 0) vs `{run_name}` (step {last['step']}).",
             "Temperature-1 samples, not cherry-picked (first prompts of the eval set).", "",
             f"| SFT (π_ref) | {run_name} |", "|---|---|"]
    clean = lambda t: t.replace("|", "\\|").replace("\n", " ")
    for a, b in list(zip(first["texts"], last["texts"]))[:k]:
        lines.append(f"| {clean(a)} | {clean(b)} |")
    open(out, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/imdb_dpo/runs")
    ap.add_argument("--out", default="results/imdb_dpo")
    ap.add_argument("--grpo_runs", default="outputs/imdb_grpo/runs")
    ap.add_argument("--grpo_out", default="results/imdb_grpo")
    ap.add_argument("--sample_run", default="dpo_beta0.1")
    ap.add_argument("--grpo_sample_run", default="grpo_kl0.04")
    args = ap.parse_args()

    # offline preference optimisation (DPO family)
    runs = load_runs(args.runs)
    os.makedirs(args.out, exist_ok=True)
    frontier(runs, ["dpo", "ipo", "preferred_ft", "unlikelihood"], os.path.join(args.out, "reward_vs_kl.png"),
             "IMDb positive-sentiment generation: reward vs. KL")
    eval_train = [("eval", "eval_reward", "Eval reward, p(positive)"),
                  ("eval", "eval_kl", "Eval KL(π ‖ π_ref), nats"),
                  ("train", "reward_acc", "Train implicit-reward accuracy")]
    sweep_curves(runs, ["dpo"], eval_train, os.path.join(args.out, "dpo_training_curves.png"), "DPO")
    sweep_curves(runs, ["ipo"], eval_train, os.path.join(args.out, "ipo_training_curves.png"), "IPO")
    summary(runs, os.path.join(args.out, "summary.md"))
    samples(runs, args.sample_run, os.path.join(args.out, "samples.md"))

    # online RL (GRPO) vs offline DPO, on the same evaluation
    grpo = load_runs(args.grpo_runs) if os.path.isdir(args.grpo_runs) else []
    if grpo:
        os.makedirs(args.grpo_out, exist_ok=True)
        frontier([r for r in runs if r["method"] == "dpo"] + grpo, ["dpo", "grpo", "drgrpo"],
                 os.path.join(args.grpo_out, "reward_vs_kl_dpo_vs_grpo.png"),
                 "Offline DPO vs. online GRPO: reward vs. KL")
        sweep_curves(grpo, ["grpo", "drgrpo"],
                     [("eval", "eval_reward", "Eval reward, p(positive)"),
                      ("eval", "eval_kl", "Eval KL(π ‖ π_ref), nats"),
                      ("train", "entropy", "Policy entropy, nats/token"),
                      ("train", "frac_groups_std_lt_0.01", "Groups with reward std < 0.01")],
                     os.path.join(args.grpo_out, "grpo_training_curves.png"), "GRPO", xlabel="iteration")
        summary(grpo, os.path.join(args.grpo_out, "summary.md"))
        samples(grpo, args.grpo_sample_run, os.path.join(args.grpo_out, "samples.md"))


if __name__ == "__main__":
    main()
