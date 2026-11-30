#!/usr/bin/env python3
"""CPU-only RSI training figures (PNG/SVG/PDF) from 20-cycle metrics.json files.

Usage: python scripts/plot_rsi_training.py
No GPU, W&B or retraining required. Exports figures and source CSV.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path


def load_run(root: Path, label: str, cycles: int) -> list[dict]:
    state_file = root / "run_state.json"
    if not state_file.is_file():
        raise FileNotFoundError(f"Missing {state_file}")
    state = json.loads(state_file.read_text())
    if state.get("completed_cycles", 0) < cycles:
        raise ValueError(f"{label}: only {state.get('completed_cycles')} of {cycles} cycles complete")
    all_rows = []
    for cycle in range(1, cycles + 1):
        path = root / f"cycle_{cycle:02d}" / "metrics.json"
        if not path.is_file():
            raise FileNotFoundError(f"{label}: missing {path}")
        metrics = json.loads(path.read_text())
        if metrics.get("cycle") != cycle:
            raise ValueError(f"{path}: unexpected cycle number")
        updates = metrics.get("updates", [])
        rollouts = metrics.get("rollouts", [])
        for phase in ("judge", "solver"):
            selected = [x for x in updates if x.get("phase") == phase]
            if not selected:
                raise ValueError(f"{path}: missing {phase} updates")
            rewards = [x.get("mean_reward") for x in selected]
            if any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in rewards):
                raise ValueError(f"{path}: invalid mean rewards for {phase}")
            groups = sum(int(x.get("groups", 0)) for x in selected)
            varied = sum(int(x.get("varied_groups", 0)) for x in selected)
            if varied > groups:
                raise ValueError(f"{path}: varied groups exceed groups")
            all_rows.append({
                "condition": label,
                "cycle": cycle,
                "phase": phase,
                "questions": len(selected),
                "mean_train_reward": sum(rewards) / len(rewards),
                "parameter_updates": sum(bool(x.get("parameters_changed")) for x in selected),
                "groups": groups,
                "varied_groups": varied,
                "variation_fraction": varied / groups if groups else 0,
                "historical_solver_groups": sum(
                    r.get("solver_partner_kind") == "historical"
                    for r in rollouts if r.get("phase") == "judge"
                ) if phase == "judge" else 0,
                "judge_groups": sum(r.get("phase") == "judge" for r in rollouts)
                if phase == "judge" else 0,
                "available_historical_checkpoints": len(metrics.get("partner_archive", []))
                if phase == "judge" else 0,
            })
    return all_rows


def summarize(rows: list[dict], cycles: int) -> dict:
    result = {"cycles": cycles, "conditions": {}}
    for condition in ("Standard", "Partner"):
        subset = [r for r in rows if r["condition"] == condition]
        phases = {}
        for phase in ("judge", "solver"):
            rs = [r for r in subset if r["phase"] == phase]
            phases[phase] = {
                "update_attempts": sum(r["questions"] for r in rs),
                "successful_parameter_updates": sum(r["parameter_updates"] for r in rs),
                "groups": sum(r["groups"] for r in rs),
                "groups_with_reward_variation": sum(r["varied_groups"] for r in rs),
                "mean_cycle_train_reward": sum(r["mean_train_reward"] for r in rs) / len(rs),
            }
        judge_rows = [r for r in subset if r["phase"] == "judge"]
        historical = sum(r["historical_solver_groups"] for r in judge_rows)
        eligible = sum(
            r["judge_groups"] for r in judge_rows
            if r["available_historical_checkpoints"] > 0
        )
        result["conditions"][condition] = {
            "phases": phases,
            "historical_solver_groups": historical,
            "history_eligible_judge_groups": eligible,
            "observed_historical_fraction": historical / eligible if eligible else None,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standard", type=Path, default=Path("results/magrpo_standard_full_v1"))
    parser.add_argument("--partner", type=Path, default=Path("results/magrpo_partner_full_v1"))
    parser.add_argument("--outdir", type=Path, default=Path("results/figures_training"))
    parser.add_argument("--cycles", type=int, default=20)
    args = parser.parse_args()
    if args.cycles <= 0:
        parser.error("--cycles must be positive")

    rows = load_run(args.standard, "Standard", args.cycles)
    rows += load_run(args.partner, "Partner", args.cycles)
    args.outdir.mkdir(parents=True, exist_ok=True)
    with (args.outdir / "training_by_cycle.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, args.cycles)
    (args.outdir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 240,
        "font.size": 11,
        "axes.titlesize": 15,
        "axes.labelsize": 11,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })
    names = ("Standard", "Partner")
    colors = {name: plt.rcParams["axes.prop_cycle"].by_key()["color"][i]
              for i, name in enumerate(names)}
    x = list(range(1, args.cycles + 1))

    def selected(name, phase):
        return sorted(
            (r for r in rows if r["condition"] == name and r["phase"] == phase),
            key=lambda r: r["cycle"],
        )

    def save(fig, ax, filename, note, cycle_axis=True):
        if cycle_axis:
            ax.set_xlim(0.5, args.cycles + 0.5)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=11))
        ax.grid(axis="y", alpha=0.24)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.text(0.11, 0.018, note, fontsize=8, color="0.43")
        fig.subplots_adjust(bottom=0.22, top=0.84, left=0.11, right=0.96)
        for extension in ("png", "svg", "pdf"):
            fig.savefig(args.outdir / f"{filename}.{extension}", bbox_inches="tight")
        plt.close(fig)

    # Two separately-scaled train-reward charts; reward is NOT test accuracy.
    for phase in ("judge", "solver"):
        fig, ax = plt.subplots(figsize=(10, 5.2))
        for name in names:
            ys = [r["mean_train_reward"] for r in selected(name, phase)]
            ax.plot(x, ys, marker="o", markersize=4, linewidth=1.9,
                    label=name, color=colors[name])
        ax.set_title(f"{phase.title()} training reward across {args.cycles} cycles",
                     loc="left", pad=18)
        ax.set_xlabel("Training cycle")
        ax.set_ylabel("Mean reward per question group")
        ax.axhline(0, lw=0.8, alpha=0.4, color="0.45")
        ax.legend(frameon=False, ncol=2, loc="upper right")
        save(fig, ax, f"01_{phase}_training_reward",
             "Source: on-policy training rollouts; not held-out test accuracy. "
             "Means averaged over question groups.")

    # Verified LoRA changes for each agent, split by cycle.
    for phase in ("judge", "solver"):
        fig, ax = plt.subplots(figsize=(10, 5.2))
        width = 0.38
        for i, name in enumerate(names):
            ys = [r["parameter_updates"] for r in selected(name, phase)]
            xs = [n + (i - 0.5) * width for n in x]
            ax.bar(xs, ys, width, label=name, color=colors[name], alpha=0.87)
        ax.set_title(f"{phase.title()} verified LoRA updates by cycle",
                     loc="left", pad=18)
        ax.set_xlabel("Training cycle")
        ax.set_ylabel("Questions with parameter changes")
        ax.set_ylim(0, max(4.5, ax.get_ylim()[1]))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.legend(frameon=False, ncol=2, loc="upper right")
        save(fig, ax, f"02_{phase}_parameter_updates",
             "Each bar counts question-level LoRA updates verified by weight fingerprints; "
             "at most 4 per cycle.")

    # Historical partners are sampled only during Judge training.
    fig, ax = plt.subplots(figsize=(10, 5.2))
    partner = selected("Partner", "judge")
    hist = [r["historical_solver_groups"] for r in partner]
    ax.bar(x, hist, width=0.7, color=colors["Partner"], alpha=0.87)
    expected = [1 if r["available_historical_checkpoints"] else 0 for r in partner]
    ax.plot(x, expected, "--", linewidth=1.2, color="0.4",
            label="Expected per cycle (25% of 4 groups)")
    ax.set_title("Historical Solver usage during Judge training", loc="left", pad=18)
    ax.set_xlabel("Training cycle")
    ax.set_ylabel("Groups using historical Solver")
    ax.set_ylim(0, max(4.5, ax.get_ylim()[1]))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.legend(frameon=False, loc="upper right")
    his = summary["conditions"]["Partner"]
    save(fig, ax, "03_historical_partner_usage",
         f"Observed {his['historical_solver_groups']} of "
         f"{his['history_eligible_judge_groups']} eligible Judge groups. "
         "25% is a sampling probability, not an exact quota.")

    # Compact slide-friendly summary.
    fig, ax = plt.subplots(figsize=(8.7, 5.4))
    width = 0.28
    for i, name in enumerate(names):
        ys = [
            summary["conditions"][name]["phases"][phase]["successful_parameter_updates"]
            for phase in ("judge", "solver")
        ]
        xs = [n + (i - 0.5) * width for n in range(2)]
        bars = ax.bar(xs, ys, width, label=name, color=colors[name], alpha=0.9)
        ax.bar_label(bars, padding=4, fontsize=12)
    ax.set_xticks(range(2), ("Judge", "Solver"))
    ax.set_title("Training produced actual LoRA updates", loc="left", pad=18)
    ax.set_ylabel("Verified parameter-update events")
    ax.set_ylim(0, max(32, ax.get_ylim()[1] * 1.08))
    ax.legend(frameon=False)
    save(fig, ax, "04_verified_updates_summary",
         "Both arms: 20 cycles, 80 question-level update attempts per agent.",
         cycle_axis=False)

    print("Exported figures:", args.outdir)
    for name in names:
        record = summary["conditions"][name]
        print(f"{name}: judge={record['phases']['judge']['successful_parameter_updates']} "
              f"solver={record['phases']['solver']['successful_parameter_updates']} "
              f"historical={record['historical_solver_groups']}")
    print("6 figures x PNG/SVG/PDF + training_by_cycle.csv + training_summary.json")


if __name__ == "__main__":
    main()
