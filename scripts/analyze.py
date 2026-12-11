"""Turn evaluation logs, training logs and probe data into tables and figures.

  python scripts/analyze.py            -> runs/figures/*.png, runs/figures/summary.csv, runs/figures/report.md
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "runs", "eval")
RESULTS = os.path.join(ROOT, "runs", "results")
FIG = os.path.join(ROOT, "runs", "figures")
os.makedirs(FIG, exist_ok=True)

NAMES = {
    "random": "Random policy",
    "teacher": "Privileged planner + ORCA",
    "rays": "PPO, ray-cast sensor",
    "pix": "PPO, pixels (from scratch)",
    "pixbc": "BC + PPO, pixels (4 frames)",
    "pix1bc": "BC + PPO, pixels (1 frame)",
    "pixcolorbc": "BC + PPO, pixels, color-coded",
}
ORDER = ["random", "pix", "pix1bc", "pixbc", "pixcolorbc", "rays", "teacher"]
COLORS = {"random": "#9AA3AF", "pix": "#E4572E", "pix1bc": "#F2A541", "pixbc": "#1A7F76",
          "pixcolorbc": "#5B5BD6", "rays": "#14213D", "teacher": "#7A5C3E"}


def config_of(tag):
    """'pixbc_s2_r4' -> 'pixbc' ; 'teacher_r4' -> 'teacher'."""
    return tag.split("_")[0]


def load_eval(pattern):
    files = glob.glob(os.path.join(EVAL, pattern))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["config"] = df["tag"].map(config_of)
    df["seed"] = df["tag"].map(lambda t: (re.search(r"_s(\d+)", t) or [None, "0"])[1])
    df["success"] = (df["outcome"] == "goal").astype(float)
    df["collision"] = (df["outcome"] == "collision").astype(float)
    df["timeout"] = (df["outcome"] == "timeout").astype(float)
    df["time_to_goal"] = np.where(df["success"] > 0, df["steps"] * 0.1, np.nan)
    return df


def per_seed_then_mean(df, keys):
    metrics = ["success", "collision", "timeout", "spl", "time_to_goal", "min_sep", "wall_hits"]
    seed_level = df.groupby(keys + ["seed"])[metrics].mean().reset_index()
    agg = seed_level.groupby(keys)[metrics].agg(["mean", "std"]).reset_index()
    counts = df.groupby(keys).size().rename("episodes").reset_index()
    seeds = seed_level.groupby(keys).size().rename("seeds").reset_index()
    agg.columns = ["_".join(c).rstrip("_") for c in agg.columns]
    return agg.merge(counts, on=keys).merge(seeds, on=keys)


def fmt(m, s, pct=True, n=None):
    """mean ± std over seeds; for single-run baselines (no std) a binomial 95% interval half-width (± x, CI)."""
    if np.isnan(m):
        return "n/a"
    if pct and np.isnan(s) and n:
        return f"{100 * m:.1f}% (± {100 * 1.96 * np.sqrt(m * (1 - m) / n):.1f} CI)"
    if pct:
        return f"{100 * m:.1f}%" + ("" if np.isnan(s) else f" ± {100 * s:.1f}")
    return f"{m:.2f}" + ("" if np.isnan(s) else f" ± {s:.2f}")


def main_table(lines):
    df = load_eval("main_*.csv")
    if df.empty:
        return
    t = per_seed_then_mean(df, ["config"])
    t["order"] = t["config"].map(lambda c: ORDER.index(c) if c in ORDER else 99)
    t = t.sort_values("order")
    t.to_csv(os.path.join(FIG, "summary_main.csv"), index=False)
    lines.append("## Main comparison (4 moving robots, 20x20 m, held-out layouts)\n")
    lines.append("| Controller | Success | Collision | Timeout | SPL | Time to goal (s, successes only) | Seeds | Episodes |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        lines.append(f"| {NAMES.get(r.config, r.config)} | {fmt(r.success_mean, r.success_std, n=r.episodes)} | "
                     f"{fmt(r.collision_mean, r.collision_std, n=r.episodes)} | {fmt(r.timeout_mean, r.timeout_std, n=r.episodes)} | "
                     f"{fmt(r.spl_mean, r.spl_std, False)} | {fmt(r.time_to_goal_mean, r.time_to_goal_std, False)} | "
                     f"{r.seeds} | {r.episodes} |")
    lines.append("")

    # bar chart
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, m, title in zip(axes, ["success", "collision", "spl"], ["Success rate", "Collision rate", "SPL"]):
        ax.bar([NAMES.get(c, c).replace(", ", ",\n") for c in t.config], t[m + "_mean"],
               yerr=t[m + "_std"].fillna(0), color=[COLORS.get(c, "#888") for c in t.config], capsize=3)
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", labelrotation=60, labelsize=7)
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "main_comparison.png"), dpi=160)
    plt.close()

    # who the agents collide with: collisions per 100 episodes, split by the personality of the robot hit
    hits = df[df.collision > 0].groupby(["config", "hit_type"]).size().unstack(fill_value=0)
    if not hits.empty:
        eps = df.groupby("config").size()
        rate = hits.div(eps[hits.index], axis=0) * 100
        rate.to_csv(os.path.join(FIG, "collisions_by_type.csv"))
        lines.append("### Collisions per 100 episodes, by personality of the robot hit\n")
        lines.append(rate.round(1).to_markdown())
        lines.append("")
        cfgs = [c for c in ORDER if c in rate.index and c != "random"]
        types = [t for t in ["Polite", "Oblivious", "Blocker"] if t in rate.columns]
        tcol = {"Polite": "#3366FF", "Oblivious": "#FF8C1A", "Blocker": "#D81BBF"}
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        w = 0.8 / max(1, len(types))
        for k, t in enumerate(types):
            ax.bar(np.arange(len(cfgs)) + k * w - 0.4 + w / 2, [rate.loc[c, t] for c in cfgs], w, label=t, color=tcol[t])
        ax.set_xticks(np.arange(len(cfgs)))
        ax.set_xticklabels([NAMES.get(c, c).replace(", ", ",\n") for c in cfgs], fontsize=8)
        ax.set_ylabel("collisions per 100 episodes")
        ax.set_title("Which personality does each agent collide with?")
        ax.legend(title="robot hit", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, "personality.png"), dpi=160)
        plt.close()


def density_table(lines):
    df = load_eval("density_*.csv")
    if df.empty:
        return
    t = per_seed_then_mean(df, ["config", "num_robots"])
    t.to_csv(os.path.join(FIG, "summary_density.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for c in [c for c in ORDER if c in set(t.config)]:
        s = t[t.config == c].sort_values("num_robots")
        for ax, m in zip(axes, ["success", "collision"]):
            ax.errorbar(s.num_robots, s[m + "_mean"], yerr=s[m + "_std"].fillna(0), marker="o",
                        label=NAMES.get(c, c), color=COLORS.get(c), capsize=3)
    for ax, title in zip(axes, ["Success rate vs number of robots", "Collision rate vs number of robots"]):
        ax.set_title(title); ax.set_xlabel("other robots"); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "density_sweep.png"), dpi=160)
    plt.close()
    lines.append("## Density sweep (success rate)\n")
    piv = t.pivot(index="config", columns="num_robots", values="success_mean")
    lines.append((100 * piv).round(1).to_markdown())
    lines.append("")


def learning_curves(lines):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception as e:  # pragma: no cover
        lines.append(f"(learning curves skipped: {e})")
        return
    curves = {}
    for run_dir in sorted(glob.glob(os.path.join(RESULTS, "*_s*"))):
        run = os.path.basename(run_dir)
        cfg = config_of(run.replace("pix_bc", "pixbc").replace("pix1_bc", "pix1bc").replace("pixcolor_bc", "pixcolorbc"))
        ev = glob.glob(os.path.join(run_dir, "WarehouseNav", "events.out.tfevents.*"))
        if not ev:
            continue
        acc = EventAccumulator(os.path.dirname(ev[0]), size_guidance={"scalars": 0})
        acc.Reload()
        tags = acc.Tags()["scalars"]
        for tag in ["Nav/Success", "Environment/Cumulative Reward"]:
            if tag in tags:
                s = acc.Scalars(tag)
                # drop isolated one-point spikes (the summary written at a crash/resume, not real learning)
                vals = [x.value for x in s]
                keep = [i for i in range(len(s)) if not (0 < i < len(s) - 1 and abs(vals[i] - vals[i - 1]) > 0.25
                        and abs(vals[i] - vals[i + 1]) > 0.25 and tag == "Nav/Success")]
                s = [s[i] for i in keep]
                curves.setdefault(tag, {}).setdefault(cfg, []).append((np.array([x.step for x in s]), np.array([x.value for x in s])))
    if not curves:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, tag, title in zip(axes, ["Nav/Success", "Environment/Cumulative Reward"], ["Training success rate", "Mean episode reward"]):
        for cfg, runs in curves.get(tag, {}).items():
            n = min(len(r[0]) for r in runs)
            steps = runs[0][0][:n]
            vals = np.stack([r[1][:n] for r in runs])
            m, s = vals.mean(0), vals.std(0)
            ax.plot(steps, m, label=f"{NAMES.get(cfg, cfg)} (n={len(runs)})", color=COLORS.get(cfg))
            ax.fill_between(steps, m - s, m + s, alpha=0.15, color=COLORS.get(cfg))
        ax.set_title(title); ax.set_xlabel("environment steps"); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "learning_curves.png"), dpi=160)
    plt.close()


def probe(lines):
    """Linear probe: can personality / relative velocity of the nearest robot (when it is in view) be read
    from the policy's last hidden layer? Cross-validated by EPISODE (GroupKFold) so that consecutive steps of
    the same encounter never appear in both train and test folds. Control: the same classifier on the robot's
    true relative position and velocity only (geometry), which tells how much is predictable without
    any learned representation."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rows = []
    for f in sorted(glob.glob(os.path.join(EVAL, "probe_*.npz"))):
        name = os.path.basename(f)[6:-4]
        d = np.load(f)
        if "groups" not in d.files:
            continue
        X, L, G = d["features"], d["labels"], d["groups"]
        vis = (L[:, 0] > 0) & (L[:, 1] > 0)
        X, L, G = X[vis], L[vis], G[vis]
        if len(X) < 300 or len(np.unique(G)) < 10:
            continue
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(X))[:8000]
        X, L, G = X[idx], L[idx], G[idx]
        y_type = np.argmax(L[:, 2:5], axis=1)
        geo = L[:, 5:9]
        cv = GroupKFold(n_splits=5)
        clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
        acc = cross_val_score(clf(), X, y_type, cv=cv, groups=G).mean()
        acc_geo = cross_val_score(clf(), geo, y_type, cv=cv, groups=G).mean()
        chance = np.bincount(y_type).max() / len(y_type)
        r2 = cross_val_score(make_pipeline(StandardScaler(), Ridge(alpha=10.0)), X, L[:, 7:9], cv=cv, groups=G, scoring="r2").mean()
        rows.append({"model": name, "samples": len(X), "episodes": len(np.unique(G)), "type_acc": acc,
                     "geometry_acc": acc_geo, "chance": chance, "velocity_r2": r2})
    if not rows:
        return
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(FIG, "probe.csv"), index=False)
    lines.append("## Linear probe on policy features (nearest robot, when it is in view; 5-fold CV grouped by episode)\n")
    lines.append("| Model features | Samples | Episodes | Personality from features | From true geometry only | Majority class | Relative-velocity R² |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        lines.append(f"| {r.model} | {r.samples} | {r.episodes} | {100 * r.type_acc:.1f}% | {100 * r.geometry_acc:.1f}% | {100 * r.chance:.1f}% | {r.velocity_r2:.2f} |")
    lines.append("")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(t))
    axes[0].bar(x - 0.2, t.type_acc, 0.4, color="#1A7F76", label="from policy features")
    axes[0].bar(x + 0.2, t.geometry_acc, 0.4, color="#9AA3AF", label="from true position + velocity")
    axes[0].scatter(x, t.chance, color="black", marker="_", s=500, label="majority class", zorder=3)
    axes[0].set_title("Personality of the nearest robot: probe accuracy"); axes[0].set_ylim(0, 1); axes[0].legend(fontsize=7)
    axes[1].bar(x, t.velocity_r2.clip(lower=0), color="#14213D")
    axes[1].set_title("Relative velocity decodable from features (R²)"); axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(t.model, rotation=30, fontsize=8); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "probe.png"), dpi=160)
    plt.close()


def main():
    lines = ["# Results\n"]
    main_table(lines)
    density_table(lines)
    learning_curves(lines)
    probe(lines)
    with open(os.path.join(FIG, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
