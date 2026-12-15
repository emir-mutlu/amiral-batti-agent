"""Produce an English report from verified game rows, without loading any agents."""
from __future__ import annotations

import csv
import math
from inspect import signature
import statistics as stats
from itertools import combinations
from pathlib import Path
import shutil
import tempfile

from amiral_batti.experiment import _percentile, paired_comparison
from experiments.compare_rl_agents import frozen, read, table, validate, write
from experiments.rl_evaluation import HYBRID, MATCHED, NORMAL, labels, sha

NAMES = {
    "random": "Random", "hunt_target": "Hunt-target", "hunt_target_parity": "Parity",
    "hunt_target_plus": "Hunt-target plus", "probabilistic": "Probabilistic",
    "datagenetics": "DataGenetics", "oracle": "Oracle*", NORMAL: "Masked DQN",
    HYBRID: "Hybrid DQN", MATCHED: "Normal 2026",
}


def summarize_games(group):
    shots = sorted(r["shots"] for r in group if r["completed"])
    decisions = sum(r["decision_ms"] for r in group)
    total = sum(r["shots"] for r in group)
    return dict(games=len(group), completed=len(shots), completion_rate=len(shots)/len(group),
                mean=stats.mean(shots) if shots else None, median=stats.median(shots) if shots else None,
                std=stats.stdev(shots) if len(shots)>1 else None, minimum=min(shots, default=None),
                maximum=max(shots, default=None), p95=_percentile(shots,.95) if shots else None,
                mean_ms_per_shot=decisions/total if total else None,
                game_seconds=sum(r["seconds"] for r in group))


def compare(size, view, candidate, reference, a, b):
    if a.keys() != b.keys():
        raise ValueError("Unmatched games")
    keys = sorted(a)
    left = [a[k] for k in keys]
    right = [b[k] for k in keys]
    summary = paired_comparison(left, right)
    pair = dict(board=size, view=view, candidate=candidate, reference=reference)
    games = [dict(**pair, game=k[0], layout=k[1], candidate_shots=a[k], reference_shots=b[k],
                  shots_saved=b[k]-a[k]) for k in keys]
    return dict(**pair, pairs=len(keys), **summary,
                improvement_pct=100*summary["mean_saving"]/stats.mean(right),
                fewer=sum(a[k]<b[k] for k in keys), equal=sum(a[k]==b[k] for k in keys),
                more=sum(a[k]>b[k] for k in keys)), games


def figures(folder, groups, title):
    from experiments.plot_style import AGENT_COLORS, plt
    colors = {**AGENT_COLORS, NORMAL: "#254992", HYBRID: "#00716c"}
    for kind in ("means", "distribution"):
        fig, axes = plt.subplots(1, len(groups), figsize=(5.5*len(groups),5.6), squeeze=False,
                                 constrained_layout=True)
        for ax, (board, series) in zip(axes[0], groups.items()):
            names = sorted((n for n in series if n not in ("oracle", MATCHED)),
                           key=lambda n: stats.mean(series[n].values())) + ["oracle"]
            values = [list(series[n].values()) for n in names]
            ys = list(range(len(names)))
            if kind == "means":
                bars = ax.barh(ys, [stats.mean(v) for v in values], color=[colors[n] for n in names])
                ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
                ax.set_xlim(0, ax.get_xlim()[1]*1.19)
            else:
                # Matplotlib 3.8 only supports the older vert keyword.
                direction = ({"orientation": "horizontal"} if "orientation" in signature(ax.boxplot).parameters
                             else {"vert": False})
                boxes = ax.boxplot(values, **direction, positions=ys, patch_artist=True,
                                   flierprops={"markersize":2}, medianprops={"color":"black"})
                for box, n in zip(boxes["boxes"], names):
                    box.set_facecolor(colors[n])
                    box.set_alpha(.65)
            ax.set_yticks(ys, [NAMES[n] for n in names])
            ax.axhline(len(ys)-1.5, ls="--", color="#aaa")
            ax.invert_yaxis()
            ax.set_title(board.replace("x"," × "))
            ax.set_xlabel("Shots per game")
            ax.grid(axis="x",alpha=.22)
            ax.set_axisbelow(True)
        fig.suptitle(f"{title} · {kind}   |   * Oracle has privileged information",fontsize=13)
        fig.savefig(folder/f"{kind}.png",dpi=145)
        plt.close(fig)


def report(root: Path, folder: Path):
    if folder.exists():
        raise FileExistsError(folder)
    protocol, boards = frozen(root)
    timing = read(root/"execution.json")
    if (timing["protocol_sha256"] != sha((root/"protocol.json").read_bytes())
            or timing["games_sha256"] != sha((root/"games.csv").read_bytes())):
        raise ValueError("Evaluation files changed")
    with (root/"games.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        r.update(game=int(r["game"]), shots=int(r["shots"]), completed=r["completed"]=="True",
                 decision_ms=float(r["decision_ms"]), seconds=float(r["seconds"]))
        if any(not math.isfinite(r[k]) or r[k]<0 for k in ("decision_ms","seconds")):
            raise ValueError("Invalid timing")
    validate(rows,[item for block in boards.values() for item in block])
    title = "Held-out evaluation" if protocol["split"]=="test" else "Development pilot"
    text = [f"# {title}", "", f"Each agent played the same {protocol['games']:,} uniform boards per size. "
            f"The board namespace is `{protocol['split']}` and the root seed is {protocol['seed']}. "
            "Lower mean shots are better. The main ranking uses released checkpoints. "
            "Oracle sees a ship after its first hit and appears separately. "
            "Both DQN agents used frozen weights and greedy masked inference. The hybrid model used its training CSP profile.",
            "", "![Mean shots](means.png)", "", "![Shot distribution](distribution.png)",
            "", "Boxes show medians and quartiles with 1.5 IQR whiskers. Each panel separates the privileged reference.",
            "", "## Game statistics", "",
            "Sample SD uses n−1. P95 uses linear interpolation. Decision time is total selection time divided by total shots. "
            "Game seconds sum individual game durations across workers.", ""]
    summary, pairs, games, groups = [], [], [], {}
    for size in boards:
        series = groups[size] = {}
        result = {}
        for name in labels(size):
            group = [r for r in rows if r["board"]==size and r["agent"]==name]
            series[name] = {(r["game"],r["layout"]):r["shots"] for r in group}
            result[name] = dict(board=size,agent=name,**summarize_games(group))
            summary.append(result[name])
        main = [n for n in series if n not in ("oracle", MATCHED)]
        for section, names in [("Published agents",sorted(main,key=lambda n:result[n]["mean"])),
                               ("Separate references",[n for n in ("oracle",MATCHED) if n in series])]:
            text.extend([f"### {size} · {section}", "",
                         "| Agent | Mean | Median | SD | Min | Max | P95 | Complete | ms/shot | Game s |",
                         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
            for n in names:
                r = result[n]
                sd = "—" if r["std"] is None else f"{r['std']:.2f}"
                text.append(f"| {NAMES[n]} | {r['mean']:.2f} | {r['median']:.1f} | {sd} | {r['minimum']} | "
                            f"{r['maximum']} | {r['p95']:.2f} | {r['completion_rate']:.1%} | "
                            f"{r['mean_ms_per_shot']:.4f} | {r['game_seconds']:.2f} |")
            text.append("")
        comparisons = [("published", a,b) for b,a in combinations(main,2)]
        comparisons.append(("matched_2026",HYBRID,MATCHED if MATCHED in series else NORMAL))
        for view, a,b in comparisons:
            aggregate, detail = compare(size,view,a,b,series[a],series[b])
            pairs.append(aggregate)
            games.extend(detail)
    text.extend(["## Paired comparison", "",
                 "Savings are normal minus hybrid shots, divided by the normal mean for percentages. "
                 "Positive values favor hybrid. The 6×6 normal checkpoint serves both comparisons.",
                 "", "| Size | Normal baseline | Mean saved | Improvement | Fewer / equal / more |",
                 "|---|---|---:|---:|---|"])
    for p in pairs:
        if p["candidate"]==HYBRID and p["reference"] in (NORMAL,MATCHED):
            text.append(f"| {p['board']} | {p['view']} | {p['mean_saving']:+.2f} | "
                        f"{p['improvement_pct']:+.2f}% | {p['fewer']} / {p['equal']} / {p['more']} |")
    text.extend(["","## Scope and historical coverage","",
                 "We retained every independent uniform draw, including repeated physical layouts. A distinct seed can "
                 "reproduce a previous fleet. Counts below refer to draws matching reconstructed historical layouts. "
                 "An unmatched draw can still have occurred in an unrecorded game.", "",protocol["coverage"]["scope"],""])
    if protocol["split"]=="test":
        coverage = protocol["coverage"]
        text.extend([f"Scanned {len(coverage['files'])} metric files. "
                     f"{len(coverage['gaps'])} paths had missing or unusable data. "
                     f"Recorded training roots were {coverage['checked_roots']['train']} and validation roots "
                     f"were {coverage['checked_roots']['validation']}. See protocol.json for coverage details.", ""])
        for size,o in protocol["overlaps"].items():
            text.append(f"- {size} had {o['train_match']} training matches, {o['validation_match']} validation "
                        f"matches and {o['repeat_layout']} repeated draws within the evaluation. "
                        f"Distinct logged seeds checked were {o['seeds_checked']['train']} training and "
                        f"{o['seeds_checked']['validation']} validation.")
    text.extend(["", "Only one hybrid training seed (2026) is available. A matched seed still permits different "
                 "initial weights and training trajectories. The comparisons cannot isolate a causal CSP effect. "
                 "Model choices were fixed before scoring. No tuning uses these results.", "",
                 f"Preparation took {protocol['prepare_seconds']:.2f} s. The evaluation invocation took "
                 f"{timing['seconds']:.2f} s with {timing['workers']} worker(s) and "
                 f"{timing['torch_threads']} Torch thread(s) per worker. It reused {timing['reused_boards']} "
                 "previously completed boards. Parallel decision timings include contention.", "",
                 "[Per-game data](games.csv) · [Summary](summary.csv) · [All paired differences](paired_games.csv) · "
                 "[Pair statistics](paired_summary.csv) · [Protocol](protocol.json) · [Verification](verification.json)"])
    text += ["", "## Runtime", "", "| Board | Wall seconds |", "|---|---:|"]
    for size, seconds in timing["board_seconds"].items():
        text.append(f"| {size} | {seconds:.2f} |")
    total = timing.get("total_seconds", timing["seconds"] + protocol["prepare_seconds"])
    if total is None:
        text.extend(["", "This invocation reused results. Total elapsed time across interruptions is unknown."])
    else:
        text.extend(["", f"Preparation and evaluation together took {total:.2f} seconds."])
    folder.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        tmp = Path(temp)/"report"
        tmp.mkdir()
        for name in ("games.csv","protocol.json","boards.csv"):
            shutil.copyfile(root/name,tmp/name)
        for name,data in [("summary",summary),("paired_games",games),("paired_summary",pairs)]:
            write(tmp/(name+".csv"),table(data))
        write(tmp/"summary.json",dict(summary=summary,pairs=pairs,timing=timing,overlaps=protocol["overlaps"]))
        write(tmp/"verification.json",dict(**timing,validated_games=len(rows),board_hash=protocol["boards_sha256"]))
        figures(tmp,groups,title)
        write(tmp/"README.md","\n".join(text)+"\n")
        tmp.rename(folder)
