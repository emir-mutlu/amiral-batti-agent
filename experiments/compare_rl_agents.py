"""Freeze a board manifest, run CPU inference, and report paired outcomes."""
from __future__ import annotations

import argparse
import csv
import io
import json
import multiprocessing as mp
import os
import platform
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from amiral_batti.config import CONFIGS
from experiments.rl_evaluation import history, initialize, inventory, labels, make_boards, play_chunk, sha

ROOT = Path(__file__).resolve().parents[1]


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data if isinstance(data, str) else json.dumps(data, indent=2, allow_nan=False),
                   encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def source_hash():
    paths = sorted((ROOT / "amiral_batti").rglob("*.py")) + [Path(__file__), Path(__file__).with_name("rl_evaluation.py")]
    return sha(b"".join(p.read_bytes() for p in paths))


def prepare(root, sizes, count, seed, split):
    start = time.monotonic()
    if len(set(sizes)) != len(sizes) or split not in ("dev", "test"):
        raise ValueError("Invalid board selection or split")
    if split == "test" and (seed != 14226 or count != 1000 or set(sizes) != set(CONFIGS)):
        raise ValueError("Held-out protocol requires seed 14226 and 1000 games per size")
    if split == "dev" and seed == 14226:
        raise ValueError("Use a development seed")
    if seed in (2026, 2027, 2028, 9126):
        raise ValueError("Seed reserved for training or validation")
    if root.exists():
        raise FileExistsError(root)
    models = inventory(sizes)
    import torch
    known, coverage = ({}, {"scope": "Development only. Historical overlap scan skipped."})
    if split == "test":
        known, coverage = history(ROOT / "artifacts/rl", sizes)
    boards, overlaps = [], {}
    for size in sizes:
        records = make_boards(size, count, seed, split, known.get(size))
        boards.extend(records)
        overlaps[size] = {k: sum(r[k] for r in records) for k in ("train_match", "validation_match", "repeat_layout")}
        overlaps[size]["seeds_checked"] = {k: len(v) for k, v in known.get(size, {}).items()}
    root.mkdir(parents=True)
    write(root / "boards.csv", table(boards))
    write(root / "protocol.json", dict(split=split, seed=seed, games=count, sizes=sizes, placement="uniform",
          roster={b: labels(b) for b in sizes}, models=models, python=platform.python_version(), torch=str(torch.__version__),
          boards_sha256=sha((root / "boards.csv").read_bytes()), code_sha256=source_hash(),
          coverage=coverage, overlaps=overlaps, prepare_seconds=time.monotonic()-start,
          machine=platform.machine(), logical_cpus=os.cpu_count()))
    write(root / "protocol.sha256", sha((root / "protocol.json").read_bytes()))


def frozen(root):
    protocol = read(root / "protocol.json")
    # Completed pilot runs already pin this digest in execution.json.
    checksum = root / "protocol.sha256"
    expected_hash = (checksum.read_text() if checksum.exists()
                     else read(root / "execution.json")["protocol_sha256"])
    if expected_hash != sha((root / "protocol.json").read_bytes()):
        raise ValueError("Protocol changed")
    data = (root / "boards.csv").read_bytes()
    if sha(data) != protocol["boards_sha256"]:
        raise ValueError("Board manifest changed")
    boards = {b: [] for b in protocol["sizes"]}
    for row in csv.DictReader(io.StringIO(data.decode())):
        group = boards[row["board"]]
        row["game"] = int(row["game"])
        expected = f"{protocol['split']}:{protocol['seed']}:{row['board']}:{len(group)}"
        if row["game"] != len(group) or row["seed"] != expected:
            raise ValueError("Invalid board order or namespace")
        group.append(row)
    if any(len(v) != protocol["games"] for v in boards.values()):
        raise ValueError("Incomplete manifest")
    return protocol, boards


def progress(root, status, sizes, count, done, elapsed, error=None):
    totals = {b: count * len(labels(b)) for b in sizes}
    pairs = {"total": (sum(done.values()), sum(totals.values()))}
    pairs.update({b: (done[b], totals[b]) for b in sizes})
    lines = [f"{status}   elapsed {elapsed:.1f}s"]
    for name, (current, total) in pairs.items():
        n = int(24 * current / total)
        lines.append(f"{name:6} [{'#'*n}{'-'*(24-n)}] {100*current/total:6.2f}%  {current}/{total}")
    if error:
        lines.append(error)
    write(root / "progress.json", dict(status=status, completed=done, totals=totals, display="\n".join(lines)))


def sample_memory(stop, peak):
    # Linux RSS includes shared pages once per process. Sample parent and direct children.
    parent = Path(f"/proc/{os.getpid()}")
    while not stop.is_set():
        try:
            children = (parent / "task" / parent.name / "children").read_text().split()
            total = 0
            for pid in [parent.name, *children]:
                try:
                    total += int(Path(f"/proc/{pid}/statm").read_text().split()[1])
                except (OSError, IndexError):
                    continue
            peak[0] = max(peak[0], total * os.sysconf("SC_PAGE_SIZE") / 2**20)
        except OSError:
            return
        stop.wait(.2)


def order(row):
    return row["board"], row["game"], labels(row["board"]).index(row["agent"])


def validate(rows, boards):
    expected = {(b["board"], b["game"], name): b["layout"] for b in boards for name in labels(b["board"])}
    for r in rows:
        if (expected.pop((r["board"], r["game"], r["agent"]), None) != r["layout"]
                or not 1 <= r["shots"] <= CONFIGS[r["board"]].num_cells
                or r["completed"] is not True):
            raise ValueError(f"Invalid or duplicate game: {r}")
    if expected:
        raise ValueError("Missing game results")


def part_digest(rows, settings):
    payload = json.dumps([settings, rows], sort_keys=True, allow_nan=False)
    return sha(payload.encode())


def evaluate(root, workers, threads, chunk):
    start = time.monotonic()
    cpu = os.times()
    protocol, groups = frozen(root)
    sizes = protocol["sizes"]
    done = {b: 0 for b in sizes}
    def update(status, error=None):
        progress(root, status, sizes, protocol["games"], done, time.monotonic()-start, error)
    if (root / "execution.json").exists():
        raise FileExistsError("Already completed. Run report instead.")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(threads)
    import torch
    if (source_hash() != protocol["code_sha256"] or inventory(sizes) != protocol["models"]
            or protocol["torch"] != str(torch.__version__) or protocol["python"] != platform.python_version()):
        raise ValueError("Code, runtime or checkpoint changed")
    settings = dict(protocol_sha256=sha((root/"protocol.json").read_bytes()), workers=workers,
                    torch_threads=threads, chunk_size=chunk, device="cpu")
    if (root/"settings.json").exists() and read(root/"settings.json") != settings:
        raise ValueError("Resume settings changed")
    write(root/"settings.json", settings)
    parts = root/"parts"
    parts.mkdir(exist_ok=True)
    peak, stop = [0], threading.Event()
    monitor = threading.Thread(target=sample_memory, args=(stop, peak), daemon=True)
    monitor.start()
    pool = None
    records, times = [], {}
    reused = 0
    update("running")
    try:
        if workers == 1:
            initialize(protocol["models"], threads)
        else:
            pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                       initializer=initialize, initargs=(protocol["models"], threads))
        for size, group in groups.items():
            t0 = time.monotonic()
            jobs = {}
            def accept(rows, block, path):
                validate(rows, block)
                if not path.exists():
                    write(path, dict(rows=rows, digest=part_digest(rows, settings)))
                records.extend(rows)
                done[size] += len(rows)
                update("running")
            for i in range(0, len(group), chunk):
                block = group[i:i+chunk]
                path = parts / f"{size}-{i:05d}.json"
                if path.exists():
                    saved = read(path)
                    if saved["digest"] != part_digest(saved["rows"], settings):
                        raise ValueError(f"Invalid saved results in {path}")
                    accept(saved["rows"], block, path)
                    reused += len(block)
                elif pool:
                    jobs[pool.submit(play_chunk, block)] = (block, path)
                else:
                    accept(play_chunk(block), block, path)
            for job in as_completed(jobs):
                accept(job.result(), *jobs[job])
            times[size] = time.monotonic()-t0
        if inventory(sizes) != protocol["models"]:
            raise ValueError("Model files changed")
    except BaseException as exc:
        update("failed", repr(exc))
        raise
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
        stop.set()
        monitor.join()
    records.sort(key=order)
    write(root/"games.csv", table(records))
    elapsed = time.monotonic()-start
    spent = sum(os.times()[:4])-sum(cpu[:4])
    metrics = dict(**settings, seconds=elapsed, board_seconds=times, reused_boards=reused,
                   total_seconds=None if reused else elapsed + protocol["prepare_seconds"],
                   cpu_seconds=spent, cpu_percent=100*spent/elapsed, peak_tree_rss_mib=peak[0] or None,
                   games_per_second=sum(done.values())/elapsed if not reused else None,
                   games_sha256=sha((root/"games.csv").read_bytes()),
                   scores_sha256=sha(json.dumps([(order(r),r["shots"],r["completed"]) for r in records]).encode()))
    write(root/"execution.json", metrics)
    update("complete")
    print(json.dumps(metrics, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("dev", "prepare", "evaluate", "report", "watch"):
        p = sub.add_parser(name)
        if name in ("dev", "prepare"):
            p.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
            p.add_argument("--games", type=int, default=20 if name=="dev" else 1000)
            p.add_argument("--seed" if name=="dev" else "--test-seed", dest="seed", type=int,
                           default=41126 if name=="dev" else 14226)
            p.add_argument("--placement", choices=["uniform"], default="uniform")
            p.add_argument("--output-dir", type=Path, required=True)
        else:
            p.add_argument("--run-dir", type=Path, required=True)
        if name in ("dev", "evaluate"):
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--torch-threads", type=int, default=1)
            p.add_argument("--device", choices=["cpu"], default="cpu")
            p.add_argument("--chunk-size", type=int, default=2 if name=="dev" else 10)
        if name=="report":
            p.add_argument("--output-dir", type=Path, required=True)
        if name=="watch":
            p.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    if min(getattr(args,k,1) for k in ("games","workers","torch_threads","chunk_size")) < 1:
        parser.error("Counts must be positive")
    if args.command in ("dev", "prepare"):
        prepare(args.output_dir,args.configs,args.games,args.seed,"dev" if args.command=="dev" else "test")
        args.run_dir = args.output_dir
    if args.command in ("dev","evaluate"):
        evaluate(args.run_dir,args.workers,args.torch_threads,args.chunk_size)
    elif args.command=="report":
        from experiments.plot_rl_evaluation import report
        report(args.run_dir,args.output_dir)
    elif args.command=="watch":
        path = args.run_dir/"progress.json"
        while True:
            data = read(path) if path.exists() else {"status":"waiting", "display":"Waiting for evaluation…"}
            print(("\033[2J\033[H" if sys.stdout.isatty() else "")+data["display"],flush=True)
            if args.once or data["status"] in ("complete","failed"):
                break
            time.sleep(2)


if __name__ == "__main__":
    main()
