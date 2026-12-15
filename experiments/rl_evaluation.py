"""Shared board identity, frozen inference agents and CPU evaluation workers."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

from amiral_batti.agents import ALL_AGENTS
from amiral_batti.config import get_config
from amiral_batti.experiment import build_agent, run_agent_game
from amiral_batti.generator import board_seed, generate_board

CLASSIC = (*ALL_AGENTS, "datagenetics")
NORMAL, HYBRID, MATCHED = "masked_dqn", "hybrid_dqn", "masked_dqn_2026"
MODELS = Path(__file__).resolve().parents[1] / "models"


def labels(size):
    return (*CLASSIC, NORMAL, HYBRID) + (() if size == "6x6" else (MATCHED,))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def identity(board):
    # Identical ships can exchange labels. Preserve ship boundaries.
    fleet = sorted(sorted(p.cells) for p in board.placements)
    return sha(json.dumps([board.size, fleet], separators=(",", ":")).encode())


def history(root, sizes):
    """Reconstruct known layouts once per distinct logged seed, including partial games."""
    seen = {size: {"train": set(), "validation": set()} for size in sizes}
    files, gaps = [], []
    roots = {"train": set(), "validation": set()}
    for cfg in sorted(root.rglob("config.json")):
        try:
            meta = json.loads(cfg.read_text())
            size = meta["training"]["board_size"]
        except (ValueError, KeyError, TypeError):
            gaps.append(str(cfg.relative_to(root)))
            continue
        if size not in seen:
            continue
        if any(meta["training"].get(field) == 14226 for field in ("seed", "eval_seed")):
            raise ValueError(f"Reserved test seed used in {cfg}")
        for split, name in (("train", "train_metrics.csv"), ("validation", "eval_metrics.csv")):
            path = cfg.with_name(name)
            if not path.exists():
                gaps.append(str(path.relative_to(root)))
                continue
            count = 0
            with path.open() as stream:
                for r in csv.DictReader(stream):
                    key = r.get("seed") or ""
                    parts = key.split(":")
                    if parts[0] == "test" or parts[1:2] == ["14226"]:
                        raise ValueError(f"Reserved test seed used in {path}")
                    if (len(parts) != 4 or parts[0] != split or parts[2] != size
                            or not parts[1].isdecimal() or not parts[3].isdecimal()):
                        gaps.append(str(path.relative_to(root)))
                        continue
                    roots[split].add(int(parts[1]))
                    seen[size][split].add(key)
                    count += 1
            if count:
                files.append(str(path.relative_to(root)))
            else:
                gaps.append(str(path.relative_to(root)))
    for name in ("train_metrics.csv", "eval_metrics.csv"):
        gaps.extend(str(p.relative_to(root)) for p in root.rglob(name)
                    if not p.with_name("config.json").is_file())
    return seen, dict(checked_roots={k: sorted(v) for k, v in roots.items()}, files=files, gaps=sorted(set(gaps)),
                      scope="Partial coverage. Only available local RL logs with identifiable seeds. "
                            "Missing runs, unlogged games and historical generator changes cannot be ruled out.")


def make_boards(size, count, seed, split, known=None):
    config = get_config(size)
    known = known or {"train": set(), "validation": set()}
    fingerprints = {k: {identity(generate_board(config, seed=s)) for s in seeds}
                    for k, seeds in known.items()}
    used, rows = set(), []
    for game in range(count):
        key = f"{split}:{board_seed(seed, config, game)}"
        if any(key in ids for ids in known.values()):
            raise ValueError("Seed namespace overlap")
        layout = identity(generate_board(config, seed=key))
        rows.append(dict(board=size, game=game, seed=key, layout=layout,
                         train_match=int(layout in fingerprints["train"]),
                         validation_match=int(layout in fingerprints["validation"]),
                         repeat_layout=int(layout in used)))
        used.add(layout)
    return rows


def inventory(sizes, root=MODELS):
    from amiral_batti.rl.csp_features import encoder_metadata
    from amiral_batti.rl.encoder import HYBRID_ENCODER, NORMAL_ENCODER
    result = {}
    for size in sizes:
        result[size] = {}
        for name in labels(size)[len(CLASSIC):]:
            hybrid = name == HYBRID
            folder = HYBRID if hybrid else NORMAL
            file = "seed-2026-best.pt" if name == MATCHED else "final-best.pt"
            path = Path(folder) / size / file
            doc = json.loads((root / path.parent / "manifest.json").read_text())
            entry, = (c for c in doc["checkpoints"] if c["file"] == file)
            hp = entry["hyperparameters"]
            seed = 2027 if name == NORMAL and size != "6x6" else 2026
            encoder = HYBRID_ENCODER if hybrid else NORMAL_ENCODER
            data = (root / path).read_bytes()
            if (len(data) != entry["bytes"] or sha(data) != entry["sha256"]
                    or hp["seed"] != seed or hp["board_size"] != size
                    or hp.get("encoder", NORMAL_ENCODER) != encoder
                    or (hybrid and entry["feature_spec"] != encoder_metadata(encoder))):
                raise ValueError(f"Invalid checkpoint manifest or checksum: {path}")
            result[size][name] = dict(path=str(path), sha256=entry["sha256"], seed=seed,
                                      feature_spec=encoder_metadata(encoder))
    return result


def load_agents(size, specs):
    import torch
    from amiral_batti.agents.dqn import MaskedDQNAgent
    from amiral_batti.agents.hybrid_dqn import HybridDQNAgent
    from amiral_batti.rl.checkpoint import load_model_bundle

    agents = {name: build_agent(name) for name in CLASSIC}
    for name, spec in specs.items():
        path = MODELS / spec["path"]
        if sha(path.read_bytes()) != spec["sha256"]:
            raise ValueError(f"Checkpoint changed: {path}")
        bundle = load_model_bundle(path, board_size=size, device="cpu")
        info = torch.load(path, map_location="cpu", weights_only=True)["metadata"]["validation"]
        width = {"6x6": 64, "8x8": 128, "10x10": 256}[size]
        if (bundle.encoder != spec["feature_spec"]["name"] or info["hyperparameters"]["seed"] != spec["seed"]
                or tuple(bundle.model.hidden_sizes) != (width, width)
                or not all(torch.isfinite(t).all() for t in bundle.model.state_dict().values())):
            raise ValueError(f"Invalid network: {path}")
        bundle.model.eval().requires_grad_(False)
        agents[name] = HybridDQNAgent(bundle) if name == HYBRID else MaskedDQNAgent(bundle.model)
    return agents


def weight_hash(agents):
    return sha(b"".join(t.numpy().tobytes() for name, a in agents.items() if name not in CLASSIC
                        for t in a.model.state_dict().values()))


# Process-local state. Never send live networks or factory lambdas to a worker.
_cache = {}


def initialize(specs, threads):
    import torch
    global _specs
    _specs = specs
    _cache.clear()
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def play_chunk(boards):
    import torch
    size = boards[0]["board"]
    cfg = get_config(size)
    rows = []
    with torch.inference_mode():
        if size not in _cache:
            agents = load_agents(size, _specs[size])
            before = weight_hash(agents)
            # Populate immutable geometry and opening caches outside decision timing.
            from amiral_batti.observation import Observation
            for agent in agents.values():
                opening = Observation(cfg.size, cfg.ship_lengths)
                agent.reset(opening, seed="dev:warmup")
                agent.select_shot(opening)
            _cache[size] = agents, before
        agents, before = _cache[size]
        for item in boards:
            game = item["game"]
            board = generate_board(cfg, seed=item["seed"])
            if identity(board) != item["layout"]:
                raise ValueError("Board fingerprint mismatch")
            names = labels(size)
            offset = game % len(names)
            for name in names[offset:] + names[:offset]:
                start = perf_counter()
                try:
                    session, result = run_agent_game(agents[name], cfg.size, board.placements,
                                                     f"policy:v1:{size}:{game}:{name}")
                except Exception as exc:
                    raise RuntimeError(f"{size} game={game} agent={name}: {exc}") from exc
                rows.append(dict(board=size, game=game, layout=item["layout"], agent=name,
                                 shots=result.shots, completed=session.done,
                                 decision_ms=result.total_time_ms, seconds=perf_counter()-start))
        if weight_hash(agents) != before:
            raise RuntimeError("Model mutated during inference")
    return rows
