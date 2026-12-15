"""Phase 11 uses development fixtures exclusively, including CLI integration tests."""
import csv
import shutil
import subprocess
import sys

import pytest

from amiral_batti.agents import AGENT_FACTORIES
from amiral_batti.board import Board
from amiral_batti.config import CONFIG_6X6
from amiral_batti.experiment import build_agent, run_experiment, run_experiment_parallel
from amiral_batti.generator import generate_board
from experiments import compare_rl_agents as cli
from experiments import rl_evaluation as ev
from experiments.plot_rl_evaluation import compare, report, summarize_games


def test_classic_runner_accepts_factory_and_preserves_order():
    args = dict(config=CONFIG_6X6, agent_names=["random", "hunt_target"], n_games=5,
                start=3, base_seed=412, agent_factory=build_agent)
    linear = run_experiment(**args)
    parallel = run_experiment_parallel(**args, workers=2, chunk_size=2)
    def results(rows):
        return [(r.board_seed, r.agent, r.shots) for r in rows]
    assert results(linear) == results(parallel)


def test_manifest_keeps_repeated_and_historical_layouts(monkeypatch):
    board = generate_board(CONFIG_6X6, seed="fixture")
    assert ev.identity(board) == ev.identity(Board(6, reversed(board.placements)))
    monkeypatch.setattr(ev, "generate_board", lambda config,seed: board.copy())
    known = {"train": {"train:2026:6x6:0"}, "validation": {"validation:9126:6x6:0"}}
    rows = ev.make_boards("6x6", 4, 41126, "dev", known)
    assert [r["seed"] for r in rows] == [f"dev:41126:6x6:{i}" for i in range(4)]
    assert [r["repeat_layout"] for r in rows] == [0,1,1,1]
    assert all(r["train_match"] == r["validation_match"] == 1 for r in rows)
    known["train"].add(rows[0]["seed"])
    with pytest.raises(ValueError, match="namespace"):
        ev.make_boards("6x6", 4, 41126, "dev", known)


def test_partial_history(tmp_path):
    cli.write(tmp_path/"config.json", {"training":{"board_size":"6x6"}})
    cli.write(tmp_path/"train_metrics.csv", "seed,partial\ntrain:2026:6x6:1,True\n")
    known, status = ev.history(tmp_path, ["6x6"])
    assert known["6x6"]["train"] == {"train:2026:6x6:1"}
    assert "eval_metrics.csv" in status["gaps"]


@pytest.mark.parametrize("seed", [2026,9126,14226])
def test_dev_namespace_refuses_reserved_seeds(tmp_path,seed):
    with pytest.raises(ValueError):
        cli.prepare(tmp_path/"dev", ["6x6"], 1, seed, "dev")


def test_model_inventory_and_corruption(tmp_path):
    models = ev.inventory(["6x6","8x8","10x10"])
    assert set(ev.CLASSIC) == set(AGENT_FACTORIES)
    assert ev.MATCHED not in models["6x6"]
    for size in ("8x8","10x10"):
        assert models[size][ev.NORMAL]["seed"] == 2027
        assert models[size][ev.MATCHED]["seed"] == models[size][ev.HYBRID]["seed"] == 2026
    for folder in (ev.NORMAL, ev.HYBRID):
        shutil.copytree(ev.MODELS/folder/"6x6", tmp_path/folder/"6x6")
    manifest = tmp_path/ev.HYBRID/"6x6"/"manifest.json"
    doc = cli.read(manifest)
    doc["checkpoints"][0]["feature_spec"]["csp"]["n_samples"] = 250
    cli.write(manifest, doc)
    with pytest.raises(ValueError,match="manifest"):
        ev.inventory(["6x6"],tmp_path)
    (tmp_path/ev.NORMAL/"6x6"/"final-best.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError,match="checksum"):
        ev.inventory(["6x6"],tmp_path)


def test_frozen_agents_and_oracle():
    import torch
    agents = ev.load_agents("6x6",ev.inventory(["6x6"])["6x6"])
    assert [n for n,a in agents.items() if getattr(a,"uses_oracle",False)] == ["oracle"]
    for n in [ev.NORMAL, ev.HYBRID]:
        assert not agents[n].model.training
        assert not any(p.requires_grad for p in agents[n].model.parameters())
    before = ev.weight_hash(agents)
    with torch.no_grad():
        next(agents[ev.NORMAL].model.parameters()).add_(1)
    assert ev.weight_hash(agents) != before


def test_metrics_and_pairs():
    g = [dict(shots=k,completed=True,decision_ms=ms,seconds=.5) for k,ms in [(2,1),(4,3),(6,20)]]
    s = summarize_games(g)
    assert (s["median"],s["mean"],s["std"],s["mean_ms_per_shot"]) == (4,4,2,2)
    assert s["p95"] == pytest.approx(5.8)
    g[0]["completed"] = False
    assert summarize_games(g)["completion_rate"] == pytest.approx(2/3)
    assert summarize_games(g[:1])["std"] is None
    a = {(0,"x"):8, (1,"y"):10}
    b = {(1,"y"):10, (0,"x"):12}
    s, rows = compare("6x6","matched","a","b",a,b)
    assert [r["shots_saved"] for r in rows] == [4,0]
    assert (s["mean_saving"],s["fewer"],s["equal"]) == (2,1,1)
    assert s["improvement_pct"] == pytest.approx(100*2/11)
    with pytest.raises(ValueError):
        compare("6x6","matched","a","b",a,{(1,"z"):10})


def test_manifest_tampering_and_missing_games(tmp_path):
    root = tmp_path/"dev"
    cli.prepare(root,["6x6"],1,41126,"dev")
    _, boards = cli.frozen(root)
    with pytest.raises(ValueError,match="Missing"):
        cli.validate([],boards["6x6"])
    protocol = (root / "protocol.json").read_text()
    (root / "protocol.json").write_text("{}")
    with pytest.raises(ValueError, match="Protocol"):
        cli.frozen(root)
    (root / "protocol.json").write_text(protocol)
    (root/"boards.csv").write_text("changed")
    with pytest.raises(ValueError,match="manifest"):
        cli.frozen(root)


def test_serial_parallel_resume_and_report(tmp_path,capsys):
    roots = [tmp_path/f"run-{n}" for n in (1,2)]
    for workers,root in enumerate(roots,1):
        subprocess.run([sys.executable,"-m","experiments.compare_rl_agents","dev","--configs","6x6",
                        "--games","2","--workers",str(workers),"--chunk-size","1",
                        "--output-dir",str(root)],check=True,timeout=120)
    first,second = roots
    assert cli.read(first/"execution.json")["scores_sha256"] == cli.read(second/"execution.json")["scores_sha256"]
    assert (first/"boards.csv").read_bytes() == (second/"boards.csv").read_bytes()
    cli.main(["watch","--run-dir",str(second),"--once"])
    assert "100.00%" in capsys.readouterr().out
    (second/"execution.json").unlink()
    part = next((second / "parts").glob("*.json"))
    original = part.read_text()
    changed = cli.read(part)
    changed["rows"][0]["shots"] = 1
    cli.write(part, changed)
    with pytest.raises(ValueError, match="Invalid saved"):
        cli.evaluate(second, 2, 1, 1)
    cli.write(part, original)
    cli.evaluate(second,2,1,1)
    assert cli.read(second/"execution.json")["reused_boards"] == 2
    dest = tmp_path/"report"
    pytest.importorskip("matplotlib")
    report(second,dest)
    assert (dest/"means.png").is_file() and (dest/"distribution.png").is_file()
    with (dest/"paired_summary.csv").open() as f:
        pairs=list(csv.DictReader(f))
    assert len(pairs) == 29 and pairs[-1]["view"] == "matched_2026"
    assert not any("oracle" in (r["candidate"],r["reference"]) for r in pairs)
    assert "Development pilot" in (dest/"README.md").read_text()
    (second/"games.csv").write_text("invalid")
    with pytest.raises(ValueError, match="changed"):
        report(second,tmp_path/"bad")

@pytest.mark.parametrize("key", ["test:14226:6x6:0", "train:14226:6x6:0"])
def test_history_rejects_test_seed_reuse(tmp_path, key):
    cli.write(tmp_path / "config.json", {"training": {"board_size": "6x6"}})
    cli.write(tmp_path / "train_metrics.csv", f"seed\n{key}\n")
    with pytest.raises(ValueError, match="Reserved test seed"):
        ev.history(tmp_path, ["6x6"])
