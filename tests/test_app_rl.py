"""Phase 12 integration checks using released weights and development games."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

from amiral_batti.config import CONFIGS
from amiral_batti.game import GameSession
from amiral_batti.generator import generate_board
from amiral_batti.recording import GameRecord, GameReplayer
from app.ui import agents as demo

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"


def open_app(page="views/canli_oyun.py"):
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    if page != "views/canli_oyun.py":
        at.switch_page(page).run()
    assert not at.exception
    return at


def select(at, name, *, size="6x6"):
    at.selectbox(key="agent_name").set_value(name)
    at.segmented_control(key="config_name").set_value(size)
    return at.run()


def click(at, label):
    return next(button for button in at.button if button.label == label).click().run()


def contents(at):
    return " ".join(str(getattr(node, "value", node.proto)) for node in at.main)


def digest(model):
    return hashlib.sha256(b"".join(t.numpy().tobytes() for t in model.state_dict().values())).hexdigest()


@pytest.mark.parametrize("size", CONFIGS)
@pytest.mark.parametrize("name", demo.RL_LABELS)
def test_release_game_and_record(size, name):
    torch = pytest.importorskip("torch")
    from amiral_batti.rl.csp_features import encoder_metadata

    files = demo.model_files(name, size)
    release = demo.load_demo_model(files)
    assert release.feature_spec == encoder_metadata(release.bundle.encoder)
    game = GameSession(demo.make_game_agent(name, release), generate_board(CONFIGS[size], seed=f"dev:phase12:{size}"))
    model = game.agent.model
    assert next(model.parameters()).device.type == "cpu"
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    before = digest(model)
    forward_calls = []
    handle = model.register_forward_hook(lambda _model, _input, _output: forward_calls.append(
        torch.is_inference_mode_enabled()
    ))
    try:
        while not game.done:
            legal = tuple(not game.observation.is_shot(divmod(i, CONFIGS[size].size))
                          for i in range(CONFIGS[size].num_cells))
            shot = game.step()
            decision = game.agent.last_decision
            assert decision.legal == legal
            assert decision.step == game.shots
            assert divmod(decision.action, CONFIGS[size].size) == shot.cell
            assert decision.action == max((i for i, allowed in enumerate(legal) if allowed),
                                          key=decision.q_values.__getitem__)
            assert (decision.csp_values is not None) == (name == "hybrid_dqn")
    finally:
        handle.remove()
    assert forward_calls == [True] * game.shots
    assert len({shot.cell for shot in game.history}) == game.shots <= CONFIGS[size].num_cells
    assert digest(model) == before
    assert hashlib.sha256(files.checkpoint.read_bytes()).hexdigest() == release.sha256
    record = GameRecord.from_session(game, config=size, model=release.metadata())
    replay = GameReplayer(GameRecord.from_json(record.to_json()))
    assert replay.observation_at(game.shots).done
    assert replay.record.metadata["model"]["sha256"] == release.sha256
    game.agent.reset(game.observation, seed="dev:reset")
    assert game.agent.last_decision is None


def test_rerun_cache_and_isolation(monkeypatch):
    pytest.importorskip("torch")
    from amiral_batti.rl import checkpoint
    from amiral_batti.rl.csp_features import CSPFeatureProvider

    demo.load_demo_model.clear()
    original_loader = checkpoint.load_model_bundle
    original_resolve = CSPFeatureProvider.resolve
    loads, resolves = [], []

    def load(*args, **kwargs):
        loads.append(args[0])
        return original_loader(*args, **kwargs)

    def resolve(self, observation):
        resolves.append(self)
        return original_resolve(self, observation)

    monkeypatch.setattr(checkpoint, "load_model_bundle", load)
    monkeypatch.setattr(CSPFeatureProvider, "resolve", resolve)
    try:
        a = select(open_app(), "hybrid_dqn")
        assert not a.exception
        first = a.session_state.live.agent
        assert len(loads) == 1 and not resolves
        click(a, "1 atış")
        a.toggle(key="live_decision_maps").set_value(True).run()
        assert not a.exception and a.session_state.live.shots == 1
        assert len(resolves) == 1 and len(loads) == 1
        assert "Q değeri · beklenen toplam ödül" in contents(a)
        assert "CSP olasılığı" in contents(a) or "CSP yaklaşık yoğunluğu" in contents(a)
        click(a, "Yeniden başlat")
        assert a.session_state.live.agent is not first
        assert a.session_state.live.agent.last_decision is None
        assert len(loads) == 1 and len(resolves) == 1

        b = select(open_app(), "hybrid_dqn")
        assert b.session_state.live.agent.model is first.model
        assert b.session_state.live.agent.encoder.provider is not a.session_state.live.agent.encoder.provider
        assert b.session_state.live.agent.rng is not a.session_state.live.agent.rng
        click(a, "1 atış")
        assert b.session_state.live.shots == 0
        select(a, "hybrid_dqn", size="8x8")
        assert a.session_state.live.board.size == 8 and a.session_state.live.shots == 0
        assert len(loads) == 2
        select(a, "random", size="8x8")
        assert a.session_state.live.agent.name == "random"
        assert len(loads) == 2
    finally:
        demo.load_demo_model.clear()


def test_replay_opens_latest_game_with_its_last_decision(monkeypatch):
    pytest.importorskip("torch")
    at = select(open_app(), "hybrid_dqn")
    click(at, "Sonuna kadar")
    game = at.session_state.live
    assert game.done and at.session_state.latest_live_record[1] == game.agent.last_decision

    def unexpected_load(_files):
        pytest.fail("Replay tried to load a model")

    click(at, "Bu oyunun kaydını izle")
    monkeypatch.setattr(demo, "load_demo_model", unexpected_load)
    at.switch_page("views/kayit_izleme.py").run()
    assert not at.exception
    assert at.segmented_control(key="replay_source").value == "Son tamamlanan oyun"
    assert at.slider(key="replay_step").value == game.shots
    at.toggle(key="replay_decision_maps").set_value(True).run()
    assert not at.exception
    assert "Q değeri · beklenen toplam ödül" in contents(at)
    assert "CSP olasılığı" in contents(at) or "CSP yaklaşık yoğunluğu" in contents(at)
    click(at, "Geri")
    assert "Q ve CSP karar verilerini görmek için son atışa git." in contents(at)
    assert "Q değeri · beklenen toplam ödül" not in contents(at)
    at.segmented_control(key="replay_source").set_value("Örnek kayıtlar").run()
    assert not at.exception
    assert "klasik deneyin arşiv kayıtları" in contents(at)


def test_parallel_forward_and_duel():
    pytest.importorskip("torch")
    at = open_app("views/ajan_yarisi.py")
    at.selectbox(key="duel_a").set_value("masked_dqn")
    at.selectbox(key="duel_b").set_value("masked_dqn").run()
    assert not at.exception
    match = at.session_state.duel
    a, b = (match.sessions[key].agent for key in ("A", "B"))
    assert a is not b and a.model is b.model and a.rng is not b.rng
    before = digest(a.model)
    with ThreadPoolExecutor(max_workers=2) as pool:
        chosen = list(pool.map(lambda agent: agent.select_shot(match.sessions["A"].observation), (a, b)))
    assert chosen[0] == chosen[1] == a.select_shot(match.sessions["A"].observation)
    assert digest(a.model) == before
    click(at, "1 tur")
    assert all(session.shots == 1 for session in at.session_state.duel.sessions.values())
    at.toggle(key="duel_maps").set_value(True).run()
    assert "Q değeri · beklenen toplam ödül" in contents(at)


def test_pvp_discards_old_game_event():
    pytest.importorskip("torch")
    at = select(open_app("views/ajana_karsi.py"), "masked_dqn")
    assert not at.exception
    at.button(key="pvp-water-0-0").click().run()
    assert at.session_state.pvp["agent_session"].shots == 1
    old_id = at.session_state.pvp["id"]
    at.session_state.pvp_pending_shot = (old_id, 0, 1)
    select(at, "hybrid_dqn", size="8x8")
    game = at.session_state.pvp
    assert not at.exception and game["agent_session"].board.size == 8
    assert game["user_obs"].num_shots == game["agent_session"].shots == 0
    assert "pvp_pending_shot" not in at.session_state


def test_missing_release_in_ui_and_recovery(monkeypatch, tmp_path):
    monkeypatch.setattr(demo, "MODEL_ROOT", tmp_path)
    at = select(open_app(), "hybrid_dqn")
    assert not at.exception
    assert "Checkpoint veya manifest okunamıyor" in at.error[0].value
    assert "live" not in at.session_state
    select(at, "random")
    assert not at.error and at.session_state.live.agent.name == "random"


@pytest.mark.parametrize("case", ("checksum", "encoder", "board", "architecture", "profile", "format"))
def test_invalid_release(monkeypatch, tmp_path, case):
    torch = pytest.importorskip("torch")
    source = demo.model_files("hybrid_dqn", "6x6")
    destination = tmp_path / "hybrid_dqn" / "6x6"
    shutil.copytree(source.checkpoint.parent, destination)
    monkeypatch.setattr(demo, "MODEL_ROOT", tmp_path)
    files = demo.model_files("hybrid_dqn", "6x6")
    manifest = json.loads(files.manifest.read_text())
    entry = manifest["checkpoints"][0]
    if case == "checksum":
        entry["sha256"] = "0" * 64
    elif case == "profile":
        entry["feature_spec"]["csp"]["n_samples"] = 250
    else:
        payload = torch.load(files.checkpoint, weights_only=True)
        if case == "encoder":
            normal = ROOT / "models/masked_dqn/6x6/final-best.pt"
            files.checkpoint.write_bytes(normal.read_bytes())
        elif case == "format":
            files.checkpoint.write_bytes(b"invalid")
        else:
            field, value = ("board_size", "8x8") if case == "board" else ("hidden_sizes", (128, 128))
            payload[field] = value
            torch.save(payload, files.checkpoint)
        data = files.checkpoint.read_bytes()
        entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    files.manifest.write_text(json.dumps(manifest))
    with pytest.raises(demo.ModelUnavailable):
        demo.load_demo_model(demo.model_files("hybrid_dqn", "6x6"))


def test_edited_manifest_invalidates_cached_release(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    original = demo.model_files("masked_dqn", "6x6")
    shutil.copytree(original.checkpoint.parent, tmp_path / "masked_dqn" / "6x6")
    monkeypatch.setattr(demo, "MODEL_ROOT", tmp_path)
    files = demo.model_files("masked_dqn", "6x6")
    release = demo.load_demo_model(files)
    assert demo.load_demo_model(files) is release
    document = json.loads(files.manifest.read_text())
    document["checkpoints"] = []
    files.manifest.write_text(json.dumps(document))
    updated = demo.model_files("masked_dqn", "6x6")
    assert updated != files
    with pytest.raises(demo.ModelUnavailable):
        demo.load_demo_model(updated)


def test_heldout_filters(monkeypatch, tmp_path):
    from app.ui import heldout

    at = open_app("views/sonuclar.py")
    at.segmented_control(key="results_view").set_value("Eğitilmiş DQN ve klasik ajanlar").run()
    assert not at.exception
    assert "29.000 ajan oyunu" in contents(at)
    assert "67,43" in contents(at) and "55,41" in contents(at)
    assert not at.warning and "Oracle · ayrı referans" in contents(at)
    at.segmented_control(key="heldout_size").set_value("8x8")
    at.segmented_control(key="heldout_comparison").set_value("matched_2026").run()
    assert "38,38" in contents(at) and "36,49" in contents(at)
    monkeypatch.setattr(heldout, "REPORT", tmp_path)
    at.run()
    assert not at.exception and at.warning
    at.segmented_control(key="results_view").set_value("Klasik deneyler").run()
    assert "Ortalama atış sayısı" in contents(at)


def test_classic_and_data_pages_with_torch_import_blocked():
    code = """
import importlib.abc
import sys
from streamlit.testing.v1 import AppTest

class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("Torch unavailable")
        return None

sys.meta_path.insert(0, NoTorch())
app = AppTest.from_file(sys.argv[1], default_timeout=60).run()
assert not app.exception
next(b for b in app.button if b.label == "1 atış").click().run()
assert app.session_state.live.shots == 1
app.selectbox(key="agent_name").set_value("masked_dqn").run()
assert not app.exception and "CPU PyTorch" in app.error[0].value
app.switch_page("views/kayit_izleme.py").run()
assert not app.exception
app.switch_page("views/sonuclar.py").run()
app.segmented_control(key="results_view").set_value("Eğitilmiş DQN ve klasik ajanlar").run()
assert not app.exception and app.dataframe
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code, str(APP)], cwd=ROOT, check=True, timeout=90)
