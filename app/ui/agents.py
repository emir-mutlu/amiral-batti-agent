"""Resolve and cache released CPU models for the Streamlit game pages."""

from __future__ import annotations

import hashlib
import json
import logging
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

import streamlit as st

from amiral_batti.agents import Agent, make_agent
from amiral_batti.config import CONFIGS

if TYPE_CHECKING:
    from amiral_batti.rl.checkpoint import DQNModelBundle

MODEL_ROOT = Path(__file__).resolve().parents[2] / "models"
RL_LABELS = {"masked_dqn": "Masked DQN", "hybrid_dqn": "CSP + Masked DQN"}
RL_DESCRIPTIONS = {
    "masked_dqn": "CPU modeli, yasal hücreler arasından en yüksek Q değerini seçer.",
    "hybrid_dqn": "CPU modeli, açık gözlemle birlikte CSP haritasını kullanır.",
}
HIDDEN_WIDTHS = {"6x6": 64, "8x8": 128, "10x10": 256}
_LOAD_LOCK = Lock()
_LOG = logging.getLogger(__name__)


class ModelUnavailable(ValueError):
    """A selected release could not be used by this demo."""


@dataclass(frozen=True)
class ModelFiles:
    name: str
    board_size: str
    checkpoint: Path
    manifest: Path
    signature: tuple


@dataclass(frozen=True)
class DemoModel:
    bundle: DQNModelBundle
    path: str
    sha256: str
    feature_spec: dict

    def metadata(self) -> dict:
        return {"checkpoint": self.path, "sha256": self.sha256, "encoder": self.bundle.encoder,
                "feature_spec": deepcopy(self.feature_spec)}


def _signature(*paths: Path) -> tuple:
    stats = [p.stat() for p in paths]
    return tuple((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in stats)


def model_files(name: str, board_size: str) -> ModelFiles | None:
    if name not in RL_LABELS:
        return None
    if board_size not in CONFIGS:
        raise ModelUnavailable("Bu tahta boyutu için model yok.")
    directory = MODEL_ROOT / name / board_size
    path, manifest = directory / "final-best.pt", directory / "manifest.json"
    try:
        return ModelFiles(name, board_size, path, manifest, _signature(path, manifest))
    except OSError as error:
        raise ModelUnavailable(f"Checkpoint veya manifest okunamıyor: {directory.parent.name}/{board_size}.") from error


@st.cache_resource(max_entries=6, show_spinner=False)
def load_demo_model(files: ModelFiles) -> DemoModel:
    """Share only the frozen network. Agents and encoders belong to individual games."""
    try:
        import torch
        from amiral_batti.rl.checkpoint import load_model_bundle
        from amiral_batti.rl.csp_features import encoder_metadata
        from amiral_batti.rl.encoder import HYBRID_ENCODER, NORMAL_ENCODER, feature_dimensions
    except (ImportError, OSError) as error:
        raise ModelUnavailable("RL ajanı için CPU PyTorch gerekiyor. CPU Dev Container profilini kontrol edin.") from error

    try:
        manifest = json.loads(files.manifest.read_text(encoding="utf-8"))
        entry, = (row for row in manifest["checkpoints"] if row["file"] == files.checkpoint.name)
        data = files.checkpoint.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != entry["sha256"] or len(data) != entry["bytes"]:
            raise ModelUnavailable("Checkpoint boyutu veya SHA-256 değeri manifestle eşleşmiyor.")
        encoder = HYBRID_ENCODER if files.name == "hybrid_dqn" else NORMAL_ENCODER
        feature_spec = encoder_metadata(encoder)
        if encoder == HYBRID_ENCODER and entry.get("feature_spec") != feature_spec:
            raise ModelUnavailable("Manifestteki hibrit CSP profili desteklenmiyor.")
        # The existing loader preserves the process-wide CPU RNG during network construction.
        with _LOAD_LOCK:
            bundle = load_model_bundle(files.checkpoint, board_size=files.board_size, device="cpu")
        if _signature(files.checkpoint, files.manifest) != files.signature:
            raise ModelUnavailable("Model yüklenirken dosyalar değişti. Yeniden deneyin.")
        model = bundle.model
        width = HIDDEN_WIDTHS[files.board_size]
        if (bundle.encoder != encoder or tuple(model.hidden_sizes) != (width, width)
                or (model.input_dim, model.num_actions) != feature_dimensions(files.board_size, encoder)):
            raise ModelUnavailable("Model mimarisi, encoder veya tahta boyutu seçime uymuyor.")
        if not all(torch.isfinite(value).all().item() for value in model.state_dict().values()):
            raise ModelUnavailable("Checkpoint sonlu olmayan ağırlık içeriyor.")
        model.eval().requires_grad_(False)
    except ModelUnavailable:
        raise
    except Exception as error:
        _LOG.warning("Could not load %s for %s", files.name, files.board_size, exc_info=True)
        raise ModelUnavailable("Checkpoint veya manifest bozuk ya da desteklenmeyen biçimde.") from error
    return DemoModel(bundle, f"models/{files.name}/{files.board_size}/{files.checkpoint.name}", digest, feature_spec)


def make_game_agent(name: str, release: DemoModel | None) -> Agent:
    if release is None:
        if name in RL_LABELS:
            raise ModelUnavailable("Önce yayımlanmış modeli yükleyin.")
        return make_agent(name)
    if name == "hybrid_dqn":
        from amiral_batti.agents.hybrid_dqn import HybridDQNAgent

        return HybridDQNAgent(release.bundle, capture_decisions=True)
    if name == "masked_dqn":
        from amiral_batti.agents.dqn import MaskedDQNAgent

        return MaskedDQNAgent(release.bundle.model, capture_decisions=True)
    raise ValueError(f"Klasik ajan için model beklenmiyor: {name}")


def select_game_models(
    state_key: str, size: str, *names: str
) -> tuple[tuple[ModelFiles | None, ...], tuple[DemoModel | None, ...]]:
    """Validate all requested models before a page can render active game controls."""
    files = []
    releases = []
    for name in names:
        try:
            selection = model_files(name, size)
            files.append(selection)
            releases.append(load_demo_model(selection) if selection is not None else None)
        except ModelUnavailable as error:
            st.session_state.pop(state_key, None)
            st.session_state.pop(f"{state_key}_key", None)
            st.error(f"{RL_LABELS[name]} · {size.replace('x', '×')} — {error}")
            st.button("Yeniden dene", key=f"{state_key}_retry_model")
            st.stop()
    return tuple(files), tuple(releases)
