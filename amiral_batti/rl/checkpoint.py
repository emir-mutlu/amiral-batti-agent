"""Save portable DQN weights and resumable episode-boundary snapshots."""

from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from ..config import get_config
from ..observation import Observation
from .device import resolve_device
from .encoder import encode_observation
from .network import DEFAULT_HIDDEN_SIZES, QNetwork, normalize_hidden_sizes
from .training import TrainingConfig, TrainingState, create_training_state, epsilon_at_step

_SCHEMA = 1
_COUNTERS = (
    "episodes", "env_steps", "completed_shots", "completed_reward", "loss_sum", "training_seconds",
    "validation_seconds", "recent_shots", "last_eval_step", "validations_without_improvement",
)


def _atomic_save(path: Path, payload: dict) -> None:
    path = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
            temporary = Path(file.name)
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read(path: Path, kind: str) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != _SCHEMA or payload.get("kind") != kind:
        raise ValueError(f"{kind} checkpoint türü veya şema sürümü geçersiz.")
    fields = (
        {"board_size", "dimensions", "weights", "metadata"} if kind == "model" else {
            "config", "device", "online", "target", "optimizer", "optimizer_steps", "replay", "policy_rng",
            "torch_rng", "cuda_rng", "counters", "next_epsilon", "best", "best_weights",
        }
    )
    if not fields <= payload.keys():
        raise ValueError(f"{kind} checkpoint zorunlu alanları eksik.")
    return payload


def _validate_weights(model: QNetwork, weights: dict) -> None:
    expected = model.state_dict()
    if not isinstance(weights, dict) or weights.keys() != expected.keys():
        raise ValueError("Checkpoint model parametreleri eşleşmiyor.")
    for name, reference in expected.items():
        value = weights[name]
        if (not isinstance(value, torch.Tensor) or value.shape != reference.shape
                or value.dtype != reference.dtype or value.layout != torch.strided):
            raise ValueError(f"Checkpoint tensör biçimi geçersiz: {name}")


def _dimensions(board_size: str) -> tuple[int, int]:
    game = get_config(board_size)
    features, _ = encode_observation(Observation(game.size, game.ship_lengths))
    return features.numel(), game.num_cells


def save_model_checkpoint(
    path: Path, model: QNetwork, board_size: str, *, weights: dict | None = None, metadata: dict | None = None,
) -> None:
    dims = _dimensions(board_size)
    if dims != (model.input_dim, model.num_actions):
        raise ValueError("Checkpoint modeli tahta boyutuyla eşleşmiyor.")
    weights = model.state_dict() if weights is None else weights
    _validate_weights(model, weights)
    _atomic_save(path, {
        "schema": _SCHEMA, "kind": "model", "board_size": board_size,
        "dimensions": dims, "hidden_sizes": model.hidden_sizes,
        "weights": {name: value.detach().cpu() for name, value in weights.items()},
        "metadata": metadata or {},
    })


def load_model_checkpoint(
    path: Path, *, device: str | torch.device = "cpu", board_size: str | None = None,
) -> QNetwork:
    payload = _read(path, "model")
    stored_board = payload.get("board_size")
    if not isinstance(stored_board, str) or (board_size is not None and board_size != stored_board):
        raise ValueError("Checkpoint tahta boyutu eşleşmiyor.")
    dims = _dimensions(stored_board)
    if payload.get("dimensions") != dims:
        raise ValueError("Checkpoint model boyutları geçersiz.")
    with torch.random.fork_rng(devices=[]):
        model = QNetwork(*dims, hidden_sizes=normalize_hidden_sizes(payload.get("hidden_sizes", DEFAULT_HIDDEN_SIZES)))
    _validate_weights(model, payload.get("weights"))
    model.load_state_dict(payload["weights"])
    return model.to(resolve_device(device) if isinstance(device, str) else device).eval()


def save_resume_checkpoint(path: Path, config: TrainingConfig, state: TrainingState) -> None:
    if not state.at_boundary:
        raise ValueError("Resume checkpoint yalnız episode sınırında yazılabilir.")
    trainer = state.trainer
    if config.hidden_sizes != trainer.online_network.hidden_sizes:
        raise ValueError("Resume config ağın hidden_sizes ayarıyla eşleşmiyor.")
    _atomic_save(path, {
        "schema": _SCHEMA, "kind": "resume", "config": asdict(config), "device": str(trainer.device),
        "online": trainer.online_network.state_dict(), "target": trainer.target_network.state_dict(),
        "optimizer": trainer.optimizer.state_dict(), "optimizer_steps": state.optimizer_steps,
        "replay": state.replay.state_dict(), "policy_rng": state.policy_rng.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(trainer.device) if trainer.device.type == "cuda" else None,
        "counters": {name: getattr(state, name) for name in _COUNTERS},
        "next_epsilon": epsilon_at_step(config, state.env_steps),
        "best": state.best, "best_weights": state.best_weights,
    })


def read_resume_config(path: Path) -> TrainingConfig:
    return TrainingConfig(**_read(path, "resume")["config"])


def _validate_adam(trainer: DQNTrainer, optimizer: dict, steps: int) -> None:
    parameters = list(trainer.online_network.parameters())
    groups, values = optimizer["param_groups"], optimizer["state"]
    if len(groups) != 1 or len(groups[0]["params"]) != len(parameters):
        raise ValueError("Checkpoint optimizer parametre grubu geçersiz.")
    ids = groups[0]["params"]
    if len(set(ids)) != len(ids) or values.keys() != (set(ids) if steps else set()):
        raise ValueError("Checkpoint Adam durum alanları geçersiz.")
    for key, parameter in zip(ids, parameters):
        if key not in values:
            continue
        slots = values[key]
        for field in ("exp_avg", "exp_avg_sq"):
            tensor = slots.get(field)
            if not isinstance(tensor, torch.Tensor) or tensor.shape != parameter.shape or tensor.dtype != parameter.dtype:
                raise ValueError("Checkpoint Adam moment tensörleri geçersiz.")
        step = slots.get("step")
        if not isinstance(step, torch.Tensor) or step.ndim != 0 or step.item() != steps:
            raise ValueError("Checkpoint Adam adım sayacı geçersiz.")


def load_resume_checkpoint(path: Path, config: TrainingConfig | None = None) -> tuple[TrainingConfig, TrainingState]:
    payload = _read(path, "resume")
    saved_config = TrainingConfig(**payload["config"])
    config = saved_config if config is None else config
    saved = asdict(saved_config)
    for name, value in asdict(config).items():
        if name not in {"episodes", "max_env_steps", "device"} and value != saved[name]:
            raise ValueError(f"Resume için {name} ayarı değiştirilemez.")
    state = create_training_state(config)
    trainer = state.trainer
    if str(trainer.device) != payload.get("device"):
        raise ValueError("Resume için checkpoint ile aynı gerçek cihaz kullanılmalıdır.")
    counters, steps = payload["counters"], payload["optimizer_steps"]
    if not isinstance(counters, dict) or counters.keys() != set(_COUNTERS) or any(
        type(value) is not int or value < 0 for value in (counters["episodes"], counters["env_steps"], steps)
    ):
        raise ValueError("Resume sayaçları geçersiz.")
    if (counters["episodes"] > config.episodes or steps > counters["env_steps"]
            or (config.max_env_steps is not None and counters["env_steps"] > config.max_env_steps)
            or payload["next_epsilon"] != epsilon_at_step(config, counters["env_steps"])):
        raise ValueError("Resume bütçesi veya epsilon sayacı eşleşmiyor.")
    for network, weights in ((trainer.online_network, payload["online"]), (trainer.target_network, payload["target"])):
        _validate_weights(network, weights)
        network.load_state_dict(weights)
    if (payload["best"] is None) != (payload["best_weights"] is None):
        raise ValueError("Resume en iyi model kaydı eksik.")
    if payload["best_weights"] is not None:
        if not isinstance(payload["best"], dict) or not {
            "episode", "env_steps", "mean_shots", "completion_rate",
        } <= payload["best"].keys():
            raise ValueError("Resume en iyi model skoru geçersiz.")
        _validate_weights(trainer.online_network, payload["best_weights"])
    _validate_adam(trainer, payload["optimizer"], steps)
    trainer.optimizer.load_state_dict(payload["optimizer"])
    trainer.update_count = steps
    state.replay.load_state_dict(payload["replay"])
    state.policy_rng.setstate(payload["policy_rng"])
    for name in _COUNTERS:
        setattr(state, name, counters[name])
    state.best, state.best_weights = payload["best"], payload["best_weights"]
    torch.set_rng_state(payload["torch_rng"])
    if trainer.device.type == "cuda":
        torch.cuda.set_rng_state(payload["cuda_rng"], trainer.device)
    return config, state
