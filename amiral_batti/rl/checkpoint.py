"""Save portable DQN weights and resumable episode-boundary snapshots."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .csp_features import encoder_metadata
from .device import resolve_device
from .encoder import HYBRID_ENCODER, NORMAL_ENCODER, feature_dimensions
from .network import DEFAULT_HIDDEN_SIZES, QNetwork, normalize_hidden_sizes
from .training import TrainingConfig, TrainingState, create_training_state, epsilon_at_step

_NORMAL_SCHEMA = 1
_HYBRID_SCHEMA = 2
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
    if (not isinstance(payload, dict) or type(payload.get("schema")) is not int
            or payload["schema"] not in (_NORMAL_SCHEMA, _HYBRID_SCHEMA) or payload.get("kind") != kind):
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


def _read_encoder(payload: dict) -> str:
    if payload["schema"] == _NORMAL_SCHEMA:
        if "feature_spec" in payload:
            raise ValueError("Normal checkpoint şemasında feature_spec beklenmiyor.")
        return NORMAL_ENCODER
    if payload.get("feature_spec") != encoder_metadata(HYBRID_ENCODER):
        raise ValueError("Hibrit checkpoint encoder profili geçersiz veya desteklenmiyor.")
    config = payload if payload["kind"] == "model" else payload["config"]
    if not isinstance(config, dict) or config.get("hidden_sizes") is None:
        raise ValueError("Hibrit checkpoint hidden_sizes alanı eksik.")
    return HYBRID_ENCODER


def _checkpoint_format(encoder: str) -> dict:
    spec = encoder_metadata(encoder)
    if encoder == NORMAL_ENCODER:
        return {"schema": _NORMAL_SCHEMA}
    return {"schema": _HYBRID_SCHEMA, "feature_spec": spec}


@dataclass(frozen=True)
class DQNModelBundle:
    model: QNetwork
    board_size: str
    encoder: str


def save_model_checkpoint(
    path: Path, model: QNetwork, board_size: str, *, weights: dict | None = None, metadata: dict | None = None,
    encoder: str = NORMAL_ENCODER,
) -> None:
    dims = feature_dimensions(board_size, encoder)
    if dims != (model.input_dim, model.num_actions):
        raise ValueError("Checkpoint modeli tahta boyutuyla eşleşmiyor.")
    weights = model.state_dict() if weights is None else weights
    _validate_weights(model, weights)
    _atomic_save(path, {
        **_checkpoint_format(encoder), "kind": "model", "board_size": board_size,
        "dimensions": dims, "hidden_sizes": model.hidden_sizes,
        "weights": {name: value.detach().cpu() for name, value in weights.items()},
        "metadata": metadata or {},
    })


def load_model_checkpoint(
    path: Path, *, device: str | torch.device = "cpu", board_size: str | None = None,
) -> QNetwork:
    return _load_model_bundle(path, device=device, board_size=board_size, normal_only=True).model


def load_model_bundle(
    path: Path, *, device: str | torch.device = "cpu", board_size: str | None = None,
) -> DQNModelBundle:
    """Load model weights along with the validated encoder contract."""
    return _load_model_bundle(path, device=device, board_size=board_size, normal_only=False)


def _load_model_bundle(
    path: Path, *, device: str | torch.device, board_size: str | None, normal_only: bool,
) -> DQNModelBundle:
    payload = _read(path, "model")
    encoder = _read_encoder(payload)
    if normal_only and encoder != NORMAL_ENCODER:
        raise ValueError("Hibrit checkpoint için load_model_bundle kullanılmalıdır.")
    stored_board = payload.get("board_size")
    if not isinstance(stored_board, str) or (board_size is not None and board_size != stored_board):
        raise ValueError("Checkpoint tahta boyutu eşleşmiyor.")
    dims = feature_dimensions(stored_board, encoder)
    if payload.get("dimensions") != dims:
        raise ValueError("Checkpoint model boyutları geçersiz.")
    with torch.random.fork_rng(devices=[]):
        model = QNetwork(*dims, hidden_sizes=normalize_hidden_sizes(payload.get("hidden_sizes", DEFAULT_HIDDEN_SIZES)))
    _validate_weights(model, payload.get("weights"))
    model.load_state_dict(payload["weights"])
    model.to(resolve_device(device) if isinstance(device, str) else device).eval()
    return DQNModelBundle(model, stored_board, encoder)


def save_resume_checkpoint(path: Path, config: TrainingConfig, state: TrainingState) -> None:
    if not state.at_boundary:
        raise ValueError("Resume checkpoint yalnız episode sınırında yazılabilir.")
    trainer = state.trainer
    if config.hidden_sizes != trainer.online_network.hidden_sizes:
        raise ValueError("Resume config ağın hidden_sizes ayarıyla eşleşmiyor.")
    model = trainer.online_network
    if (config.encoder != state.encoder or (model.input_dim, model.num_actions)
            != feature_dimensions(config.board_size, config.encoder)):
        raise ValueError("Resume encoder ayarı veya model boyutları eşleşmiyor.")
    saved_config = asdict(config)
    if config.encoder == NORMAL_ENCODER:
        saved_config.pop("encoder")
    _atomic_save(path, {
        **_checkpoint_format(config.encoder), "kind": "resume", "config": saved_config, "device": str(trainer.device),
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
    return _resume_config(_read(path, "resume"))


def _resume_config(payload: dict) -> TrainingConfig:
    encoder = _read_encoder(payload)
    if not isinstance(payload["config"], dict):
        raise ValueError("Resume config alanı geçersiz.")
    config = TrainingConfig(**payload["config"])
    if config.encoder != encoder:
        raise ValueError("Resume encoder ayarı checkpoint şemasıyla eşleşmiyor.")
    return config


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
    saved_config = _resume_config(payload)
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
