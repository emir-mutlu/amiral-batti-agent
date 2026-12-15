"""Run masked DQN training and evaluation with separate random streams."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from random import Random
from time import perf_counter

import torch

from ..config import get_config
from ..generator import board_seed
from .csp_features import HybridObservationEncoder
from .device import resolve_device
from .encoder import ENCODERS, HYBRID_ENCODER, NORMAL_ENCODER, encode_observation, feature_dimensions
from .environment import BattleshipEnv
from .network import DEFAULT_HIDDEN_SIZES, QNetwork, normalize_hidden_sizes
from .policy import select_action
from .replay_buffer import ReplayBuffer, Transition
from .trainer import DQNTrainer

_HYBRID_WIDTHS = {6: 64, 8: 128, 10: 256}


@dataclass(frozen=True)
class TrainingConfig:
    board_size: str = "6x6"
    episodes: int = 1000
    device: str = "cpu"
    learning_rate: float = 1e-3
    gamma: float = 1.0
    batch_size: int = 64
    replay_capacity: int = 20_000
    replay_warmup: int = 512
    train_every: int = 4
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 20_000
    target_sync_interval: int = 100
    max_shots: int | None = None
    max_env_steps: int | None = None
    seed: int = 2026
    eval_seed: int = 9126
    test_seed: int = 14226
    eval_episodes: int = 100
    eval_every: int = 100
    eval_every_steps: int | None = None
    early_stopping_patience: int = 0
    max_grad_norm: float | None = None
    hidden_sizes: tuple[int, int] | None = None
    encoder: str = NORMAL_ENCODER

    def __post_init__(self) -> None:
        if self.encoder not in ENCODERS:
            raise ValueError(f"Bilinmeyen encoder: {self.encoder!r}")
        game = get_config(self.board_size)
        sizes = self.hidden_sizes
        if sizes is None:
            width = _HYBRID_WIDTHS[game.size]
            sizes = (width, width) if self.encoder == HYBRID_ENCODER else DEFAULT_HIDDEN_SIZES
        object.__setattr__(self, "hidden_sizes", normalize_hidden_sizes(sizes))
        positive = (
            self.episodes, self.batch_size, self.replay_capacity, self.train_every,
            self.epsilon_decay_steps, self.target_sync_interval, self.eval_episodes, self.eval_every,
        )
        nonnegative = (self.replay_warmup, self.early_stopping_patience, self.seed, self.eval_seed, self.test_seed)
        if any(type(value) is not int or value <= 0 for value in positive):
            raise ValueError("Eğitim ve değerlendirme aralıkları pozitif tam sayı olmalıdır.")
        if any(type(value) is not int or value < 0 for value in nonnegative):
            raise ValueError("Warm-up, erken durdurma ve tohumlar negatif olmayan tam sayı olmalıdır.")
        for value in (self.max_shots, self.max_env_steps, self.eval_every_steps):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError("İsteğe bağlı atış bütçesi ve değerlendirme aralığı pozitif olmalıdır.")
        if self.max_shots is not None and self.max_shots > game.num_cells:
            raise ValueError("Episode atış bütçesi tahta hücre sayısını aşamaz.")
        if self.batch_size > self.replay_capacity:
            raise ValueError("Batch boyutu replay kapasitesini aşamaz.")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Epsilon değerleri 0 <= end <= start <= 1 koşulunu sağlamalıdır.")
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("Cihaz cpu, cuda veya auto olmalıdır.")
        if not 0 <= self.gamma <= 1 or not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Gamma veya öğrenme oranı geçersiz.")
        if self.max_grad_norm is not None and (
            isinstance(self.max_grad_norm, bool) or not isfinite(self.max_grad_norm) or self.max_grad_norm <= 0
        ):
            raise ValueError("max_grad_norm pozitif ve sonlu olmalıdır.")


@dataclass
class TrainingState:
    """Keep learner state and the counters needed at episode boundaries."""

    trainer: DQNTrainer
    replay: ReplayBuffer
    policy_rng: Random
    episodes: int = 0
    env_steps: int = 0
    completed_shots: int = 0
    completed_reward: float = 0.0
    loss_sum: float = 0.0
    training_seconds: float = 0.0
    validation_seconds: float = 0.0
    recent_shots: list[int] = field(default_factory=list)
    best: dict | None = None
    best_weights: dict[str, torch.Tensor] | None = None
    last_eval_step: int = -1
    validations_without_improvement: int = 0
    at_boundary: bool = True
    stop_reason: str = ""
    encoder: str = NORMAL_ENCODER
    csp_metrics: dict | None = None

    @property
    def optimizer_steps(self) -> int:
        return self.trainer.update_count


def epsilon_at_step(config: TrainingConfig, env_steps: int) -> float:
    if env_steps < config.replay_warmup:
        return 1.0
    elapsed = env_steps - config.replay_warmup
    if elapsed >= config.epsilon_decay_steps:
        return config.epsilon_end
    progress = elapsed / config.epsilon_decay_steps
    return config.epsilon_start + progress * (config.epsilon_end - config.epsilon_start)


def seed_manifest(board_size: str, seed: int, count: int, split: str) -> tuple[str, ...]:
    """Share board seeds with evaluators and classic-agent comparisons."""
    if split not in ("train", "validation", "test"):
        raise ValueError("Tohum grubu train, validation veya test olmalıdır.")
    game = get_config(board_size)
    return tuple(f"{split}:{board_seed(seed, game, index)}" for index in range(count))


def create_training_state(config: TrainingConfig) -> TrainingState:
    device = resolve_device(config.device)
    input_dim, num_actions = feature_dimensions(config.board_size, config.encoder)
    model_seed = Random(f"model:{config.seed}").getrandbits(63)
    with torch.random.fork_rng(devices=[]):
        generator = torch.Generator(device="cpu").manual_seed(model_seed)
        torch.set_rng_state(generator.get_state())
        network = QNetwork(input_dim, num_actions, config.hidden_sizes)
    trainer = DQNTrainer(
        network, device=device, gamma=config.gamma, learning_rate=config.learning_rate,
        target_sync_interval=config.target_sync_interval, max_grad_norm=config.max_grad_norm,
    )
    replay = ReplayBuffer(
        config.replay_capacity, network.input_dim, network.num_actions, rng=Random(f"replay:{config.seed}"),
    )
    return TrainingState(trainer, replay, Random(f"policy:{config.seed}"), encoder=config.encoder)


@torch.no_grad()
def evaluate_model(
    model: QNetwork, board_size: str, seeds: tuple[str, ...], *, max_shots: int | None = None,
    encoder: HybridObservationEncoder | None = None,
) -> list[dict]:
    """Play a fixed manifest without sampling from training RNGs."""
    if not seeds:
        raise ValueError("Değerlendirme manifesti boş olamaz.")
    feature_mode = NORMAL_ENCODER if encoder is None else HYBRID_ENCODER
    if (model.input_dim, model.num_actions) != feature_dimensions(board_size, feature_mode):
        raise ValueError("Değerlendirme encoder boyutları ağla eşleşmiyor.")
    encode = encode_observation if encoder is None else encoder
    env = BattleshipEnv(get_config(board_size), max_shots=max_shots)
    rng = Random(0)
    was_training = model.training
    model.eval()
    rows = []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            total_reward = 0.0
            while True:
                features, mask = encode(observation)
                action = select_action(model, features, mask, epsilon=0.0, rng=rng)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                if terminated or truncated:
                    rows.append({
                        "seed": seed, "shots": info["shots"], "reward": total_reward,
                        "terminated": terminated, "truncated": truncated,
                    })
                    break
    finally:
        model.train(was_training)
    return rows


def validation_rank(score: dict) -> tuple[float, float]:
    return score["completion_rate"], -score["mean_shots"]


def record_validation(state: TrainingState, episode: int, rows: list[dict]) -> bool:
    """Update best weights only on a strict lexicographic improvement."""
    score = {
        "episode": episode, "env_steps": state.env_steps,
        "mean_shots": sum(row["shots"] for row in rows) / len(rows),
        "completion_rate": sum(row["terminated"] for row in rows) / len(rows),
    }
    state.last_eval_step = state.env_steps
    if state.best is not None and validation_rank(score) <= validation_rank(state.best):
        state.validations_without_improvement += 1
        return False
    state.best_weights = {
        name: weight.detach().cpu().clone() for name, weight in state.trainer.online_network.state_dict().items()
    }
    state.best = score
    state.validations_without_improvement = 0
    return True


def run_training(
    config: TrainingConfig,
    state: TrainingState | None = None,
    *,
    validate: bool = True,
    on_episode=None,
    on_validation=None,
    stop_requested=None,
) -> TrainingState:
    """Run training until the episode budget, step budget, or a boundary stop."""
    state = create_training_state(config) if state is None else state
    if not state.at_boundary:
        raise ValueError("Eğitim yalnız episode sınırından devam edebilir.")
    if state.encoder != config.encoder:
        raise ValueError("Eğitim encoder ayarı mevcut durumla eşleşmiyor.")
    game = get_config(config.board_size)
    env = BattleshipEnv(game, max_shots=config.max_shots)
    validation_seeds = seed_manifest(config.board_size, config.eval_seed, config.eval_episodes, "validation")
    state.stop_reason = ""
    hybrid = HybridObservationEncoder() if config.encoder == HYBRID_ENCODER else None
    evaluation_encoder = HybridObservationEncoder() if hybrid is not None and validate else None
    encode = encode_observation if hybrid is None else hybrid
    evaluation_options = {"encoder": evaluation_encoder} if evaluation_encoder is not None else {}

    def validation(episode: int) -> None:
        started = perf_counter()
        rows = evaluate_model(
            state.trainer.online_network, config.board_size, validation_seeds, max_shots=config.max_shots,
            **evaluation_options,
        )
        improved = record_validation(state, episode, rows)
        if improved:
            state.best["hyperparameters"] = asdict(config)
        state.validation_seconds += perf_counter() - started
        if on_validation is not None:
            on_validation(state, episode, rows, improved)

    def step_budget_reached() -> bool:
        return config.max_env_steps is not None and state.env_steps >= config.max_env_steps

    while state.episodes < config.episodes and not step_budget_reached():
        if stop_requested is not None and stop_requested():
            state.stop_reason = "interrupted"
            break
        episode = state.episodes + 1
        state.at_boundary = False
        started = perf_counter()
        seed = f"train:{board_seed(config.seed, game, episode - 1)}"
        observation, _ = env.reset(seed=seed)
        features, mask = encode(observation)
        shots, reward_sum, losses = 0, 0.0, []
        epsilon_start = epsilon_at_step(config, state.env_steps)
        elapsed = 0.0
        while True:
            epsilon = epsilon_at_step(config, state.env_steps)
            action = select_action(state.trainer.online_network, features, mask, epsilon=epsilon, rng=state.policy_rng)
            observation, reward, terminated, truncated, _ = env.step(action)
            next_features, next_mask = encode(observation)
            state.replay.push(Transition(
                features, action, reward, next_features, terminated, truncated, next_mask, action_mask=mask,
            ))
            shots += 1
            reward_sum += reward
            state.env_steps += 1
            if (state.env_steps >= config.replay_warmup and len(state.replay) >= config.batch_size
                    and state.env_steps % config.train_every == 0):
                loss = state.trainer.train_step(state.replay.sample(config.batch_size))
                state.loss_sum += loss
                losses.append(loss)
            features, mask = next_features, next_mask

            if validate and config.eval_every_steps is not None and (
                state.env_steps % config.eval_every_steps == 0 or step_budget_reached()
            ):
                elapsed += perf_counter() - started
                validation(episode)
                started = perf_counter()
            if terminated or truncated or step_budget_reached():
                break

        elapsed += perf_counter() - started
        state.training_seconds += elapsed
        partial = not (terminated or truncated)
        state.at_boundary = not partial
        interrupted = stop_requested is not None and stop_requested()
        if not partial:
            state.episodes += 1
            state.completed_shots += shots
            state.completed_reward += reward_sum
            state.recent_shots = (state.recent_shots + [shots])[-20:]
            if validate and config.eval_every_steps is None and (
                episode % config.eval_every == 0
                or (state.best is None and (episode == config.episodes or step_budget_reached() or interrupted))
            ):
                validation(episode)

        patience = config.early_stopping_patience
        if interrupted or (stop_requested is not None and stop_requested()):
            state.stop_reason = "interrupted"
        elif validate and patience and state.validations_without_improvement >= patience:
            state.stop_reason = "early_stopping"
        elif step_budget_reached():
            state.stop_reason = "step_budget"
        elif state.episodes >= config.episodes:
            state.stop_reason = "episode_budget"
        if on_episode is not None:
            on_episode(state, {
                "episode": episode, "seed": seed, "shots": shots, "reward": reward_sum,
                "mean_loss": sum(losses) / len(losses) if losses else None,
                "epsilon_start": epsilon_start, "epsilon_end": epsilon,
                "terminated": terminated, "truncated": truncated, "partial": partial,
                "env_steps": state.env_steps, "optimizer_steps": state.optimizer_steps,
                "seconds": elapsed, "steps_per_second": shots / elapsed if elapsed else 0.0,
            })
        if state.stop_reason:
            break
    if not state.stop_reason:
        state.stop_reason = "step_budget" if step_budget_reached() else "episode_budget"
    state.csp_metrics = None if hybrid is None else {
        "scope": "current run_training invocation",
        "training": hybrid.provider.metrics(),
        "validation": evaluation_encoder.provider.metrics() if evaluation_encoder is not None else None,
    }
    return state
