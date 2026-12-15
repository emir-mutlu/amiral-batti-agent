"""Deney altyapısı: aynı tahtalarda çok sayıda oyun, metrikler ve özet tablolar.

Deney tasarımı (bkz. ``docs/05_degerlendirme_metrikleri.md``):

* Her tahta boyutu için ``n`` tahta sabit tohumlarla üretilir
  (``2026:10x10:0``, ``2026:10x10:1``, ...).
* **Bütün ajanlar aynı tahtalarda oynar** (eşleştirilmiş tasarım); böylece ajanlar
  arasındaki fark tahta şansından değil yöntemden gelir.
* Ajanın rastgele sayı üreteci her oyunda ``tahta_tohumu:ajan_adı`` ile yeniden
  tohumlanır; tek bir oyun bile ayrı olarak tekrar üretilebilir.
* Her oyun için atış sayısı ve atış başına karar süresi (ms) kaydedilir.
"""

from __future__ import annotations

import csv
import math
import random
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .agents import make_agent
from .board import Board
from .config import GameConfig
from .game import GameSession
from .generator import DEFAULT_BASE_SEED, PLACEMENT_METHODS, board_seed
from .recording import GameRecord


@dataclass
class GameRow:
    """Tek bir oyunun sonucu (CSV'de bir satır)."""

    config: str
    game: int
    board_seed: str
    agent: str
    shots: int
    total_time_ms: float
    mean_time_ms: float
    max_time_ms: float


@dataclass
class SummaryRow:
    """Bir (tahta, ajan) çifti için özet istatistikler."""

    config: str
    agent: str
    games: int
    mean: float
    std: float
    ci95: float          # ortalamanın %95 güven aralığı yarı genişliği (1.96 * std / sqrt(n))
    median: float
    min: int
    p10: float
    p90: float
    max: int
    mean_ms_per_shot: float


AgentSpec = "str | tuple[str, str, dict]"
"""Ajan tanımı: kayıtlı ad (``"probabilistic"``) ya da ``(etiket, kayıtlı ad, ayarlar)``,
ör. ``("probabilistic_N100", "probabilistic", {"n_samples": 100})``. Ayarlı ajanlar örnek sayısı
deneyi gibi aynı ajanın farklı ayarlarla karşılaştırıldığı deneyler içindir."""


def build_agent(spec) -> object:
    """Bir ajan tanımından ajan üretir (bkz. ``AgentSpec``)."""
    if isinstance(spec, str):
        return make_agent(spec)
    label, base, options = spec
    agent = make_agent(base)
    if options:
        agent = type(agent)(name=label, **options)
    else:
        agent.name = label
    return agent


def spec_label(spec) -> str:
    return spec if isinstance(spec, str) else spec[0]


def run_agent_game(agent, size, placements, agent_seed):
    """Use a fresh board and reset the agent for each independent game."""
    session = GameSession(agent, Board(size, placements), agent_seed=agent_seed)
    return session, session.run()


def run_experiment(config: GameConfig, agent_names: Sequence, n_games: int = 1000,
                   base_seed: int = DEFAULT_BASE_SEED, record_dir: str | Path | None = None,
                   record_games: int = 0, progress: bool = False,
                   agent_factory: Callable[[str], object] | None = None, start: int = 0,
                   placement: str = "uniform") -> list[GameRow]:
    """``config`` tahtalarında ``agent_names`` ajanlarını ``n_games`` oyunda çalıştırır.

    ``agent_names`` kayıtlı adlar ya da ``AgentSpec`` tanımlarıdır. ``start`` verilirse
    ``start``. tahtadan başlanır (paralel çalıştırmada her işçi bir dilimi oynar).
    ``record_dir`` ve ``record_games`` verilirse ilk ``record_games`` oyun JSON olarak kaydedilir.
    ``placement``: tahta üretim yöntemi (``generator.PLACEMENT_METHODS``); projenin bütün deneyleri
    ``"uniform"`` kullanır, ``"sequential"`` yalnızca DataGenetics karşılaştırması içindir.
    """
    factory = agent_factory or build_agent
    place = PLACEMENT_METHODS[placement]
    agents = {spec_label(spec): factory(spec) for spec in agent_names}
    rows: list[GameRow] = []
    t0 = time.perf_counter()
    for index in range(start, start + n_games):
        seed = board_seed(base_seed, config, index)
        placements = place(config.size, config.ship_lengths, random.Random(seed))
        for name, agent in agents.items():
            session, result = run_agent_game(agent, config.size, placements, f"{seed}:{name}")
            rows.append(GameRow(config.name, index, seed, name, result.shots,
                                result.total_time_ms, result.mean_time_ms, result.max_time_ms))
            if record_dir is not None and index < record_games:
                record = GameRecord.from_session(session, board_seed=seed, config=config.name)
                record.save(Path(record_dir) / f"{config.name}_{name}_oyun{index:04d}.json")
        done = index - start + 1
        if progress and done % max(1, n_games // 10) == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {config.name}: {done}/{n_games} oyun ({elapsed:.1f} sn)", file=sys.stderr)
    return rows


def _run_chunk(args) -> list[GameRow]:
    config_name, agents, start, count, base_seed, placement, factory = args
    from .config import get_config
    return run_experiment(get_config(config_name), agents, n_games=count, base_seed=base_seed, start=start,
                          placement=placement, agent_factory=factory)


def run_experiment_parallel(config: GameConfig, agent_names: Sequence, n_games: int = 1000,
                            base_seed: int = DEFAULT_BASE_SEED, workers: int | None = None,
                            chunk_size: int | None = None, progress: bool = False,
                            start: int = 0, placement: str = "uniform",
                            agent_factory: Callable | None = None) -> list[GameRow]:
    """``run_experiment`` ile aynı sonucu, oyunları işlemcilere bölerek daha hızlı üretir.

    Her oyunun tahtası ve ajan tohumu oyun numarasından türediği için sonuçlar sıralı
    çalıştırmayla birebir aynıdır (testlerde doğrulanır). Windows'ta çağıran betik
    ``if __name__ == "__main__":`` koruması içinde olmalıdır.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    chunk_size = chunk_size or max(1, math.ceil(n_games / (workers * 4)))
    jobs = [(config.name, list(agent_names), start + s, min(chunk_size, n_games - s), base_seed, placement, agent_factory)
            for s in range(0, n_games, chunk_size)]
    rows: list[GameRow] = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_chunk, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            rows.extend(future.result())
            if progress:
                print(f"  {config.name}: {done}/{len(jobs)} parça ({time.perf_counter() - t0:.0f} sn)",
                      file=sys.stderr)
    order = {spec_label(spec): i for i, spec in enumerate(agent_names)}
    rows.sort(key=lambda r: (r.game, order.get(r.agent, 0)))
    return rows


# --------------------------------------------------------------------------- özetler
def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Doğrusal enterpolasyonlu yüzdelik (numpy'nin varsayılanıyla aynı)."""
    if not sorted_values:
        return float("nan")
    pos = (len(sorted_values) - 1) * q
    low, high = math.floor(pos), math.ceil(pos)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (pos - low)


def summarize(rows: Iterable[GameRow]) -> list[SummaryRow]:
    groups: dict[tuple[str, str], list[GameRow]] = {}
    for row in rows:
        groups.setdefault((row.config, row.agent), []).append(row)
    summary = []
    for (config, agent), group in groups.items():
        shots = sorted(r.shots for r in group)
        n = len(shots)
        std = statistics.stdev(shots) if n > 1 else 0.0
        total_shots = sum(shots)
        total_time = sum(r.total_time_ms for r in group)
        summary.append(SummaryRow(
            config=config, agent=agent, games=n,
            mean=statistics.fmean(shots), std=std, ci95=1.96 * std / math.sqrt(n) if n > 1 else 0.0,
            median=statistics.median(shots), min=shots[0],
            p10=_percentile(shots, 0.10), p90=_percentile(shots, 0.90), max=shots[-1],
            mean_ms_per_shot=total_time / total_shots if total_shots else 0.0,
        ))
    return summary


def shots_by(rows: Iterable[GameRow], config: str, agent: str) -> list[int]:
    """Bir (tahta, ajan) çiftinin oyun sırasına göre atış sayıları."""
    selected = sorted((r for r in rows if r.config == config and r.agent == agent), key=lambda r: r.game)
    return [r.shots for r in selected]


def win_rate(shots_a: Sequence[int], shots_b: Sequence[int]) -> float:
    """İkili karşılaştırmada A'nın kazanma oranı (ayrı tahtalar, eşitlik = yarım galibiyet).

    İki ajan ayrı tahtalarda aynı anda oynar; gemileri daha az atışta bitiren kazanır.
    A'nın her oyunu B'nin her oyunuyla eşleştirilir (bütün n x m çift), yani
    ``P(A < B) + 0.5 * P(A = B)`` tahmin edilir. Bu, rastgele eşleştirmeden daha
    düşük varyanslı bir tahmindir (Mann-Whitney U istatistiği / (n*m)).
    """
    count_a, count_b = Counter(shots_a), Counter(shots_b)
    if not count_a or not count_b:
        raise ValueError("Boş atış listesi.")
    wins = ties = 0
    for value_a, n_a in count_a.items():
        for value_b, n_b in count_b.items():
            if value_a < value_b:
                wins += n_a * n_b
            elif value_a == value_b:
                ties += n_a * n_b
    return (wins + 0.5 * ties) / (len(shots_a) * len(shots_b))


def paired_comparison(shots_a: Sequence[int], shots_b: Sequence[int]) -> dict[str, float]:
    """Aynı tahtalarda oynanan oyunlarda A ile B'nin karşılaştırması."""
    if len(shots_a) != len(shots_b):
        raise ValueError("Eşleştirilmiş karşılaştırma için oyun sayıları eşit olmalı.")
    diffs = [b - a for a, b in zip(shots_a, shots_b)]
    return {
        "mean_saving": statistics.fmean(diffs),               # A'nın B'ye göre ortalama kaç atış daha az
        "a_better": sum(d > 0 for d in diffs) / len(diffs),
        "tie": sum(d == 0 for d in diffs) / len(diffs),
        "b_better": sum(d < 0 for d in diffs) / len(diffs),
    }


def gap_closed(baseline: float, method: float, oracle: float) -> float:
    """Ana yöntemin baseline ile oracle arasındaki farkın ne kadarını kapattığı (0-1).

    ``(baseline - method) / (baseline - oracle)``: 0 = baseline kadar, 1 = oracle kadar iyi.
    """
    if baseline == oracle:
        raise ValueError("Baseline ve oracle eşitse oran tanımsızdır.")
    return (baseline - method) / (baseline - oracle)


# --------------------------------------------------------------------------- dosyalar
def save_rows_csv(rows: Sequence, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Kaydedilecek satır yok.")
    names = [f.name for f in fields(rows[0])]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        for row in rows:
            data = asdict(row)
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in data.items()})
    return path


def load_game_rows(path: str | Path) -> list[GameRow]:
    with Path(path).open(encoding="utf-8") as handle:
        return [GameRow(config=r["config"], game=int(r["game"]), board_seed=r["board_seed"],
                        agent=r["agent"], shots=int(r["shots"]), total_time_ms=float(r["total_time_ms"]),
                        mean_time_ms=float(r["mean_time_ms"]), max_time_ms=float(r["max_time_ms"]))
                for r in csv.DictReader(handle)]


def summary_markdown(summary: Sequence[SummaryRow], descriptions: dict[str, str] | None = None) -> str:
    """Özet istatistikleri Markdown tablosu olarak döndürür."""
    descriptions = descriptions or {}
    header = ("| Tahta | Ajan | Oyun | Ortalama ± %95 GA | Std | Medyan | Min | %10 | %90 | Maks | ms/atış |\n"
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines = [header]
    for s in summary:
        agent = descriptions.get(s.agent, s.agent)
        lines.append(
            f"| {s.config} | {agent} | {s.games} | {s.mean:.2f} ± {s.ci95:.2f} | {s.std:.2f} | "
            f"{s.median:g} | {s.min} | {s.p10:g} | {s.p90:g} | {s.max} | {s.mean_ms_per_shot:.4f} |")
    return "\n".join(lines)
