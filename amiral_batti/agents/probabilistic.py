"""Olasılıksal ajan (projenin ana yöntemi).

Sorumlu: **Furkan Aydın** — 9. hafta: ajan ve 6x6 ilk deneyi · 10. hafta: 8x8/10x10 için Monte Carlo
örneklemenin ajana eklenmesi (Emir Mutlu ile) · 11. hafta: örnek sayısının seçilmesi.

Her turda (``docs/04_olasilik_yontemi.md`` §1.3)::

    CSP  <- BattleshipCSP.from_observation(gözlem)
    S    <- tutarlı yerleşimler: küçük durumda HEPSİ (tam sayım), büyük durumda N düzgün örnek
    P    <- her hücrenin S içinde gemi içerme oranı
    ateş <- ateş edilmemiş hücreler arasında P'si en yüksek olan (eşitlikte tohumlu rastgele)

Ajanda ayrıca "hunt" ve "target" modu yazılı değildir: isabet yokken olasılık tahtanın
ortasında yoğunlaşır, isabet olunca isabetin komşuları kendiliğinden öne çıkar.

**Yöntem seçimi (her tur):**

1. **Tam sayım (CSP).** Alanların çarpımı ``max_search_space``'i aşmıyorsa bütün tutarlı
   yerleşimler geri izlemeli çözücüyle sayılır (``max_solutions`` aşılırsa sayım kesilir).
   6x6'da her tur bu yolla, kesin olasılıkla karar verilir.
2. **Monte Carlo örnekleme.** Aksi hâlde ``n_samples`` adet düzgün dağılımlı tutarlı yerleşim
   örneklenir (``amiral_batti/sampling.py``). 8x8 ve 10x10'da oyunun büyük kısmı böyle oynanır;
   oyun ilerleyip yerleşim sayısı düşünce ajan kendiliğinden tam sayıma geçer.
3. **Yaklaşık yöntem (son çare).** Örnekleyici deneme bütçesi içinde ``min_samples`` örnek
   bulamazsa (çok sayıda dağınık isabet) o turda DataGenetics tarzı bağımsız gemi yoğunluğu
   kullanılır. Hangi turda hangi yöntemin kullanıldığı ``method_counts`` ile izlenir.

Boş tahtanın haritası her oyunda aynıdır; tahta ve ayarlar başına bir kez, oyundan bağımsız sabit
bir tohumla hesaplanıp saklanır (sonuçlar çalıştırma sırasından bağımsız, tekrarlanabilir kalır).
"""

from __future__ import annotations

import random

from ..board import Cell
from ..csp import BacktrackingSolver, BattleshipCSP
from ..observation import Observation
from ..probability import NoConsistentLayoutError, ProbabilityMap
from ..sampling import ConsistentLayoutSampler, SamplerStats
from ..utils import fmt_int
from .base import Agent

EXACT = "exact"
MONTE_CARLO = "monte_carlo"
APPROX = "approx"

METHOD_LABELS = {
    EXACT: "tam sayım (CSP)",
    MONTE_CARLO: "Monte Carlo örnekleme",
    APPROX: "yaklaşık (bağımsız gemi yoğunluğu)",
}

DEFAULT_SAMPLES = 1000
"""Varsayılan örnek sayısı (11. hafta örnek sayısı deneyiyle seçildi, ``docs/04`` §6)."""

EMPTY_BOARD_SAMPLES = 50_000
"""Boş tahta haritası bir kez hesaplandığı için daha çok örnekle (daha doğru) hesaplanır."""

HIT_WEIGHT = 20
"""Yaklaşık yöntemde bir konumun geçtiği her aktif isabet için ağırlık çarpanı."""


class _SolutionLimitExceeded(Exception):
    pass


class ProbabilisticAgent(Agent):
    """CSP + hücre olasılığı (tam sayım ya da Monte Carlo) ile en olası hücreye ateş eden ajan."""

    name = "probabilistic"

    # Boş tahta haritası her oyunda aynıdır: (boyut, gemiler, ayarlar) başına bir kez hesaplanır.
    _empty_board_cache: dict[tuple, tuple[str, ProbabilityMap]] = {}

    def __init__(self, seed: int | str | None = None, n_samples: int = DEFAULT_SAMPLES,
                 max_search_space: int = 400_000, max_solutions: int = 200_000,
                 min_samples: int | None = None, use_monte_carlo: bool = True,
                 name: str | None = None):
        super().__init__(seed)
        self.n_samples = n_samples
        self.max_search_space = max_search_space
        self.max_solutions = max_solutions
        self.min_samples = min_samples if min_samples is not None else min(n_samples, max(10, n_samples // 10))
        self.use_monte_carlo = use_monte_carlo
        if name:
            self.name = name
        self.last_map: ProbabilityMap | None = None
        self.last_method: str | None = None
        self.last_sampler_stats: SamplerStats | None = None
        self.last_search_space: int | None = None
        self.method_counts: dict[str, int] = {EXACT: 0, MONTE_CARLO: 0, APPROX: 0}

    # ------------------------------------------------------------------ arayüz
    @property
    def mode(self) -> str:
        """Son kararda kullanılan yöntem (demo arayüzünde gösterilir)."""
        if self.last_method is None:
            return "-"
        text = METHOD_LABELS[self.last_method]
        if self.last_map is not None and self.last_method == EXACT:
            text += f", {fmt_int(self.last_map.total)} yerleşim"
        elif self.last_map is not None and self.last_method == MONTE_CARLO:
            text += f", {fmt_int(self.last_map.total)} örnek"
        return text

    def reset(self, observation: Observation, seed: int | str | None = None) -> None:
        super().reset(observation, seed)
        self.last_map = None
        self.last_method = None
        self.last_sampler_stats = None
        self.last_search_space = None
        self.method_counts = {EXACT: 0, MONTE_CARLO: 0, APPROX: 0}

    def select_shot(self, observation: Observation) -> Cell:
        method, pmap = self.compute_map(observation)
        self.last_map, self.last_method = pmap, method
        self.method_counts[method] += 1
        best = pmap.most_likely_cells(exclude=observation.shot_cells)
        if not best:
            raise RuntimeError("Ateş edilecek hücre kalmadı.")
        return self.rng.choice(best)

    # ------------------------------------------------------------------ olasılık haritası
    def compute_map(self, observation: Observation, *, rng: random.Random | None = None,
                    cache_empty: bool = True) -> tuple[str, ProbabilityMap]:
        """Gözlem için (yöntem, olasılık haritası) döndürür."""
        if observation.num_shots == 0:
            if rng is not None or not cache_empty:
                empty_rng = rng if rng is not None else self._empty_board_rng(observation)
                return self._compute(observation, rng=empty_rng,
                                     n_samples=max(EMPTY_BOARD_SAMPLES, self.n_samples))
            key = (observation.size, observation.ship_lengths, self.n_samples, self.max_search_space,
                   self.max_solutions, self.min_samples, self.use_monte_carlo)
            cached = self._empty_board_cache.get(key)
            if cached is None:
                cached = self._compute(observation, rng=self._empty_board_rng(observation),
                                       n_samples=max(EMPTY_BOARD_SAMPLES, self.n_samples))
                self._empty_board_cache[key] = cached
            return cached
        return self._compute(observation, rng=rng)

    @staticmethod
    def _empty_board_rng(observation: Observation) -> random.Random:
        return random.Random(f"bos-tahta:{observation.size}:{observation.ship_lengths}")

    def _compute(self, observation: Observation, rng: random.Random | None = None,
                 n_samples: int | None = None) -> tuple[str, ProbabilityMap]:
        csp = BattleshipCSP.from_observation(observation)
        self.last_search_space = csp.search_space_size()
        if self.last_search_space <= self.max_search_space:
            try:
                return EXACT, self._exact_map(csp)
            except _SolutionLimitExceeded:
                pass
        if self.use_monte_carlo:
            sampler = ConsistentLayoutSampler(csp, rng=rng if rng is not None else self.rng)
            pmap = sampler.probability_map(n_samples or self.n_samples)
            self.last_sampler_stats = sampler.stats
            if pmap is not None and pmap.total >= self.min_samples:
                return MONTE_CARLO, pmap
        return APPROX, self._approx_map(csp)

    def _exact_map(self, csp: BattleshipCSP) -> ProbabilityMap:
        """Bütün çözümlerden kesin harita; ``max_solutions`` aşılırsa kesilir."""
        n = csp.board_size
        counts = [[0] * n for _ in range(n)]
        total = 0
        for solution in BacktrackingSolver(csp).solutions():
            total += 1
            if total > self.max_solutions:
                raise _SolutionLimitExceeded
            for placement in solution:
                for row, col in placement.cells:
                    counts[row][col] += 1
        if total == 0:
            raise NoConsistentLayoutError("Gözlemlerle tutarlı hiçbir gemi yerleşimi bulunamadı.")
        return ProbabilityMap(n, counts, total)

    @staticmethod
    def _approx_map(csp: BattleshipCSP) -> ProbabilityMap:
        """Bağımsız gemi yoğunluğu (DataGenetics tarzı, yalnızca son çare).

        Değerler gerçek olasılık değil, en yüksek hücre 1 olacak biçimde ölçeklenmiş göreli ağırlıktır;
        ajan yalnızca sıralamayı kullanır.
        """
        n = csp.board_size
        hits = csp.active_hits
        counts = [[0] * n for _ in range(n)]
        for var in csp.variables:
            for placement in csp.domains[var]:
                covered = sum(1 for cell in placement.cells if cell in hits)
                if hits and not covered:
                    continue          # hedef modu: yalnızca isabetten geçen konumlar
                weight = HIT_WEIGHT ** covered
                for row, col in placement.cells:
                    counts[row][col] += weight
        if not any(map(any, counts)):
            for var in csp.variables:
                for placement in csp.domains[var]:
                    for row, col in placement.cells:
                        counts[row][col] += 1
        total = max(max(max(row) for row in counts), 1)
        return ProbabilityMap(n, counts, total)


__all__ = ["ProbabilisticAgent", "EXACT", "MONTE_CARLO", "APPROX", "METHOD_LABELS",
           "DEFAULT_SAMPLES", "EMPTY_BOARD_SAMPLES"]
