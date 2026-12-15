"""Ajanın gördüğü dünya: atış geçmişi ve sonuçları (kısmi gözlem).

Ajan gemilerin gerçek yerlerini bilmez. Bildiği tek şey:

* tahta boyutu ve filodaki gemi uzunlukları,
* hangi hücrelere ateş edildiği ve sonuçları (ıskalama / isabet / battı),
* batan gemilerin uzunluğu ve hücreleri.

Bu sınıf tüm ajanların ortak girdisidir (PEAS tanımındaki "algılayıcılar").
"""

from __future__ import annotations

from collections import Counter
from enum import Enum

from .board import Board, Cell, InvalidShotError, Placement, ShotOutcome, ShotResult, all_cells, in_bounds


class CellState(str, Enum):
    UNKNOWN = "unknown"
    MISS = "miss"
    HIT = "hit"      # isabet aldı, gemisi henüz batmadı
    SUNK = "sunk"    # batmış bir geminin hücresi


class Observation:
    """Atış sonuçlarından oluşan kısmi gözlem.

    Ajanlar bu nesneyi yalnızca okumalıdır; güncellemeyi oyun döngüsü
    ``apply`` ile yapar.
    """

    def __init__(self, size: int, ship_lengths: tuple[int, ...] | list[int]):
        self.size = size
        self.ship_lengths: tuple[int, ...] = tuple(sorted(ship_lengths, reverse=True))
        self.misses: set[Cell] = set()
        self.hits: set[Cell] = set()          # batanlar dahil bütün isabetler
        self.sunk_ships: list[Placement] = []
        self.sunk_cells: set[Cell] = set()
        self.history: list[ShotOutcome] = []
        self._shot: set[Cell] = set()

    @classmethod
    def for_board(cls, board: Board) -> "Observation":
        return cls(board.size, board.ship_lengths)

    # -- güncelleme
    def apply(self, outcome: ShotOutcome) -> None:
        cell = outcome.cell
        if not in_bounds(cell, self.size):
            raise InvalidShotError(f"Tahta dışına atış: {cell}")
        if cell in self._shot:
            raise InvalidShotError(f"Aynı hücre iki kez gözlemlenemez: {outcome.label}")
        self._shot.add(cell)
        self.history.append(outcome)
        if outcome.result is ShotResult.MISS:
            self.misses.add(cell)
            return
        self.hits.add(cell)
        if outcome.result is ShotResult.SUNK:
            if outcome.sunk_ship is None:
                raise ValueError("BATTI sonucunda batan gemi bilgisi olmalıdır.")
            self.sunk_ships.append(outcome.sunk_ship)
            self.sunk_cells.update(outcome.sunk_ship.cells)

    # -- sorgular
    @property
    def num_shots(self) -> int:
        return len(self.history)

    @property
    def shot_cells(self) -> set[Cell]:
        return self._shot

    def is_shot(self, cell: Cell) -> bool:
        return cell in self._shot

    def unshot_cells(self) -> list[Cell]:
        return [cell for cell in all_cells(self.size) if cell not in self._shot]

    @property
    def active_hits(self) -> set[Cell]:
        """Henüz batmamış gemilere ait isabetler."""
        return self.hits - self.sunk_cells

    @property
    def remaining_ship_lengths(self) -> tuple[int, ...]:
        """Henüz batmamış gemilerin uzunlukları (büyükten küçüğe)."""
        remaining = Counter(self.ship_lengths)
        remaining.subtract(p.length for p in self.sunk_ships)
        return tuple(sorted(remaining.elements(), reverse=True))

    @property
    def done(self) -> bool:
        return len(self.sunk_ships) == len(self.ship_lengths)

    def state_of(self, cell: Cell) -> CellState:
        if cell in self.sunk_cells:
            return CellState.SUNK
        if cell in self.hits:
            return CellState.HIT
        if cell in self.misses:
            return CellState.MISS
        return CellState.UNKNOWN

    def copy(self) -> "Observation":
        # Outcomes and placements are immutable. Only the containers need copies.
        clone = Observation(self.size, self.ship_lengths)
        clone.misses = self.misses.copy()
        clone.hits = self.hits.copy()
        clone.sunk_ships = self.sunk_ships.copy()
        clone.sunk_cells = self.sunk_cells.copy()
        clone.history = self.history.copy()
        clone._shot = self._shot.copy()
        return clone

    @classmethod
    def from_history(cls, size: int, ship_lengths, history) -> "Observation":
        obs = cls(size, ship_lengths)
        for outcome in history:
            obs.apply(outcome)
        return obs

    def __repr__(self) -> str:
        return (f"Observation({self.size}x{self.size}, atış={self.num_shots}, "
                f"isabet={len(self.hits)}, batan={len(self.sunk_ships)}/{len(self.ship_lengths)})")
