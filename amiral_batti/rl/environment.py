"""Mevcut oyun motoruna dışarıdan atış indeksi veren RL ortamı."""

from __future__ import annotations

from numbers import Integral

from ..board import Board, Cell, InvalidShotError, in_bounds
from ..config import GameConfig
from ..game import GameOverError
from ..generator import generate_board
from ..observation import Observation


def action_to_cell(action: int, size: int) -> Cell:
    """Satır öncelikli bir atış indeksini (satır, sütun) olarak döndür."""
    if isinstance(action, bool) or not isinstance(action, Integral):
        raise InvalidShotError("Atış indeksi bir tam sayı olmalıdır.")
    if not 0 <= action < size * size:
        raise InvalidShotError(f"Atış indeksi 0 ile {size * size - 1} arasında olmalıdır.")
    return divmod(int(action), size)


def cell_to_action(cell: Cell, size: int) -> int:
    """(Satır, sütun) koordinatını satır öncelikli atış indeksine dönüştür."""
    try:
        row, col = cell
    except (TypeError, ValueError):
        raise InvalidShotError("Koordinat bir satır ve bir sütun içermelidir.") from None
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in (row, col)):
        raise InvalidShotError("Satır ve sütun birer tam sayı olmalıdır.")
    if not in_bounds((row, col), size):
        raise InvalidShotError(f"Tahta dışı koordinat: {cell}")
    return int(row) * size + int(col)


class BattleshipEnv:
    """Bir oyunu yürütür ve çağırana yalnızca açık gözlemi verir."""

    def __init__(self, config: GameConfig, *, max_shots: int | None = None):
        if max_shots is None:
            max_shots = config.num_cells
        if isinstance(max_shots, bool) or not isinstance(max_shots, Integral):
            raise TypeError("Atış sınırı bir tam sayı olmalıdır.")
        if not 1 <= max_shots <= config.num_cells:
            raise ValueError(f"Atış sınırı 1 ile {config.num_cells} arasında olmalıdır.")

        self._config = config
        self._max_shots = int(max_shots)
        self._board: Board | None = None
        self._observation: Observation | None = None

    def reset(self, *, seed: int | str | None = None) -> tuple[Observation, dict[str, int]]:
        """Verilen tohumla yeni bir tahta üret ve ilk açık gözlemi döndür."""
        board = generate_board(self._config, seed=seed)
        observation = Observation.for_board(board)
        self._board = board
        self._observation = observation
        return observation.copy(), self._public_info(observation)

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict[str, int]]:
        """Bir atışı işle ve gözlem, ödül, bitiş bayrakları ve açık sayaçları döndür."""
        board = self._board
        observation = self._observation
        if board is None or observation is None:
            raise GameOverError("Atıştan önce reset çağrılmalıdır.")
        if board.all_sunk or observation.num_shots >= self._max_shots:
            raise GameOverError("Oyun bitti. Yeni bir oyun için reset çağrılmalıdır.")

        # Board.fire tekrar atışı tahtayı değiştirmeden reddeder.
        cell = action_to_cell(action, board.size)
        outcome = board.fire(cell)
        observation.apply(outcome)
        terminated = board.all_sunk
        truncated = not terminated and observation.num_shots >= self._max_shots
        return observation.copy(), -1.0, terminated, truncated, self._public_info(observation)

    @staticmethod
    def _public_info(observation: Observation) -> dict[str, int]:
        return {
            "shots": observation.num_shots,
            "remaining_ship_count": len(observation.ship_lengths) - len(observation.sunk_ships),
        }
