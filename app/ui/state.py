"""Sayfalar arasında paylaşılan ayarlar ve önbellekli hesaplar."""

from __future__ import annotations

import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from amiral_batti.agents import AGENT_DESCRIPTIONS as CLASSIC_DESCRIPTIONS, ProbabilisticAgent
from amiral_batti.board import Board, ShotOutcome
from amiral_batti.config import CONFIGS, get_config
from amiral_batti.experiment import load_game_rows
from amiral_batti.generator import PLACEMENT_LABELS, generate_board
from amiral_batti.observation import Observation
from amiral_batti.probability import NoConsistentLayoutError, ProbabilityMap

from app.ui.agents import RL_DESCRIPTIONS, RL_LABELS

AGENT_DESCRIPTIONS = {**CLASSIC_DESCRIPTIONS, **RL_DESCRIPTIONS}

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

AGENT_ORDER = ["probabilistic", "hunt_target_plus", "hunt_target_parity", "hunt_target", "random", "oracle",
               "datagenetics", *RL_LABELS]
AGENT_SHORT = {
    "random": "Rastgele",
    "hunt_target": "Hunt-target",
    "hunt_target_parity": "Hunt-target + dama",
    "hunt_target_plus": "Hunt-target + dama + batan gemi",
    "probabilistic": "Olasılıksal ajan",
    "oracle": "Oracle (üst sınır)",
    "datagenetics": "DataGenetics yoğunluğu",
    **RL_LABELS,
}
PLACEMENTS = ("uniform", "adversarial")


def board_label(name: str) -> str:
    return name.replace("x", "×")


@dataclass(frozen=True)
class Settings:
    config_name: str
    agent_name: str
    placement: str
    board_seed: str
    agent_seed: str
    show_ships: bool
    show_heat: bool

    @property
    def config(self):
        return get_config(self.config_name)

    @property
    def game_key(self) -> tuple:
        return (self.config_name, self.agent_name, self.placement, self.board_seed, self.agent_seed)


def _new_board_seed() -> None:
    st.session_state["board_seed"] = str(random.randint(1, 9999))


def sidebar() -> Settings:
    """Yan menüdeki ortak ayarlar (bütün sayfalarda aynı)."""
    with st.sidebar:
        st.markdown("<div class='ab-side-title'>Oyun ayarları</div>", unsafe_allow_html=True)
        config_name = st.segmented_control("Tahta", list(CONFIGS), default="6x6", required=True, key="config_name",
                                           format_func=board_label, width="stretch")
        st.caption("Gemiler: " + ", ".join(map(str, CONFIGS[config_name].ship_lengths)))
        agent_name = st.selectbox("Ajan", AGENT_ORDER, key="agent_name",
                                  format_func=lambda n: AGENT_SHORT.get(n, n))
        st.caption(AGENT_DESCRIPTIONS.get(agent_name, ""))
        placement = st.segmented_control(
            "Gemi yerleşimi", PLACEMENTS, default="uniform", required=True, key="placement",
            format_func=lambda p: PLACEMENT_LABELS[p].capitalize(), width="stretch",
            help="Düzgün: her geçerli yerleşim eşit olası (deneylerdeki gibi). Zor rakip: gemiler, ajanın boş "
                 "tahtada en düşük olasılık verdiği kenar hücrelerine kaydırılır (ek deney).")
        st.markdown("<div class='ab-side-title'>Görünüm</div>", unsafe_allow_html=True)
        show_ships = st.toggle("Gizli gemileri göster", value=False, key="show_ships")
        show_heat = agent_name not in RL_LABELS and st.toggle(
            "Olasılık ısı haritası", value=False, key="show_heat",
            help="Açık gözlemden hesaplanan hücre olasılıklarını gösterir.",
        )
        with st.expander("Seed ayarları (tekrar üretilebilirlik)"):
            if "board_seed" not in st.session_state:
                st.session_state["board_seed"] = "0"
            board_seed = st.text_input("Tahta seed’i", key="board_seed",
                                       help="Aynı seed her bilgisayarda aynı tahtayı üretir.")
            agent_seed = st.text_input("Ajan seed’i", value="0", key="agent_seed",
                                       help="Eşit olasılıklı hücreler arasındaki seçimi belirler.")
        st.button("Yeni rastgele tahta", icon=":material/casino:", on_click=_new_board_seed, width="stretch")
        st.markdown("<div class='ab-side-foot'>Grup 2 · Emir Mutlu, Toprak Gürsoy, Furkan Aydın, "
                    "Recep Eray Genç, Bertuğ Has</div>", unsafe_allow_html=True)
    settings = Settings(config_name, agent_name, placement, board_seed.strip() or "0", agent_seed.strip() or "0",
                        show_ships, show_heat)
    st.session_state["settings"] = settings
    return settings


def get_settings() -> Settings:
    return st.session_state["settings"]


def make_board(config_name: str, seed: str, placement: str = "uniform") -> Board:
    return generate_board(get_config(config_name), seed=seed, placement=placement)


@st.cache_data(show_spinner=False, max_entries=512)
def _heat_map(size: int, ship_lengths: tuple[int, ...], history_json: str):
    obs = Observation(size, ship_lengths)
    for item in json.loads(history_json):
        obs.apply(ShotOutcome.from_dict(item))
    return ProbabilisticAgent(seed="isi-haritasi", n_samples=2000).compute_map(obs)


def heat_map(obs: Observation) -> tuple[str | None, ProbabilityMap | None]:
    """Gözlem için olasılık haritası: küçük durumda tam sayım, büyük durumda 2.000 örnekli Monte Carlo.

    Boş tahtada ajanın önbellekteki haritası gösterilir; böylece haritadaki en olası hücre ajanın ilk
    atışta kullandığıyla aynıdır.
    """
    if obs.done:
        return None, None
    history_json = json.dumps([o.to_dict() for o in obs.history])
    try:
        return _heat_map(obs.size, obs.ship_lengths, history_json)
    except NoConsistentLayoutError:
        return None, None


@st.cache_data(show_spinner=False)
def main_results() -> dict:
    """Ana deneyin özet sayıları (ortalama, medyan) — `results/main_games.csv`."""
    return _summaries(RESULTS / "main_games.csv")


@st.cache_data(show_spinner=False)
def adversarial_results() -> dict:
    """Zor rakip deneyinin özet sayıları — `results/adversarial_games.csv` (anahtar: düz tahta adı, ajan)."""
    return _summaries(RESULTS / "adversarial_games.csv")


def _summaries(path: Path) -> dict:
    if not path.exists():
        return {}
    table: dict = {}
    for row in load_game_rows(path):
        table.setdefault((row.config.replace("_adversarial", ""), row.agent), []).append(row)
    out = {}
    for key, rows in table.items():
        shots = [r.shots for r in rows]
        total_ms = sum(r.total_time_ms for r in rows)
        out[key] = {"mean": statistics.fmean(shots), "median": statistics.median(shots),
                    "ci": 1.96 * statistics.stdev(shots) / len(shots) ** 0.5, "shots": shots,
                    "ms": total_ms / max(sum(shots), 1), "games": len(shots)}
    return out
