"""Ajana karşı oyna: siz ajanın gizli tahtasına, ajan sizin tahtanıza sırayla ateş eder."""

from __future__ import annotations

from uuid import uuid4

import streamlit as st

from amiral_batti.board import cell_to_label
from amiral_batti.game import GameSession
from amiral_batti.observation import CellState, Observation

from app.ui.agents import make_game_agent, select_game_models
from app.ui.decisions import show_checkpoint, show_decision
from app.ui.board import board_svg, legend_html
from app.ui.components import banner, board_title, fleet_status, game_stats
from app.ui.state import AGENT_SHORT, board_label, get_settings, make_board

SYMBOLS = {CellState.UNKNOWN: " ", CellState.MISS: " ", CellState.HIT: "✕", CellState.SUNK: "✕"}
CSS_STATE = {CellState.UNKNOWN: "water", CellState.MISS: "miss", CellState.HIT: "hit", CellState.SUNK: "sunk"}

settings = get_settings()
models, (release,) = select_game_models("pvp", settings.config_name, settings.agent_name)
pvp_key = (*settings.game_key, *models)


def new_pvp() -> None:
    user_fleet = make_board(settings.config_name, f"kullanici:{settings.board_seed}", settings.placement)
    agent_fleet = make_board(settings.config_name, f"ajan:{settings.board_seed}", settings.placement)
    st.session_state.pvp = {
        "agent_fleet": agent_fleet,                       # sizin ateş ettiğiniz tahta
        "user_obs": Observation.for_board(agent_fleet),
        "agent_session": GameSession(make_game_agent(settings.agent_name, release), user_fleet,
                                     agent_seed=settings.agent_seed),
        "id": uuid4().hex,
        "winner": None,
        "log": [],
    }
    st.session_state.pvp_key = pvp_key


def queue_shot(game_id: str, row: int, col: int) -> None:
    st.session_state.pvp_pending_shot = (game_id, row, col)


def fire(row: int, col: int) -> None:
    game = st.session_state.pvp
    if game["winner"] or game["user_obs"].is_shot((row, col)):
        return
    outcome = game["agent_fleet"].fire((row, col))
    game["user_obs"].apply(outcome)
    game["log"].append(("Siz", outcome))
    if game["agent_fleet"].all_sunk:
        game["winner"] = "user"
        return
    agent_outcome = game["agent_session"].step()
    game["log"].append(("Ajan", agent_outcome))
    if game["agent_session"].done:
        game["winner"] = "agent"


if st.session_state.get("pvp_key") != pvp_key or "pvp" not in st.session_state:
    new_pvp()
game = st.session_state.pvp
pending_shot = st.session_state.pop("pvp_pending_shot", None)
if pending_shot is not None and pending_shot[0] == game["id"]:
    fire(*pending_shot[1:])
user_obs: Observation = game["user_obs"]
agent_session: GameSession = game["agent_session"]
agent_obs = agent_session.observation

# ----------------------------------------------------------------- skor
turn_user = "<span class='ab-turn'>sıra sizde</span>" if not game["winner"] else ""
st.html(
    "<div class='ab-score'>"
    f"<div class='ab-score-side'><span class='ab-score-name'>Siz{turn_user}</span>"
    f"<span class='ab-score-value'>{len(user_obs.sunk_ships)}/{len(user_obs.ship_lengths)}</span>"
    f"<span class='ab-muted'>batan gemi · {user_obs.num_shots} atış</span></div>"
    f"<div class='ab-score-mid'><b>{board_label(settings.config_name)}</b>önce bütün gemileri<br>batıran kazanır</div>"
    f"<div class='ab-score-side right'><span class='ab-score-name'>{AGENT_SHORT.get(settings.agent_name)}</span>"
    f"<span class='ab-score-value'>{len(agent_obs.sunk_ships)}/{len(agent_obs.ship_lengths)}</span>"
    f"<span class='ab-muted'>batan gemi · {agent_session.shots} atış</span></div>"
    "</div>")
if game["winner"] == "user":
    st.html(banner("win", f"<b>Kazandınız!</b> {user_obs.num_shots} atışta bütün gemileri batırdınız; ajan "
                          f"{agent_session.shots} atış yaptı."))
elif game["winner"] == "agent":
    st.html(banner("lose", f"<b>Ajan kazandı:</b> {agent_session.shots} atışta bütün gemilerinizi batırdı; siz "
                           f"{user_obs.num_shots} atış yaptınız."))

bar = st.container(horizontal=True, vertical_alignment="center")
if bar.button("Yeni oyun", icon=":material/restart_alt:", type="primary"):
    new_pvp()
    st.rerun()
map_label = "Ajanın düşüncesini göster"
if release is not None:
    map_label = "Q ve CSP haritalarını göster" if settings.agent_name == "hybrid_dqn" else "Q haritasını göster"
show_map = bar.toggle(map_label, value=False, key="pvp_map",
                      help="Ajanın sizin tahtanıza yaptığı son atışın karar haritası.")

left, right = st.columns(2, gap="large")
with left:
    with st.container(border=True):
        st.html(board_title("Ajanın tahtası", "bir hücreye tıklayın · sonra ajan size ateş eder"))
        size = user_obs.size
        with st.container(key="pvp-grid"):
            header = st.columns(size + 1)
            for c in range(size):
                header[c + 1].html(f"<div class='ab-axis'>{chr(65 + c)}</div>")
            for r in range(size):
                cols = st.columns(size + 1, vertical_alignment="center")
                cols[0].html(f"<div class='ab-axis'>{r + 1}</div>")
                for c in range(size):
                    state = user_obs.state_of((r, c))
                    css = CSS_STATE[state]
                    label = SYMBOLS[state]
                    if game["winner"] and state is CellState.UNKNOWN and game["agent_fleet"].ship_at((r, c)):
                        css, label = "ship", " "            # oyun sonunda bulunamayan gemiler
                    cols[c + 1].button(label, key=f"pvp-{css}-{r}-{c}", on_click=queue_shot, args=(game["id"], r, c),
                                       disabled=bool(game["winner"]) or state is not CellState.UNKNOWN,
                                       help=cell_to_label((r, c)), width="stretch")
        st.html(legend_html(ships=bool(game["winner"])))
    st.html(fleet_status(user_obs, "Ajanın filosu"))
with right:
    with st.container(border=True):
        st.html(board_title("Sizin tahtanız", "ajan ateş ediyor"))
        agent_map = getattr(agent_session.agent, "last_map", None) if show_map else None
        last_cell = agent_session.history[-1].cell if agent_session.history else None
        svg = board_svg(agent_obs, agent_session.board, agent_map, last_cell, show_best=False)
        st.markdown(svg, unsafe_allow_html=True)
        st.html(legend_html(heat=agent_map is not None, ships=True))
        if release is not None:
            st.html(game_stats(agent_obs))
            show_checkpoint(release, agent_session)
            show_decision(agent_session.agent, show_maps=show_map)
        elif show_map and agent_map is None:
            st.caption("Bu ajan olasılık haritası kullanmıyor ya da henüz atış yapmadı.")
        elif agent_map is not None:
            st.caption("Renkler ajanın son atışından önce hesapladığı olasılıklardır.")
    if game["log"]:
        rows = [{"Kim": who, "Hücre": o.label, "Sonuç": o.result.label_tr,
                 "Batan gemi": f"{o.sunk_ship.length}'lik" if o.sunk_ship else ""} for who, o in reversed(game["log"])]
        st.dataframe(rows[:14], hide_index=True, width="stretch")
