"""Ajan yarışı: iki ajan ayrı tahtalarda sırayla birer atış yapar, önce bitiren kazanır (maç modu)."""

from __future__ import annotations

import streamlit as st

from amiral_batti.match import Match

from app.ui.agents import make_game_agent, select_game_models
from app.ui.decisions import show_checkpoint, show_decision
from app.ui.board import board_svg, legend_html
from app.ui.components import banner, board_title, stat_cards
from app.ui.state import AGENT_DESCRIPTIONS, AGENT_ORDER, AGENT_SHORT, board_label, get_settings, main_results, make_board

settings = get_settings()

controls = st.container(horizontal=True, vertical_alignment="bottom")
agent_a = controls.selectbox("A ajanı", AGENT_ORDER, index=AGENT_ORDER.index("probabilistic"), key="duel_a",
                             format_func=lambda n: AGENT_SHORT.get(n, n), width=260)
agent_b = controls.selectbox("B ajanı", AGENT_ORDER, index=AGENT_ORDER.index("hunt_target_plus"), key="duel_b",
                             format_func=lambda n: AGENT_SHORT.get(n, n), width=260)
duel_seed = controls.text_input("Maç seed’i", value="0", key="duel_seed", width=120)
models, releases = select_game_models("duel", settings.config_name, agent_a, agent_b)
duel_key = (settings.config_name, settings.placement, agent_a, agent_b, duel_seed, *models)


def new_duel() -> None:
    st.session_state.duel = Match(
        make_game_agent(agent_a, releases[0]), make_game_agent(agent_b, releases[1]),
        make_board(settings.config_name, f"mac:{duel_seed}:A", settings.placement),
        make_board(settings.config_name, f"mac:{duel_seed}:B", settings.placement),
        seed_a=f"mac:{duel_seed}:A", seed_b=f"mac:{duel_seed}:B")
    st.session_state.duel_key = duel_key


if st.session_state.get("duel_key") != duel_key or "duel" not in st.session_state:
    new_duel()
match: Match = st.session_state.duel

bar = st.container(horizontal=True, vertical_alignment="center")
one = bar.button("1 tur", icon=":material/skip_next:", disabled=match.done, type="primary",
                 help="Her iki ajan birer atış yapar.")
ten = bar.button("10 tur", icon=":material/fast_forward:", disabled=match.done)
end = bar.button("Sonuna kadar", icon=":material/last_page:", disabled=match.done)
if bar.button("Yeni maç", icon=":material/restart_alt:"):
    new_duel()
    match = st.session_state.duel
show_ships = bar.toggle("Gemileri göster", value=True, key="duel_ships")

show_maps = any(releases) and bar.toggle("Q / CSP haritalarını göster", value=False, key="duel_maps")

turns = 2 if one else 20 if ten else 100_000 if end else 0
with st.spinner("Ajanlar oynuyor..."):
    for _ in range(turns):
        if match.done:
            break
        match.step()

if match.done:
    result = match.result()
    winner = agent_a if result.winner == "A" else agent_b
    loser = "B" if result.winner == "A" else "A"
    w_shots, l_shots = (result.shots_a, result.shots_b) if result.winner == "A" else (result.shots_b, result.shots_a)
    l_obs = match.sessions[loser].observation
    st.html(banner("win", f"Kazanan: <b>{result.winner} · {AGENT_SHORT.get(winner)}</b>, bütün gemileri "
                          f"<b>{w_shots}</b> atışta batırdı. {loser} o ana kadar {l_shots} atışta "
                          f"{len(l_obs.sunk_ships)}/{len(l_obs.ship_lengths)} gemi batırmıştı."))
else:
    st.html(banner("info", "İki ajan ayrı tahtalarda sırayla birer atış yapar; bütün gemileri önce batıran "
                           "kazanır. İlk atışı A yapar. Deneylerdeki kazanma oranları rövanşlı maçlarla hesaplanır."))

left, right = st.columns(2, gap="large")
for column, player, name, release in zip((left, right), ("A", "B"), (agent_a, agent_b), releases):
    session = match.sessions[player]
    obs = session.observation
    with column:
        with st.container(border=True):
            turn = " · <b>sıra bunda</b>" if not match.done and match.turn == player else ""
            st.html(board_title(f"{player}: {AGENT_SHORT.get(name)}", f"{session.shots} atış{turn}"))
            last = session.history[-1].cell if session.history else None
            svg = board_svg(obs, session.board if show_ships else None, last=last, max_width=470)
            st.markdown(svg, unsafe_allow_html=True)
            st.progress(len(obs.sunk_ships) / len(obs.ship_lengths),
                        text=f"Batan gemi: {len(obs.sunk_ships)}/{len(obs.ship_lengths)}")
        stats = [("İsabet", str(len(obs.hits)), None, ""), ("Iskalama", str(len(obs.misses)), None, "")]
        if release is None:
            ref = main_results().get((settings.config_name, name))
            avg = f"{ref['mean']:.1f}".replace(".", ",") if ref else "–"
            stats.append(("Ana deney ort.", avg, f"{board_label(settings.config_name)} · 1.000 oyun", ""))
        else:
            show_checkpoint(release, session)
            show_decision(session.agent, show_maps=show_maps)
        st.html(stat_cards(stats))
        st.caption(AGENT_DESCRIPTIONS.get(name, ""))
st.html(legend_html(ships=show_ships))
