"""Canlı oyun: seçilen ajan seçilen tahtada adım adım ya da animasyonla oynar."""

from __future__ import annotations

import time

import streamlit as st

from amiral_batti.agents.probabilistic import EXACT, MONTE_CARLO
from amiral_batti.board import cell_to_label
from amiral_batti.game import GameSession
from amiral_batti.recording import GameRecord
from amiral_batti.utils import fmt_int

from app.ui.agents import make_game_agent, select_game_models
from app.ui.decisions import show_checkpoint, show_decision
from app.ui.board import board_svg, fmt_p, legend_html
from app.ui.components import banner, board_title, decision_card, fleet_status, game_stats, history_rows, tr_num
from app.ui.state import (AGENT_SHORT, adversarial_results, board_label, get_settings, heat_map, main_results,
                          make_board)

SPEEDS = {"Yavaş": 0.6, "Normal": 0.28, "Hızlı": 0.08}

settings = get_settings()
models, (release,) = select_game_models("live", settings.config_name, settings.agent_name)
game_key = (*settings.game_key, *models)


def new_game() -> None:
    board = make_board(settings.config_name, settings.board_seed, settings.placement)
    st.session_state.live = GameSession(make_game_agent(settings.agent_name, release), board, agent_seed=settings.agent_seed)
    st.session_state.live_key = game_key
    st.session_state.pop("live_record", None)


if st.session_state.get("live_key") != game_key or "live" not in st.session_state:
    new_game()
session: GameSession = st.session_state.live

# ----------------------------------------------------------------- araç çubuğu
bar = st.container(horizontal=True, vertical_alignment="bottom", gap="small")
step_one = bar.button("1 atış", icon=":material/skip_next:", disabled=session.done, type="primary")
step_ten = bar.button("10 atış", icon=":material/fast_forward:", disabled=session.done)
play = bar.button("Oynat", icon=":material/play_arrow:", disabled=session.done,
                  help="Oyunu sonuna kadar adım adım, animasyonla oynatır.")
step_all = bar.button("Sonuna kadar", icon=":material/last_page:", disabled=session.done)
restart = bar.button("Yeniden başlat", icon=":material/restart_alt:")
speed = bar.segmented_control("Hız", list(SPEEDS), default="Normal", required=True, key="live_speed",
                              label_visibility="collapsed")

if restart:
    new_game()
    session = st.session_state.live

steps = 1 if step_one else 10 if step_ten else 10_000 if step_all else 0
if steps:
    with st.spinner("Ajan düşünüyor..."):
        for _ in range(steps):
            if session.done:
                break
            session.step()

# ----------------------------------------------------------------- yerleşim
left, right = st.columns([1.25, 1], gap="large")
with left:
    with st.container(border=True):
        board_box = st.empty()
with right:
    show_maps = False
    if release is not None:
        label = "Q ve CSP haritalarını göster" if settings.agent_name == "hybrid_dqn" else "Q haritasını göster"
        show_maps = st.toggle(label, key="live_decision_maps",
                              help="Son atış seçilirken kullanılan değerler.")
    side_box = st.empty()


def render() -> None:
    obs = session.observation
    last = obs.history[-1].cell if obs.history else None
    method, pmap = heat_map(obs) if settings.show_heat and release is None else (None, None)
    with board_box.container():
        sub = f"{AGENT_SHORT.get(session.agent.name, session.agent.name)} · {board_label(settings.config_name)}"
        if settings.placement == "adversarial":
            sub += " · zor rakip"
        st.html(board_title("Rakip tahtası", sub))
        svg = board_svg(obs, session.board if settings.show_ships else None, pmap, last)
        st.markdown(svg, unsafe_allow_html=True)
        st.html(legend_html(heat=pmap is not None, ships=settings.show_ships))
        if pmap is not None:
            best = pmap.most_likely_cells(exclude=obs.shot_cells)
            labels = ", ".join(cell_to_label(c) for c in best[:4])
            if method == EXACT:
                text = (f"Isı haritası: **{fmt_int(pmap.total)}** tutarlı yerleşimin tam sayımı · en olası "
                        f"**{labels}** (P = {fmt_p(pmap.probability(best[0]), 3)})")
            elif method == MONTE_CARLO:
                text = (f"Isı haritası: **{fmt_int(pmap.total)}** düzgün Monte Carlo örneği · en olası "
                        f"**{labels}** (P ≈ {fmt_p(pmap.probability(best[0]))})")
            else:
                text = f"Isı haritası: yaklaşık yoğunluk (göreli) · en olası **{labels}**"
            st.caption(text)
    with side_box.container():
        if session.done:
            uniform = settings.placement == "uniform"
            ref = (main_results() if uniform else adversarial_results()).get(
                (settings.config_name, session.agent.name))
            extra = ""
            if ref:
                where = "ana deneyde" if uniform else "zor rakip deneyinde"
                extra = (f" · {where} bu ajanın {board_label(settings.config_name)} ortalaması "
                         f"<b>{tr_num(ref['mean'])}</b> atış")
            st.html(banner("win", f"Bütün gemiler <b>{session.shots}</b> atışta batırıldı{extra}."))
        st.html(game_stats(obs))
        if release is None:
            st.html(decision_card(session.agent, obs.history[-1] if obs.history else None))
        else:
            show_checkpoint(release, session)
            show_decision(session.agent, show_maps=show_maps)
        st.html(fleet_status(obs))


render()

if play and not session.done:
    delay = SPEEDS[speed]
    while not session.done:
        session.step()
        render()
        time.sleep(delay)
    st.rerun()

# ----------------------------------------------------------------- geçmiş ve kayıt
with right:
    obs = session.observation
    if obs.history:
        with st.expander(f"Atış geçmişi ({obs.num_shots})", expanded=False):
            st.dataframe(history_rows(obs.history, limit=200), hide_index=True, width="stretch")
    if session.done:
        if "live_record" not in st.session_state:
            metadata = {"model": release.metadata()} if release is not None else {}
            record = GameRecord.from_session(session, board_seed=settings.board_seed,
                                             config=settings.config_name, **metadata)
            st.session_state.live_record = record.to_json()
            st.session_state.latest_live_record = (
                st.session_state.live_record, getattr(session.agent, "last_decision", None))
        if st.button("Bu oyunun kaydını izle", icon=":material/history:", width="stretch"):
            st.session_state.replay_start_latest = True
            st.switch_page("views/kayit_izleme.py")
        st.download_button("Oyun kaydını indir (JSON)", st.session_state.live_record, icon=":material/download:",
                           file_name=f"{settings.config_name}_{session.agent.name}_seed{settings.board_seed}.json",
                           mime="application/json", width="stretch")
