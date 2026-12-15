"""Kayıt izleme: örnek ya da yüklenen bir oyun kaydını adım adım izle."""

from __future__ import annotations

import hashlib
import re

import streamlit as st

from amiral_batti.recording import GameRecord, GameReplayer

from app.ui.board import board_svg, legend_html
from app.ui.components import RESULT_PILL, board_title, fleet_status, game_stats
from app.ui.decisions import show_shot_decision
from app.ui.state import AGENT_SHORT, RESULTS, board_label, heat_map

SAMPLE_DIR = RESULTS / "sample_games"
NAME = re.compile(r"(?P<size>\d+x\d+)_(?P<agent>.+)_oyun(?P<game>\d+)\.json")


def sample_label(path) -> str:
    m = NAME.fullmatch(path.name)
    if not m:
        return path.name
    return f"{board_label(m['size'])} · {AGENT_SHORT.get(m['agent'], m['agent'])} · oyun {int(m['game'])}"


def sample_sort_key(path):
    m = NAME.fullmatch(path.name)
    if not m:
        return (999, path.name)
    return (int(m["size"].split("x")[0]), list(AGENT_SHORT).index(m["agent"]) if m["agent"] in AGENT_SHORT else 99,
            int(m["game"]))


LATEST = "Son tamamlanan oyun"
latest = st.session_state.get("latest_live_record")
sources = ([LATEST] if latest is not None else []) + ["Örnek kayıtlar", "Dosya yükle"]
if st.session_state.pop("replay_start_latest", False) and latest is not None:
    st.session_state.replay_source = LATEST
source = st.segmented_control("Kaynak", sources, default=sources[0],
                              required=True, key="replay_source", label_visibility="collapsed")
text = None
last_decision = None
if source == LATEST:
    text, last_decision = latest
    st.caption("Bu oturumda Canlı Oyun sayfasında bitirdiğin son oyun.")
elif source == "Örnek kayıtlar":
    samples = sorted(SAMPLE_DIR.glob("*.json"), key=sample_sort_key)
    if samples:
        default = next((i for i, p in enumerate(samples) if p.name == "10x10_probabilistic_oyun0000.json"), 0)
        chosen = st.selectbox("Örnek kayıt (ana deneyin ilk oyunları)", samples, index=default,
                              format_func=sample_label, key="replay_sample")
        text = chosen.read_text(encoding="utf-8")
        st.caption("Bunlar klasik deneyin arşiv kayıtları. Yeni bir oyunu burada görmek için Canlı Oyun’da bitir.")
    else:
        st.info("`results/sample_games/` klasöründe kayıt yok.")
else:
    uploaded = st.file_uploader("Oyun kaydı (JSON)", type=["json"])
    st.caption("Kayıtlar `python -m amiral_batti play --record ...`, deney betikleri (`results/sample_games/`) "
               "ya da Canlı oyun sayfasındaki indirme düğmesiyle üretilir.")
    if uploaded is not None:
        text = uploaded.getvalue()

if text is not None:
    try:
        source_bytes = text.encode("utf-8") if isinstance(text, str) else text
        replayer = GameReplayer(GameRecord.from_json(source_bytes.decode("utf-8")))
    except (ValueError, KeyError) as error:
        st.error(f"Kayıt okunamadı: {error}")
        st.stop()
    record = replayer.record
    total = len(replayer)
    record_id = hashlib.sha256(source_bytes).hexdigest()
    if st.session_state.get("replay_id") != record_id:
        st.session_state.replay_id = record_id
        st.session_state.replay_step = total

    def move(delta: int) -> None:
        st.session_state.replay_step = min(max(st.session_state.replay_step + delta, 0), total)

    bar = st.container(horizontal=True, vertical_alignment="bottom")
    bar.button("Başa", icon=":material/first_page:", on_click=move, args=(-total,))
    bar.button("Geri", icon=":material/chevron_left:", on_click=move, args=(-1,))
    bar.button("İleri", icon=":material/chevron_right:", on_click=move, args=(1,), type="primary")
    bar.button("Sona", icon=":material/last_page:", on_click=move, args=(total,))
    reveal = bar.toggle("Gemileri göster", value=True, key="replay_reveal")
    probs = bar.toggle("Gözleme göre olasılık haritası", value=False, key="replay_probs")
    step = st.slider("Adım", 0, total, key="replay_step")

    outcome = replayer.outcome_at(step)
    obs = replayer.observation_at(step)
    method, pmap = heat_map(obs) if probs else (None, None)
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        with st.container(border=True):
            st.html(board_title(f"{AGENT_SHORT.get(record.agent, record.agent)} · "
                                f"{record.board_size}×{record.board_size}",
                                f"tahta seed’i {record.board_seed} · {total} atış"))
            svg = board_svg(obs, replayer.board if reveal else None, pmap, outcome.cell if outcome else None)
            st.markdown(svg, unsafe_allow_html=True)
            st.html(legend_html(heat=pmap is not None, ships=reveal))
    with right:
        if outcome is None:
            st.html("<div class='ab-card'><div class='ab-card-title'>Adım</div>Başlangıç: henüz atış yok.</div>")
        else:
            css, label = RESULT_PILL[outcome.result]
            sunk = (f"<span class='ab-muted'>{outcome.sunk_ship.length}'lik gemi ({outcome.sunk_ship.label})</span>"
                    if outcome.sunk_ship else "")
            st.html(f"<div class='ab-card'><div class='ab-card-title'>Adım {step} / {total}</div>"
                    f"<div class='ab-decision'><div class='ab-decision-cell'>{outcome.label}</div>"
                    f"<div class='ab-decision-body'><div class='ab-row'><span class='ab-pill {css}'>{label}</span>"
                    f"{sunk}</div></div></div></div>")
        model = record.metadata.get("model") if isinstance(record.metadata, dict) else None
        if isinstance(model, dict) and isinstance(model.get("checkpoint"), str):
            st.text(f"Kaydedilen checkpoint · {model['checkpoint']}")
        if step > 0 and len(record.decision_times_ms) == total:
            st.caption(f"Kaydedilen karar süresi · {record.decision_times_ms[step - 1]:.2f} ms")
        if last_decision is not None:
            if step == last_decision.step:
                label = "Son atışın Q ve CSP haritalarını göster" if last_decision.csp_values is not None else (
                    "Son atışın Q haritasını göster")
                if st.toggle(label, key="replay_decision_maps"):
                    show_shot_decision(last_decision, show_maps=True)
            else:
                st.caption("Q ve CSP karar verilerini görmek için son atışa git.")
        elif record.agent in ("masked_dqn", "hybrid_dqn"):
            st.caption("Bu JSON kaydı atışları ve süreleri içerir. Q ve CSP karar haritaları Canlı Oyun’da görünür.")
        if probs and record.agent in ("masked_dqn", "hybrid_dqn"):
            st.caption("Tahtadaki olasılıklar, açık gözlemden replay sırasında hesaplanır.")
        st.html(game_stats(obs))
        st.html(fleet_status(obs))
