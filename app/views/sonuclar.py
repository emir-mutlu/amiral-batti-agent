"""Sonuçlar: ana deneyin ve zor rakip deneyinin özeti (sunumda kullanmak için)."""

from __future__ import annotations

import csv

import altair as alt
import streamlit as st

from amiral_batti.config import CONFIGS

from app.ui.heldout import show_heldout
from app.ui.components import stat_cards, tr_num
from app.ui.state import AGENT_SHORT, RESULTS, adversarial_results, board_label, main_results

MAIN_AGENTS = ["random", "hunt_target", "hunt_target_parity", "hunt_target_plus", "probabilistic", "oracle"]
AGENT_COLORS = {"random": "#2a78d6", "hunt_target": "#eb6834", "hunt_target_parity": "#1baf7a",
                "hunt_target_plus": "#eda100", "probabilistic": "#7b4fd6", "oracle": "#e87ba4",
                "datagenetics": "#5d6b7c"}
FIGURES = RESULTS / "figures"


@st.cache_data(show_spinner=False)
def win_rates() -> dict:
    path = RESULTS / "main_win_rates.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {(r["config"], r["agent"], r["opponent"]): float(r["match_win_rate"]) for r in csv.DictReader(f)}


def percentile(values, q: float) -> float:
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


view = st.segmented_control("Deney", ["Klasik deneyler", "Eğitilmiş DQN ve klasik ajanlar"], default="Klasik deneyler",
                            required=True, key="results_view")
if view == "Eğitilmiş DQN ve klasik ajanlar":
    show_heldout()
    st.stop()

results = main_results()
if not results:
    st.warning("`results/main_games.csv` bulunamadı. Önce `python experiments/run_main_experiment.py` çalıştırın.")
    st.stop()

top = st.container(horizontal=True, vertical_alignment="center")
size = top.segmented_control("Tahta", list(CONFIGS), default="10x10", required=True, key="results_size",
                             format_func=board_label, label_visibility="collapsed")
top.caption(f"Ana deney: 6 ajan, **aynı 1.000 tahtada** · gemiler {', '.join(map(str, CONFIGS[size].ship_lengths))} "
            "· düşük atış daha iyi")

prob, base, oracle = (results[(size, a)] for a in ("probabilistic", "hunt_target_plus", "oracle"))
saving = base["mean"] - prob["mean"]
closed = saving / (base["mean"] - oracle["mean"])
win = win_rates().get((size, "probabilistic", "hunt_target_plus"))
st.html(stat_cards([
    ("Olasılıksal ajan", tr_num(prob["mean"]), f"ortalama atış · medyan {prob['median']:g}", "accent"),
    ("En güçlü baseline", tr_num(base["mean"]), "hunt-target + dama + batan gemi", ""),
    ("Oracle (üst sınır)", tr_num(oracle["mean"]), "ilk isabette gemi açıklanır", ""),
    ("Tasarruf", f"%{tr_num(100 * saving / base['mean'])}", f"{tr_num(saving, 2)} atış daha az", "good"),
    ("Kapatılan fark", f"%{100 * closed:.0f}", "baseline → oracle arası", "good"),
    ("Maç kazanma oranı", tr_num(win, 2) if win is not None else "–", "en güçlü baseline'a karşı", ""),
]))
st.space("small")

left, right = st.columns([1, 1.15], gap="large")
rows = []
for agent in MAIN_AGENTS:
    r = results[(size, agent)]
    rows.append({"ajan": AGENT_SHORT[agent], "kod": agent, "ortalama": r["mean"], "alt": r["mean"] - r["ci"],
                 "üst": r["mean"] + r["ci"], "medyan": r["median"], "etiket": tr_num(r["mean"])})
with left:
    with st.container(border=True):
        st.markdown("**Ortalama atış sayısı** (± %95 güven aralığı)")
        order = [AGENT_SHORT[a] for a in MAIN_AGENTS]
        color = alt.Color("kod:N", scale=alt.Scale(domain=MAIN_AGENTS, range=[AGENT_COLORS[a] for a in MAIN_AGENTS]),
                          legend=None)
        base_chart = alt.Chart(alt.Data(values=rows))
        bars = base_chart.mark_bar(cornerRadiusEnd=4, height=22).encode(
            y=alt.Y("ajan:N", sort=order, title=None, axis=alt.Axis(labelLimit=240)),
            x=alt.X("ortalama:Q", title="Ortalama atış",
                    scale=alt.Scale(domain=[0, 1.12 * max(r["üst"] for r in rows)], nice=False)),
            color=color, tooltip=["ajan:N", alt.Tooltip("ortalama:Q", format=".2f"), "medyan:Q"])
        rules = base_chart.mark_rule(color="#14213d").encode(y=alt.Y("ajan:N", sort=order), x="alt:Q", x2="üst:Q")
        labels = base_chart.mark_text(align="left", dx=6, color="#14213d", fontWeight=600).encode(
            y=alt.Y("ajan:N", sort=order), x="üst:Q", text="etiket:N")
        st.altair_chart((bars + rules + labels).properties(height=280), width="stretch")
with right:
    with st.container(border=True):
        st.markdown("**Tamamlanma eğrisi**: k atış içinde biten oyunların oranı")
        curve = []
        cells = CONFIGS[size].num_cells
        for agent in MAIN_AGENTS:
            shots = sorted(results[(size, agent)]["shots"])
            j = 0
            for x in range(0, cells + 1):
                while j < len(shots) and shots[j] <= x:
                    j += 1
                curve.append({"atış": x, "oran": 100 * j / len(shots), "ajan": AGENT_SHORT[agent], "kod": agent})
        lines = alt.Chart(alt.Data(values=curve)).mark_line(strokeWidth=2.4).encode(
            x=alt.X("atış:Q", title="Atış sayısı"),
            y=alt.Y("oran:Q", title="Bitmiş oyun (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("ajan:N", sort=[AGENT_SHORT[a] for a in MAIN_AGENTS],
                            scale=alt.Scale(domain=[AGENT_SHORT[a] for a in MAIN_AGENTS],
                                            range=[AGENT_COLORS[a] for a in MAIN_AGENTS]),
                            legend=alt.Legend(orient="bottom", columns=2, title=None, labelLimit=260)),
            tooltip=["ajan:N", "atış:Q", alt.Tooltip("oran:Q", format=".1f")])
        st.altair_chart(lines.properties(height=280), width="stretch")

with st.container(border=True):
    st.markdown("**Ayrıntılı tablo**")
    table = []
    for agent in MAIN_AGENTS:
        r = results[(size, agent)]
        table.append({"Ajan": AGENT_SHORT[agent], "Ortalama": tr_num(r["mean"], 2), "± %95 GA": tr_num(r["ci"], 2),
                      "Medyan": tr_num(r["median"], 0 if float(r["median"]).is_integer() else 1),
                      "%90": tr_num(percentile(r["shots"], 0.9), 0), "En kötü": str(max(r["shots"])),
                      "ms/atış": tr_num(r["ms"], 4 if r["ms"] < 1 else 1)})
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Kaynak: `results/main_games.csv` (`python experiments/run_main_experiment.py`). ms/atış paralel "
               "çalıştırmada ölçüldü; tek süreç ölçümü: `results/decision_time.md`.")

adv = adversarial_results()
if adv:
    with st.container(border=True):
        st.markdown("**Ek deney: zor rakip** — gemiler ajanın boş tahtada en düşük olasılık verdiği kenar "
                    "hücrelerine kaydırılır (aynı 1.000 seed)")
        adv_rows = []
        for agent in ("random", "hunt_target_plus", "probabilistic", "datagenetics"):
            if (size, agent) not in adv:
                continue
            uniform = results.get((size, agent), {}).get("mean")
            hard = adv[(size, agent)]["mean"]
            adv_rows.append({"Ajan": AGENT_SHORT[agent], "Düzgün tahtalar": tr_num(uniform, 2) if uniform else "–",
                             "Zor rakip": tr_num(hard, 2),
                             "Fark": ("+" if hard >= uniform else "") + tr_num(hard - uniform, 2) if uniform else "–"})
        st.dataframe(adv_rows, hide_index=True, width="stretch")
        st.caption("Olasılıksal ajan her tahtada ~4,5 atış kötüleşir; en güçlü baseline etkilenmez. Ayrıntı: "
                   "`results/adversarial_summary.md`, final raporu §8.4.")

with st.expander("Rapor grafikleri"):
    figure_tabs = [("Ana deney", "ana_ortalama_atis.png"), ("Kazanma oranı", "ana_kazanma_orani.png"),
                   ("Karar süresi", "ana_karar_suresi.png"), ("Zor rakip", "zor_rakip.png"),
                   ("Zor tahtalar", "zor_tahtalar.png"), ("Örnek sayısı", "ornek_sayisi.png"),
                   ("Çözücü süresi", "cozucu_sure.png"), ("Adım adım oyun", "oyun_adim_adim.png")]
    available = [(t, f) for t, f in figure_tabs if (FIGURES / f).exists()]
    if available:
        for tab, (_, name) in zip(st.tabs([title for title, _ in available]), available):
            tab.image(str(FIGURES / name), width="stretch")
