"""Display the published Phase 11 tables and plots using the saved results."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import altair as alt
import streamlit as st

from amiral_batti.config import CONFIGS

from .components import tr_num
from .state import AGENT_SHORT, ROOT, board_label

REPORT = ROOT / "reports" / "rl" / "evaluation"
FILES = ("summary.csv", "games.csv", "paired_summary.csv", "summary.json", "protocol.json", "verification.json")


@st.cache_data(show_spinner=False, max_entries=3)
def _read_results(directory: Path, signature: tuple) -> dict:
    """Aggregate the raw games into exact shot frequencies before passing them to Altair."""
    with (directory / "games.csv").open(encoding="utf-8", newline="") as stream:
        distribution = Counter(
            (row["board"], row["agent"], int(row["shots"]))
            for row in csv.DictReader(stream) if row["completed"] == "True"
        )
    with (directory / "summary.csv").open(encoding="utf-8", newline="") as stream:
        metrics = list(csv.DictReader(stream))
    with (directory / "paired_summary.csv").open(encoding="utf-8", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    return {
        "distribution": dict(distribution), "metrics": metrics, "pairs": pairs,
        "protocol": json.loads((directory / "protocol.json").read_text(encoding="utf-8")),
        "verification": json.loads((directory / "verification.json").read_text(encoding="utf-8")),
        "summary": json.loads((directory / "summary.json").read_text(encoding="utf-8")),
    }


def _display_name(agent: str) -> str:
    return "Masked DQN · seed 2026" if agent == "masked_dqn_2026" else AGENT_SHORT.get(agent, agent)


def show_heldout() -> None:
    try:
        signature = tuple(((stat := (REPORT / file).stat()).st_size, stat.st_mtime_ns) for file in FILES)
        _render_results(_read_results(REPORT, signature))
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("Bağımsız test kayıtları eksik veya okunamıyor. reports/rl/evaluation klasörünü kontrol edin.")


def _render_results(data: dict) -> None:
    size = st.segmented_control("Test tahtası boyutu", list(CONFIGS), default="10x10", required=True,
                                key="heldout_size", format_func=board_label)
    protocol, verification = data["protocol"], data["verification"]
    board_count = format(protocol["games"], ",").replace(",", ".")
    game_count = format(verification["validated_games"], ",").replace(",", ".")
    st.caption(f"Bağımsız test · test seed’i {protocol['seed']} · boyut başına {board_count} rastgele tahta · "
               f"toplam {game_count} ajan oyunu. "
               "Kurallara uygun her filo yerleşiminin seçilme olasılığı eşittir.")
    metrics = [r for r in data["metrics"] if r["board"] == size]
    ranked = sorted((r for r in metrics if r["agent"] not in ("oracle", "masked_dqn_2026")),
                    key=lambda row: float(row["mean"]))
    if not ranked:
        st.info("Seçilen boyutun bağımsız test sonuçları yok.")
        return

    rows = [{"Ajan": _display_name(r["agent"]), "Ortalama": float(r["mean"])} for r in ranked]
    order = [row["Ajan"] for row in rows]
    st.markdown("**Ortalama atış sayısı · bağımsız test**")
    st.altair_chart(alt.Chart(alt.Data(values=rows)).mark_bar(color="#2a78d6").encode(
        x=alt.X("Ortalama:Q", title="Ortalama atış"),
        y=alt.Y("Ajan:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
        tooltip=["Ajan:N", alt.Tooltip("Ortalama:Q", format=".2f")],
    ), width="stretch")
    st.dataframe([{
        "Ajan": _display_name(r["agent"]), "Ortalama": tr_num(float(r["mean"]), 2),
        "Medyan": float(r["median"]), "SD": tr_num(float(r["std"]), 2), "Min": int(r["minimum"]),
        "Maks": int(r["maximum"]), "P95": float(r["p95"]), "Tamamlanma": f"{float(r['completion_rate']):.1%}",
        "ms/atış": tr_num(float(r["mean_ms_per_shot"]), 4),
    } for r in ranked], hide_index=True, width="stretch")
    st.caption(f"Karar süresi, {verification['workers']} CPU worker ile toplanan karar ms / toplam atış.")

    agents = [r["agent"] for r in ranked]
    chosen = st.multiselect("Atış dağılımında gösterilecek ajanlar", agents,
                            default=["probabilistic", "datagenetics", "masked_dqn", "hybrid_dqn"],
                            format_func=_display_name, key="heldout_distribution_agents")
    frequencies = data["distribution"]
    distribution = [{"Atış": shots, "Oyun": frequencies.get((size, agent, shots), 0), "Ajan": _display_name(agent)}
                    for agent in chosen for shots in range(1, CONFIGS[size].num_cells + 1)]
    if distribution:
        st.altair_chart(alt.Chart(alt.Data(values=distribution)).mark_line(point=True).encode(
            x=alt.X("Atış:Q", scale=alt.Scale(zero=False)), y="Oyun:Q",
            color=alt.Color("Ajan:N", legend=alt.Legend(orient="bottom")), tooltip=["Ajan:N", "Atış:Q", "Oyun:Q"],
        ), width="stretch")
    else:
        st.caption("Dağılımı görmek için bir ajan seçin.")

    labels = {"published": "Yayımlanan checkpoint’ler", "matched_2026": "Eşleşen eğitim seed’i 2026"}
    view = st.segmented_control("DQN karşılaştırması", list(labels), default="published", required=True,
                                format_func=labels.__getitem__, key="heldout_comparison")
    pair = next((p for p in data["pairs"] if p["board"] == size and p["view"] == view
                 and p["candidate"] == "hybrid_dqn" and p["reference"] in ("masked_dqn", "masked_dqn_2026")), None)
    if pair is not None:
        normal = next(row for row in metrics if row["agent"] == pair["reference"])
        hybrid = next(row for row in metrics if row["agent"] == "hybrid_dqn")
        st.dataframe([{
            "Normal DQN": tr_num(float(normal["mean"]), 2), "Hybrid DQN": tr_num(float(hybrid["mean"]), 2),
            "Atış farkı": tr_num(float(pair["mean_saving"]), 2),
            "Hibrit tasarrufu": f"%{tr_num(float(pair['improvement_pct']), 2)}",
            "Daha az / eşit / daha çok": f"{pair['fewer']} / {pair['equal']} / {pair['more']}",
        }], hide_index=True, width="stretch")
        st.caption("Pozitif fark, hibrit modelin daha az atış yaptığını gösterir. Hibrit eğitim tek seed ile yapıldı.")

    oracle = next((r for r in metrics if r["agent"] == "oracle"), None)
    if oracle is not None:
        st.info(f"Oracle · ayrı referans · {tr_num(float(oracle['mean']), 2)} ortalama atış. "
                "Bir gemiye ilk isabetten sonra geminin tüm hücrelerini öğrenir.")
    overlap = data["summary"]["overlaps"][size]
    st.caption(f"Geçmiş kayıt taraması · eğitim eşleşmesi {overlap['train_match']} · validation eşleşmesi "
               f"{overlap['validation_match']} · test içi tekrar {overlap['repeat_layout']}. "
               "Sayaçlar erişilebilen geçmiş kayıtları kapsar.")
    with st.expander("Bağımsız test grafikleri · tüm tahta boyutları"):
        for filename, label in (("means.png", "Ortalama atış"), ("distribution.png", "Atış dağılımı")):
            path = REPORT / filename
            if path.is_file():
                st.image(str(path), caption=label, width="stretch")
        st.caption(f"Değerlendirme duvar süresi {tr_num(verification['seconds'], 2)} sn · "
                   "Kaynak reports/rl/evaluation")
