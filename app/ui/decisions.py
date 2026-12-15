"""Render an RL decision already made by a game session."""

from statistics import fmean

import streamlit as st

from amiral_batti.board import cell_to_label

from .board import decision_grid_svg, fmt_p

CSP_LABELS = {
    "exact": "CSP olasılığı · tam sayım",
    "monte_carlo": "CSP olasılığı · Monte Carlo tahmini",
    "approx": "CSP yaklaşık yoğunluğu · göreli puan",
}


def show_checkpoint(release, session) -> None:
    st.caption(f"CPU · `{release.path}` · SHA-256 `{release.sha256[:12]}`")
    if session.decision_times_ms:
        last = fmt_p(session.decision_times_ms[-1])
        mean = fmt_p(fmean(session.decision_times_ms))
        st.caption(f"Karar süresi · son {last} ms · ortalama {mean} ms")


def show_decision(agent, *, show_maps: bool) -> None:
    show_shot_decision(agent.last_decision, show_maps=show_maps)


def show_shot_decision(decision, *, show_maps: bool) -> None:
    if decision is None:
        st.caption("Karar değerleri ilk atıştan sonra gösterilir.")
        return
    cell = cell_to_label(divmod(decision.action, decision.size))
    st.caption(f"Atış {decision.step} · {cell} · Q = {fmt_p(decision.q_values[decision.action])} · "
               "en yüksek yasal Q değeri")
    if not show_maps:
        return
    st.markdown("**Q değeri · beklenen toplam ödül**")
    st.html(decision_grid_svg(decision.size, decision.q_values, decision.legal, decision.action, label="Q değeri"))
    st.caption("Son atıştan önceki değerler. Çerçeve seçilen hücreyi, çizgi maskeli hücreyi gösterir.")
    if decision.csp_values is not None:
        label = CSP_LABELS[decision.csp_method]
        st.markdown(f"**{label}**")
        st.html(decision_grid_svg(decision.size, decision.csp_values, decision.legal, decision.action,
                                  label=label, probability_scale=True))
        st.caption("Bu harita ağın son kararında kullanılan girdidir.")
