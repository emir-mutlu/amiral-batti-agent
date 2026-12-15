"""Hakkında: yöntem, tahtalar, semboller ve ekip."""

from __future__ import annotations

import streamlit as st

from amiral_batti.config import CONFIGS
from amiral_batti.utils import fmt_int

from app.ui.board import legend_html

LAYOUTS = {"6x6": "56.824", "8x8": "19.999.324", "10x10": "≈ 15 milyar"}

st.markdown("### Ajan nasıl karar veriyor?")
steps = [
    ("Gözlem → CSP", "Iskalamalar, isabetler ve batan gemiler bir kısıt tatmini problemine çevrilir: her batmamış "
                     "gemi bir değişken, alanı tahtaya sığan konumları; kısıtlar çakışmama, ıskalama, isabet "
                     "kapsama, batmamışlık."),
    ("Tutarlı yerleşimler", "Geri izlemeli çözücü (MRV, ileri kontrol, simetri kırma) gözlemlerle çelişmeyen "
                            "bütün filo yerleşimlerini bulur. Çok fazlaysa düzgün dağılımlı Monte Carlo "
                            "örnekleri çekilir (N = 1.000)."),
    ("Hücre olasılığı", "Her hücre için P = onu kaplayan yerleşim sayısı / bütün yerleşimler. Her geçerli "
                        "yerleşim eşit olası kabul edildiğinden bu, kesin sonsal olasılıktır."),
    ("En olası hücreye ateş", "Ateş edilmemiş hücreler arasında olasılığı en yüksek olan seçilir. Ayrı bir "
                              "\"hunt/target\" kuralı yoktur; isabet gelince komşular kendiliğinden öne çıkar."),
]
st.html("<div class='ab-steps'>" + "".join(
    f"<div class='ab-step'><div class='ab-step-num'>{i}</div><h4>{title}</h4><p>{text}</p></div>"
    for i, (title, text) in enumerate(steps, start=1)) + "</div>")

left, right = st.columns([1.1, 1], gap="large")
with left:
    st.markdown("### Tahtalar")
    st.dataframe([{"Tahta": name.replace("x", "×"), "Gemiler": ", ".join(map(str, cfg.ship_lengths)),
                   "Gemi hücresi": cfg.total_ship_cells, "Boş tahtada tutarlı yerleşim": LAYOUTS[name]}
                  for name, cfg in CONFIGS.items()], hide_index=True, width="stretch")
    st.markdown("### Ajanlar")
    st.markdown("""
| Ajan | Kural | Rol |
|---|---|---|
| Rastgele | Ateş edilmemiş hücrelerden rastgele | alt sınır |
| Hunt-target (+ dama, + batan gemi) | İsabete kadar ara, sonra komşuları dene | baseline |
| **Olasılıksal ajan** | CSP + hücre olasılığı (tam sayım / Monte Carlo) | **ana yöntem** |
| Oracle | Aynı arama; ilk isabette geminin yeri açıklanır | üst sınır |
| DataGenetics yoğunluğu | Gemiler ayrı sayılır, isabetlere ağırlık verilir | karşılaştırma |
| Masked DQN | Açık gözlemi kodlar, izin verilen hücreler arasında en yüksek Q değerini seçer | öğrenen ajan |
| CSP + Masked DQN | Aynı gözleme CSP haritasını ek özellik olarak verir | hibrit ajan |
""")
with right:
    st.markdown("### Semboller")
    st.html(legend_html(heat=True, ships=True))
    st.markdown("""
- **Kalın lacivert çerçeve:** son atış · **kesikli yeşil çerçeve:** haritadaki en olası hücre
- **Isı haritası:** küçük durumda tam sayım (kesin), büyük durumda 2.000 örnekli Monte Carlo
- **Zor rakip:** gemiler ajanın boş tahtada en az olası bulduğu kenar hücrelerine kaydırılır
""")
    st.caption("Q değeri beklenen toplam ödülü ifade eder. CSP haritası tam sayımda olasılık, örneklemede "
               "tahmin, yaklaşık yöntemde göreli yoğunluk gösterir. Demo kararları yayımlanan CPU modellerinden gelir.")
    st.markdown("### Varsayımlar")
    st.markdown("""
Gemiler yatay ya da dikeydir, birbirine değebilir, çakışmaz. Gemi batınca hücreleri bildirilir. Rakip
gemilerini düzgün rastgele yerleştirir (zor rakip seçeneği bu varsayımı bilerek bozar).
""")
    st.markdown("### Ekip")
    st.markdown("Yapay Zekâ dersi · Grup 2 — Emir Mutlu, Toprak Gürsoy, Furkan Aydın, Recep Eray Genç, Bertuğ Has")
    st.caption(f"Final raporu: `docs/09_final_rapor.md` · ana deney: {fmt_int(3000)} tahta × 6 ajan")
