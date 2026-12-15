"""Tahtanın SVG olarak çizimi (saf fonksiyonlar; Streamlit'e bağlı değil, test edilebilir)."""

from __future__ import annotations

from html import escape

from amiral_batti.board import Board, Cell, Placement, cell_to_label
from amiral_batti.observation import CellState, Observation
from amiral_batti.probability import ProbabilityMap

from .theme import BEST, BLUE_RAMP, HIT, INK, MISS, MISS_DOT, MUTED, NAVY, SHIP, SUNK, WATER

CELL = 40          # SVG birimi cinsinden hücre boyu
GAP = 3            # hücreler arası boşluk
MARGIN = 26        # koordinat etiketleri için kenar boşluğu
ZERO = "#eef1f5"   # olasılığı sıfır (elenmiş) hücre
MAX_BEST_MARKS = 4


def ramp_color(p: float) -> str:
    """0..0.75 aralığını açık maviden koyu maviye eşler (0.75 üstü en koyu ton)."""
    t = min(max(p, 0.0) / 0.75, 1.0) * (len(BLUE_RAMP) - 1)
    i = min(int(t), len(BLUE_RAMP) - 2)
    f = t - i
    a, b = BLUE_RAMP[i], BLUE_RAMP[i + 1]
    rgb = [round(int(a[k:k + 2], 16) * (1 - f) + int(b[k:k + 2], 16) * f) for k in (1, 3, 5)]
    return "#" + "".join(f"{v:02x}" for v in rgb)


def fmt_p(p: float, digits: int = 2) -> str:
    """Olasılığı ondalık virgülle yazar: 0.245 -> '0,25'."""
    return f"{p:.{digits}f}".replace(".", ",")


def _xy(cell: Cell) -> tuple[float, float]:
    r, c = cell
    return MARGIN + c * CELL, MARGIN + r * CELL


def _hull(placement: Placement, fill: str, stroke: str, width: float, dash: str = "", opacity: float = 1.0) -> str:
    """Bir geminin bütün hücrelerini kaplayan yuvarlatılmış gövde."""
    cells = placement.cells
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    x0, y0 = _xy((min(rows), min(cols)))
    w = (max(cols) - min(cols) + 1) * CELL - GAP
    h = (max(rows) - min(rows) + 1) * CELL - GAP
    inset = 4
    dash_attr = f" stroke-dasharray='{dash}'" if dash else ""
    return (f"<rect x='{x0 + inset:.1f}' y='{y0 + inset:.1f}' width='{w - 2 * inset:.1f}' "
            f"height='{h - 2 * inset:.1f}' rx='{(min(w, h) - 2 * inset) / 2:.1f}' fill='{fill}' "
            f"fill-opacity='{opacity}' stroke='{stroke}' stroke-width='{width}'{dash_attr}/>")


def _cross(x: float, y: float, color: str) -> str:
    s, e = 12, CELL - GAP - 12
    return (f"<path d='M{x + s} {y + s} L{x + e} {y + e} M{x + e} {y + s} L{x + s} {y + e}' stroke='{color}' "
            f"stroke-width='3.4' stroke-linecap='round'/>")


def board_svg(obs: Observation, board: Board | None = None, pmap: ProbabilityMap | None = None,
              last: Cell | None = None, max_width: int = 560, show_best: bool = True,
              label: str = "Amiral Battı tahtası") -> str:
    """Gözlemi SVG olarak çizer.

    ``board`` verilirse gizli gemiler gövde olarak gösterilir; ``pmap`` verilirse bilinmeyen hücreler
    olasılık rengini ve değerini taşır, en olası hücre(ler) kesikli yeşil çerçeveyle işaretlenir.
    ``last`` son atışın hücresidir (lacivert çerçeve).
    """
    n = obs.size
    size = MARGIN + n * CELL
    max_width = min(max_width, 62 * n + 50)       # küçük tahtalar dev hücrelere büyümesin
    best = set(pmap.most_likely_cells(exclude=obs.shot_cells)) if (pmap is not None and show_best) else set()
    if len(best) > MAX_BEST_MARKS:     # çok sayıda eşit hücre varsa çerçeve bilgi taşımaz, kalabalık yapar
        best = set()
    # viewBox birimleri ekranda ~max_width/size kat büyür; yazılar her tahtada benzer piksel boyunda kalsın
    scale = max_width / (size + 4)
    axis_font = round(13 / scale, 1)
    font = round((15 if n <= 8 else 13) / scale, 1)
    parts = [f"<svg viewBox='0 0 {size + 4} {size + 4}' width='100%' role='img' aria-label='{escape(label)}' "
             f"style='max-width:{max_width}px;display:block;margin:0 auto' "
             f"font-family='Source Sans Pro, Segoe UI, Helvetica Neue, Arial, sans-serif'>"]

    for c in range(n):
        x = MARGIN + c * CELL + (CELL - GAP) / 2
        parts.append(f"<text x='{x:.1f}' y='{MARGIN - 8}' text-anchor='middle' font-size='{axis_font}' "
                     f"fill='{MUTED}' font-weight='600'>{chr(65 + c)}</text>")
    for r in range(n):
        y = MARGIN + r * CELL + (CELL - GAP) / 2 + axis_font / 2.8
        parts.append(f"<text x='{MARGIN - 9}' y='{y:.1f}' text-anchor='end' font-size='{axis_font}' "
                     f"fill='{MUTED}' font-weight='600'>{r + 1}</text>")

    # 1) hücre zeminleri
    for r in range(n):
        for c in range(n):
            cell = (r, c)
            x, y = _xy(cell)
            state = obs.state_of(cell)
            fill = {CellState.MISS: MISS, CellState.HIT: HIT, CellState.SUNK: SUNK}.get(state, WATER)
            title = cell_to_label(cell)
            if state is CellState.UNKNOWN and pmap is not None:
                p = min(pmap.probability(cell), 1.0)
                fill = ramp_color(p) if p > 0 else ZERO
                title += f" · olasılık {fmt_p(p, 3)}"
            parts.append(f"<rect x='{x}' y='{y}' width='{CELL - GAP}' height='{CELL - GAP}' rx='6' fill='{fill}'>"
                         f"<title>{title}</title></rect>")

    # 2) gemi gövdeleri: batanlar her zaman, gizli gemiler istenirse
    sunk = set(obs.sunk_ships)
    if board is not None:
        for placement in board.placements:
            if placement in sunk:
                continue
            if pmap is None:
                parts.append(_hull(placement, SHIP, SHIP, 0, opacity=0.92))
            else:
                parts.append(_hull(placement, "none", NAVY, 2.2, dash="5 3"))
    for placement in obs.sunk_ships:
        parts.append(_hull(placement, "none", "#ffffff", 2, opacity=1.0))

    # 3) işaretler ve olasılık değerleri
    for r in range(n):
        for c in range(n):
            cell = (r, c)
            x, y = _xy(cell)
            cx, cy = x + (CELL - GAP) / 2, y + (CELL - GAP) / 2
            state = obs.state_of(cell)
            if state is CellState.MISS:
                parts.append(f"<circle cx='{cx}' cy='{cy}' r='4.2' fill='{MISS_DOT}'/>")
            elif state in (CellState.HIT, CellState.SUNK):
                parts.append(_cross(x, y, "#ffffff"))
            elif pmap is not None:
                p = min(pmap.probability(cell), 1.0)
                if p <= 0:      # elenmiş hücre: soluk küçük sıfır
                    parts.append(f"<text x='{cx}' y='{cy + font / 3.2:.1f}' text-anchor='middle' "
                                 f"font-size='{font * 0.8:.1f}' fill='{MUTED}' fill-opacity='0.55'>0</text>")
                    continue
                color = "#ffffff" if p > 0.4 else INK
                weight = "700" if cell in best else "500"
                parts.append(f"<text x='{cx}' y='{cy + font / 2.8:.1f}' text-anchor='middle' font-size='{font}' "
                             f"fill='{color}' font-weight='{weight}'>{fmt_p(p)}</text>")
            elif board is not None and board.ship_at(cell) is not None:
                parts.append(f"<circle cx='{cx}' cy='{cy}' r='3' fill='#ffffff' fill-opacity='0.55'/>")

    # 4) çerçeveler: en olası hücre(ler) ve son atış
    for cell in best:
        x, y = _xy(cell)
        parts.append(f"<rect x='{x + 1.5}' y='{y + 1.5}' width='{CELL - GAP - 3}' height='{CELL - GAP - 3}' rx='5' "
                     f"fill='none' stroke='{BEST}' stroke-width='3' stroke-dasharray='6 3.5'/>")
    if last is not None:
        x, y = _xy(last)
        parts.append(f"<rect x='{x - 1.5}' y='{y - 1.5}' width='{CELL - GAP + 3}' height='{CELL - GAP + 3}' rx='8' "
                     f"fill='none' stroke='{NAVY}' stroke-width='3.2'/>")
    parts.append("</svg>")
    return "".join(parts)


def legend_html(heat: bool = False, ships: bool = False) -> str:
    """Tahtanın altındaki renk açıklaması."""
    items = [
        (WATER, "bilinmiyor"), (MISS, "ıskalama"), (HIT, "isabet"), (SUNK, "batan gemi"),
    ]
    html = ["<div class='ab-legend'>"]
    for color, text in items:
        border = "border:1px solid #cfd8e4;" if color in (WATER, MISS) else ""
        html.append(f"<span><i style='background:{color};{border}'></i>{text}</span>")
    if ships:
        html.append(f"<span><i style='background:{SHIP}'></i>gizli gemi</span>")
    if heat:
        gradient = ",".join(BLUE_RAMP)
        html.append(f"<span><i style='width:44px;background:linear-gradient(90deg,{gradient})'></i>"
                    "olasılık 0 → 0,75+</span>")
        html.append(f"<span><i style='background:none;border:2.5px dashed {BEST}'></i>en olası hücre</span>")
    html.append(f"<span><i style='background:none;border:2.5px solid {NAVY}'></i>son atış</span>")
    html.append("</div>")
    return "".join(html)


def decision_grid_svg(size: int, values: tuple[float, ...], legal: tuple[bool, ...],
                      action: int, *, label: str, probability_scale: bool = False) -> str:
    """Draw a decision-time grid without access to the game board."""
    eligible = [value for value, allowed in zip(values, legal, strict=True) if allowed]
    lo, hi = (0.0, 1.0) if probability_scale else (min(eligible), max(eligible))
    span = hi - lo
    extent = size * CELL + MARGIN + 3
    title = escape(label)
    parts = [f"<svg viewBox='0 0 {extent} {extent}' role='img' aria-label='{title}' "
             "style='width:100%;max-width:440px;display:block;margin:auto'>"]
    for i in range(size):
        axis = MARGIN + i * CELL + (CELL - GAP) / 2
        parts.append(f"<text x='{axis}' y='17' text-anchor='middle' fill='{MUTED}'>{chr(65 + i)}</text>")
        parts.append(f"<text x='12' y='{axis + 5}' text-anchor='middle' fill='{MUTED}'>{i + 1}</text>")
    for i, (value, allowed) in enumerate(zip(values, legal, strict=True)):
        row, col = divmod(i, size)
        x, y = _xy((row, col))
        ratio = ((value - lo) / span if span else 0.5) if allowed else 0.0
        fill = ramp_color(ratio * 0.75) if allowed else ZERO
        text = fmt_p(value) if allowed else "–"
        color = "#fff" if ratio >= 0.65 else INK
        stroke = NAVY if i == action else "none"
        cell_title = f"{cell_to_label((row, col))} · {title} {text}" if allowed else f"{cell_to_label((row, col))} · maskeli"
        if i == action:
            cell_title += " · seçilen atış"
        parts.append(f"<rect x='{x}' y='{y}' width='{CELL-GAP}' height='{CELL-GAP}' rx='5' fill='{fill}' "
                     f"stroke='{stroke}' stroke-width='3'><title>{cell_title}</title></rect>")
        parts.append(f"<text x='{x+(CELL-GAP)/2}' y='{y+23}' text-anchor='middle' fill='{color}' "
                     f"font-size='10' pointer-events='none'>{text}</text>")
    return "".join(parts) + "</svg>"
