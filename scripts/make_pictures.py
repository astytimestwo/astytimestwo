# /// script
# requires-python = ">=3.10"
# dependencies = ["fonttools", "brotli", "uharfbuzz", "numpy", "scipy", "pillow", "resvg-py"]
# ///
"""Draws the profile's pictures. Run from the repository root:

    uv run scripts/make_pictures.py

The dyed cloth, the serif and the rounded cards follow stylewavv.com. The document with two eyes is
from goodmdreader.com. The cloth is made here from noise, so there are no photos in this repository.
"""
from __future__ import annotations

import base64
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import resvg_py
import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageFilter
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets"

INK, PAPER, CREAM = "#1b1918", "#fffdf9", "#f9f7f2"
YEL, LAV, ORANGE, MUTED, LINE = "#ffd447", "#9d8ac7", "#e8531f", "#77716b", "#dcd6cc"


# ---------------------------------------------------------------- text

class Font:
    def __init__(self, file: str):
        tt = TTFont(ROOT / "scripts" / "fonts" / file)
        tt.flavor = None
        buf = io.BytesIO()
        tt.save(buf)
        self.hb = hb.Font(hb.Face(buf.getvalue()))
        self.glyphs, self.order, self.upm = tt.getGlyphSet(), tt.getGlyphOrder(), tt["head"].unitsPerEm

    def shape(self, text: str):
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.hb, buf, {"kern": True, "liga": False})
        return list(zip(buf.glyph_infos, buf.glyph_positions))

    def width(self, text: str, size: float, track: float = 0) -> float:
        run = self.shape(text)
        return sum(p.x_advance for _, p in run) * size / self.upm + track * size * len(run)

    def draw(self, text: str, x: float, y: float, size: float, fill: str, anchor: str = "start", track: float = 0) -> str:
        s = size / self.upm
        x -= {"start": 0, "middle": .5, "end": 1}[anchor] * self.width(text, size, track)
        pen = SVGPathPen(self.glyphs, ntos=lambda v: f"{v:.2f}")
        for info, pos in self.shape(text):
            self.glyphs[self.order[info.codepoint]].draw(
                TransformPen(pen, (s, 0, 0, -s, x + pos.x_offset * s, y - pos.y_offset * s)))
            x += pos.x_advance * s + track * size
        return f'<path fill="{fill}" d="{pen.getCommands()}"/>'


SERIF = Font("LibreBaskerville-Regular.ttf")
ITALIC = Font("LibreBaskerville-Italic.ttf")
SANS = Font("GlacialIndifference-Bold.otf")
MONO = Font("dm-mono-latin-400-normal.woff2")
MONO5 = Font("dm-mono-latin-500-normal.woff2")


# ---------------------------------------------------------------- cloth

def rgb(c: str) -> np.ndarray:
    return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def noise(rng, h: int, w: int, cy: float, cx: float, octaves: int = 4) -> np.ndarray:
    """Soft noise from 0 to 1 whose blobs are about cy by cx pixels."""
    out = np.zeros((h, w))
    for o in range(octaves):
        gh, gw = int(h / cy * 2 ** o) + 3, int(w / cx * 2 ** o) + 3
        grid = Image.fromarray(rng.random((gh, gw)).astype("float32"))
        out += np.asarray(grid.resize((w, h), Image.BICUBIC), float) * .5 ** o
    lo, hi = np.percentile(out, [1, 99])
    return np.clip((out - lo) / (hi - lo), 0, 1)


def cloth(w: int, h: int, seed: int, base: str, dyes: list[tuple[str, float]], shade: float = 0) -> Image.Image:
    """Cloth dyed with each colour in turn. A dye's number is how much of the cloth it covers."""
    rng = np.random.default_rng(seed)
    img = np.ones((h, w, 3)) * rgb(base)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    k = w / 1000  # keeps the pattern the same size on every piece
    wy = yy + (noise(rng, h, w, 260 * k, 120 * k, 2) - .5) * 260 * k
    wx = xx + (noise(rng, h, w, 260 * k, 160 * k, 2) - .5) * 160 * k
    # Dye creeps along the threads, so its edge is a fringe of fine streaks.
    fringe = noise(rng, h, w, 46 * k, 5, 2) - .5 + .6 * (noise(rng, h, w, 5, 40 * k, 2) - .5)
    for colour, cover in dyes:
        field = map_coordinates(noise(rng, h, w, 520 * k, 300 * k, 2), [wy, wx], order=1, mode="reflect")
        edge = np.clip((field - (1 - cover) + fringe * .13) / .42 + .5, 0, 1)
        edge = edge * edge * (3 - 2 * edge)
        # Dye gathers in a darker line where it stopped spreading.
        rim = np.exp(-((edge - .25) / .2) ** 2) * .07
        img += (rgb(colour) - img) * (edge * (.8 + .2 * noise(rng, h, w, 60, 40)))[..., None]
        img *= (1 - rim)[..., None]
    # Threads: two sets of lines, slightly bent, each thread a little different.
    bend_y, bend_x = yy + noise(rng, h, w, 200, 160) * 14, xx + noise(rng, h, w, 160, 200) * 14
    weft = np.sin(bend_y * 2 * np.pi / 5) * (.4 + .6 * noise(rng, h, w, 3, 90, 2))
    warp = np.sin(bend_x * 2 * np.pi / 5) * (.4 + .6 * noise(rng, h, w, 90, 3, 2))
    img *= (1 + .05 * weft + .05 * warp + .1 * (noise(rng, h, w, 260, 70) - .5))[..., None]
    if shade:
        img *= (1 - shade * (1 - .35 * noise(rng, h, w, 500, 500, 2)))[..., None]
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype("uint8"))


def uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


_n = 0


def picture(img: Image.Image, x, y, w, h, r) -> str:
    global _n
    _n += 1
    return (f'<clipPath id="c{_n}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}"/></clipPath>'
            f'<image clip-path="url(#c{_n})" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" href="{uri(img)}"/>')


def clip(body: str, x, y, w, h, r) -> str:
    global _n
    _n += 1
    return f'<clipPath id="c{_n}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}"/></clipPath><g clip-path="url(#c{_n})">{body}</g>'


DYES = {
    # lavender and yellow from GoodMDReader, magenta and plum from Stylewavv
    "header": ("#8a76b8", [("#c9a13a", .42), ("#b0205f", .44), ("#46285e", .42), ("#2c6f78", .2)]),
    "reader": ("#e9e1f6", [("#9d8ac7", .62), ("#6f59a6", .34), ("#f0c64a", .2)]),
    "phone": ("#dfe9e6", [("#3f8f98", .58), ("#c8503f", .36), ("#2f3a86", .22)]),
    "header-narrow": ("#8a76b8", [("#c9a13a", .42), ("#b0205f", .44), ("#46285e", .42), ("#2c6f78", .2)]),
    "ember": ("#f1c07a", [("#dd6a2a", .6), ("#27191a", .42)]),
    "indigo": ("#e9edf5", [("#6f8fc4", .56), ("#2c3f86", .46), ("#171c3c", .2)]),
    "rose": ("#f4e6e6", [("#d8274f", .52), ("#7a3aa0", .28), ("#efb52c", .26)]),
}


# ---------------------------------------------------------------- shapes

def box(x, y, w, h, r, fill, extra="") -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" {extra}/>'


def line(d: str, colour: str, w: float, extra: str = "") -> str:
    return f'<path fill="none" stroke="{colour}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" d="{d}" {extra}/>'


def pill(x, y, text, t, dot=None, h=34) -> tuple[str, float]:
    tw = SANS.width(text, 15, .02)
    w = tw + (46 if dot else 32)
    b = box(x + .75, y + .75, round(w - 1.5, 1), h - 1.5, h / 2 - .75, t["pill"], f'stroke="{t["edge"]}" stroke-width="1.5"')
    if dot:
        b += f'<circle cx="{x + 20}" cy="{y + h / 2}" r="5.5" fill="{dot}"/>'
    return b + SANS.draw(text, x + (32 if dot else 16), y + h / 2 + 5.3, 15, t["text"], track=.02), w


def number(cx, cy, n, t) -> str:
    return (f'<circle cx="{cx}" cy="{cy}" r="20" fill="{t["pill"]}" stroke="{t["edge"]}" stroke-width="1.5"/>'
            + SANS.draw(f"{n:02d}", cx, cy + 5, 14, t["text"], "middle"))


def wrap(font: Font, text: str, size: float, width: float) -> list[str]:
    lines = [""]
    for word in text.split():
        trial = f"{lines[-1]} {word}".strip()
        if font.width(trial, size) > width:
            lines.append(word)
        else:
            lines[-1] = trial
    return lines


# ---------------------------------------------------------------- scenes, each 440 x 200

def s_frostline() -> str:
    b = ['<path fill="#d3e3f5" d="M44 46l22-16h138l20 16v114l-16 14H58l-14-14z"/>',
         '<path fill="#bdd3ec" d="M204 30l20 16v114l-16 14-8-16V54z"/>',
         # a window stuck inside
         '<g transform="rotate(-6 122 104)" opacity=".62">', box(74, 68, 98, 74, 8, PAPER), box(74, 68, 98, 16, 8, "#8fa9c9"),
         '<path fill="#5b7aa3" d="M113 98v28l24-14z"/></g>',
         line("M60 62l22-18M60 82l44-36", "#fff", 4), line("M190 148l-14-14 10-12", "#fff", 3)]
    for y, a, c, on in ((86, "tighten", "now", True), (134, "loosen", "wait", False)):
        b.append(MONO.draw(a, 254, y, 19, INK))
        cw = SANS.width(c, 16) + 26
        b.append(box(344, y - 21, round(cw, 1), 30, 15, INK if on else "none", f'stroke="{INK}" stroke-width="1.5"'))
        b.append(SANS.draw(c, 357, y - .5, 16, PAPER if on else INK))
    return "".join(b)


def s_zen() -> str:
    b = []
    for y, cmd, ok in ((60, "apt-get install jq", True), (108, "journalctl -b", True), (156, "rm -rf /", False)):
        b.append(MONO.draw(cmd, 40, y, 19, INK if ok else "#a49d95"))
        b.append(line(f"M380 {y - 6}l7 7 13-14", "#3e8a5f", 3) if ok else line(f"M383 {y - 12}l13 13m0-13l-13 13", ORANGE, 3))
        if ok:
            b.append(line(f"M40 {y + 19}H400", LINE, 1.5))
    return "".join(b)


def s_automatio() -> str:
    b = [box(48, 32, 344, 200, 14, "#fff", f'stroke="{LINE}" stroke-width="1.5"'),
         "".join(f'<circle cx="{70 + i * 15}" cy="52" r="4" fill="{LINE}"/>' for i in range(3)), box(124, 44, 246, 16, 8, "#f1ede5"),
         box(74, 84, 108, 40, 20, "none", f'stroke="{MUTED}" stroke-width="2" stroke-dasharray="5 6"'), SANS.draw("Buy", 128, 109.5, 16, MUTED, "middle"),
         line("M192 104c44 0 22 46 66 46", INK, 2.5, 'stroke-dasharray="1 8"'),
         box(268, 130, 104, 40, 20, ORANGE), SANS.draw("Buy", 320, 155.5, 16, "#fff", "middle"),
         box(74, 146, 92, 9, 4.5, "#ece7de"), box(74, 166, 126, 9, 4.5, "#ece7de")]
    return "".join(b)


def s_spscolour() -> str:
    bars = "".join(f'<path fill="{c}" d="M{38 + i * 23} 40h23.5v120h-23.5z"/>'
                   for i, c in enumerate(["#e4ded0", "#e8c93f", "#58b9b4", "#5fae5b", "#a765a8", "#cf5548", "#4a5fb5"]))
    b = [clip(bars, 38, 40, 161, 120, 14)]
    for y, name, z in ((68, "primaries", "9"), (107, "transfer", "16"), (146, "matrix", "9")):
        b += [MONO.draw(name, 232, y, 17, INK), MONO.draw("1", 342, y, 17, "#a49d95"),
              line(f"M360 {y - 6}h13m-5-5l5 5-5 5", "#a49d95", 2), MONO5.draw(z, 383, y, 17, ORANGE)]
    return "".join(b)


def s_ckast(screen: Image.Image) -> str:
    return "".join([
        box(40, 92, 114, 72, 9, INK), picture(screen, 46, 98, 102, 60, 5), f'<path fill="{INK}" d="M26 166h142l-5 9H31z"/>',
        "".join(line(f"M{180 + i * 11} {126 - i * 8}q{7 + i * 3} {8 + i * 8} 0 {16 + i * 16}", INK, 3.5) for i in range(3)),
        box(226, 28, 184, 120, 9, INK), picture(screen, 233, 35, 170, 106, 5),
        line("M268 151l-11 22M368 151l11 22", INK, 6)])


def s_wavvie(sleeve: Image.Image) -> str:
    b = [f'<circle cx="152" cy="100" r="62" fill="{INK}"/>',
         "".join(f'<circle cx="152" cy="100" r="{r}" fill="none" stroke="#45403c" stroke-width="1.2"/>' for r in (54, 46, 38, 30)),
         f'<circle cx="152" cy="100" r="20" fill="{ORANGE}"/><circle cx="152" cy="100" r="3" fill="{PAPER}"/>',
         picture(sleeve, 34, 36, 128, 128, 6)]
    for i, w in enumerate((92, 118, 74)):
        y = 58 + i * 42
        b += [f'<circle cx="256" cy="{y}" r="11" fill="none" stroke="{INK}" stroke-width="1.8"/>', line(f"M251 {y}h10M256 {y - 5}v10", INK, 1.8),
              box(280, y - 9, w, 7, 3.5, INK), box(280, y + 4, round(w * .6), 6, 3, "#cfc8bd")]
    return "".join(b)


def eyes(cx, cy, h) -> str:
    w, gap = h * .46, h * .84
    return (f'<g transform="translate({cx} {cy}) skewX(-10)" fill="{INK}">'
            + "".join(f'<rect x="{dx - w / 2:.1f}" y="{-h / 2:.1f}" width="{w:.1f}" height="{h}" rx="{w / 2:.1f}"/>' for dx in (-gap / 2, gap / 2)) + "</g>")


def documents(cx, cy, k) -> str:
    """Documents of every kind behind the one that is open."""
    b = []
    for i, pair, fill in ((2, (".xlsx", ".pptx"), "#ece5f6"), (1, (".docx", ".pdf"), PAPER)):
        for side, ext in zip((-1, 1), pair):
            b.append(f'<g transform="translate({side * (24 + i * 66)} {i * i * 5 - 14}) rotate({side * i * 5})">{box(-56, -66, 112, 340, 12, fill)}'
                     f'{MONO5.draw(ext, 44 * side, -38, 16, INK, "start" if side < 0 else "end")}</g>')
    b += [box(-62, -78, 124, 340, 13, YEL), eyes(0, -14, 50), box(-36, 44, 72, 7, 3.5, INK), box(-36, 60, 50, 7, 3.5, INK)]
    return f'<g transform="translate({cx} {cy}) scale({k})">{"".join(b)}</g>'


def phone(x, y, k) -> str:
    b = [line("M-500 72h490", INK, 6), box(-16, 61, 24, 22, 4, INK), box(0, 0, 300, 144, 24, INK), box(8, 8, 284, 128, 17, CREAM),
         f'<circle cx="276" cy="72" r="6" fill="{INK}"/>']
    for i, name in enumerate(["sshd", "tailscale", "claude code"]):
        b += [f'<circle cx="38" cy="{38 + i * 35}" r="5" fill="#3e8a5f"/>', MONO.draw(name, 56, 44 + i * 35, 19, INK)]
    return f'<g transform="translate({x} {y}) scale({k})">{"".join(b)}</g>'


def timelock(x, y, k) -> str:
    """The watch dial from the app, next to a secret that isn't readable yet."""
    b = [box(0, 0, 380, 168, 30, CREAM), f'<circle cx="86" cy="84" r="56" fill="{INK}"/>']
    for i in range(12):
        b.append(f'<path transform="rotate({i * 30} 86 84)" stroke="{CREAM}" stroke-width="{3 if i % 3 == 0 else 1.8}" stroke-linecap="round" d="M86 35v{9 if i % 3 == 0 else 7}"/>')
    b += [line("M86 84L66 70", "#8fb0f5", 5), line("M86 84L108 50", "#8fb0f5", 3.5), f'<circle cx="86" cy="84" r="4.5" fill="{YEL}"/>',
          SERIF.draw("Opens in", 172, 62, 19, MUTED), ITALIC.draw("7 days", 171, 100, 37, INK, track=-.03),
          "".join(f'<circle cx="{177 + i * 17}" cy="127" r="4.5" fill="#cfc8bd"/>' for i in range(10))]
    return f'<g transform="translate({x} {y}) scale({k})">{"".join(b)}</g>'


# ---------------------------------------------------------------- cards

def theme(dark: bool, tint: str) -> dict:
    if dark:
        return dict(bg="#232120", edge="#4a4643", pill="#2d2a28", text="#f9f7f2", muted="#b8b1a8")
    return dict(bg=tint, edge="#cfcac3", pill="#ffffff66", text=INK, muted="#5f5a55")


def title(text, x, y, size, t) -> str:
    if text != "GoodMDReader":
        return SERIF.draw(text, x, y, size, t["text"], track=-.035)
    a, m = SERIF.width("Good", size, -.03), SERIF.width("MD", size, -.03)
    return (SERIF.draw("Good", x, y, size, t["text"], track=-.03)
            + box(round(x + a, 1), round(y - size * .9, 1), round(m + size * .14, 1), round(size * 1.12, 1), size * .16, YEL)
            + SERIF.draw("MD", x + a + size * .09, y, size, INK, track=-.03)
            + SERIF.draw("Reader", x + a + m + size * .2, y, size, t["text"], track=-.03))


def card(n, name, desc, tag, dot, tint, scene, dark, on_cloth=None) -> tuple[int, int, str]:
    w, h = 480, 420
    t = theme(dark, tint)
    b = [box(.75, .75, w - 1.5, h - 1.5, 40, t["bg"], f'stroke="{t["edge"]}" stroke-width="1.5"')]
    panel = picture(on_cloth, 20, 20, 440, 200, 26) if on_cloth else box(20, 20, 440, 200, 26, CREAM)
    b += [panel, clip(f'<g transform="translate(20 20)">{scene}</g>', 20, 20, 440, 200, 26), title(name, 30, 268, 31, t)]
    lines = wrap(SERIF, desc, 16.5, w - 60)
    assert len(lines) <= 2, lines
    b += [SERIF.draw(l, 30, 302 + i * 27, 16.5, t["muted"]) for i, l in enumerate(lines)]
    b += [pill(30, 360, tag, t, dot)[0], number(430, 377, n, t)]
    return w, h + 14, "".join(b)  # clear space below, for when cards stack on a phone


def wide(n, name, desc, tag, dot, tint, scene, dark, on_cloth, flip) -> tuple[int, int, str]:
    """Words on one side, the picture on the other, swapping sides like the shop page does."""
    w, h = 1000, 380
    t = theme(dark, tint)
    px, tx = (24, 588) if flip else (456, 48)
    b = [box(.75, .75, w - 1.5, h - 1.5, 48, t["bg"], f'stroke="{t["edge"]}" stroke-width="1.5"'),
         picture(on_cloth, px, 24, 520, 332, 32), clip(f'<g transform="translate({px} 24)">{scene}</g>', px, 24, 520, 332, 32),
         number(tx + 20, 68, n, t), title(name, tx - 2, 178, 44 if name == "GoodMDReader" else 42, t)]
    b += [SERIF.draw(l, tx, 222 + i * 30, 18.5, t["muted"]) for i, l in enumerate(wrap(SERIF, desc, 18.5, 372))]
    b.append(pill(tx, 306, tag, t, dot)[0])
    return w, h + 17, "".join(b)


def header(narrow: bool, img: Image.Image) -> tuple[int, int, str]:
    w, h, size, x = (480, 500, 47, 36) if narrow else (1000, 460, 72, 60)
    g = dict(text=CREAM, pill="#1b191866", edge="#f9f7f266")
    y0 = 158 if narrow else 172
    step = size * 1.16
    b = [picture(img, 0, 0, w, h, 40 if narrow else 48), box(x, y0 - size * 1.55, 44, 1.5, 0, CREAM),
         SANS.draw("astytimestwo", x + 58, y0 - size * 1.55 + 6, 17, CREAM, track=.03)]
    fast = ITALIC.width("fast", size, -.04)
    rows = [("I build small,", 0), ("things,", 1)] + ([("and fix the", 2), ("tools I use", 3)] if narrow else [("and fix the tools I use", 2)])
    for text, i in rows:
        dx = fast + size * .36 if i == 1 else 0
        b.append(SERIF.draw(text, x - 2 + dx, y0 + i * step, size, CREAM, track=-.045))
    b.append(ITALIC.draw("fast", x + size * .08, y0 + step, size, CREAM, track=-.04))
    px = x
    for lang in ("Rust", "C++", "TypeScript", "Python"):
        s, pw = pill(px, h - (70 if narrow else 82), lang, g)
        b.append(s)
        px += pw + 10
    return w, h, "".join(b)


GH = {"Python": "#3572A5", "Shell": "#89e051", "TypeScript": "#3178c6", "C++": "#f34b7d", "JavaScript": "#f1e05a", "Closed beta": ORANGE}


def save(name: str, w: int, h: int, body: str) -> int:
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">{body}</svg>'
    png = bytes(resvg_py.svg_to_bytes(svg_string=svg, width=w * 2))
    file = OUT / f"{name}.webp"
    Image.open(io.BytesIO(png)).convert("RGBA").save(file, "WEBP", quality=84, method=6)
    return file.stat().st_size


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for old in [*OUT.glob("*.svg"), *OUT.glob("*.webp")]:
        old.unlink()
    pool = ProcessPoolExecutor()
    made = {k: pool.submit(cloth, w, h, seed, *DYES[k], *shade) for k, w, h, seed, *shade in (
        ("header", 2000, 920, 21, .2), ("header-narrow", 960, 1000, 21, .2), ("reader", 1040, 664, 5),
        ("phone", 1040, 664, 12), ("indigo", 1040, 664, 17), ("rose", 520, 330, 3), ("ember", 400, 400, 8))}
    made = {k: v.result() for k, v in made.items()}
    big, rose, ember = made, made["rose"], made["ember"]
    small = [
        (8, "frostline", "A site and app blocker for Linux that you can't talk your way out of", "Python", "#e6edf6", s_frostline()),
        (9, "zen-sudo", "Root for AI coding agents, limited to a fixed list of safe commands", "Shell", "#e5e9e6", s_zen()),
        (6, "automatio", "Browser scripts that find the button again after a site moves it", "TypeScript", "#f3e4dd", s_automatio()),
        (2, "spscolour", "Rewrites the colour tags in H.264 and HEVC, keeps every other bit", "C++", "#ece7f4", s_spscolour()),
        (5, "CKast", "Mirrors a PC to a Samsung TV at 60 fps over local Wi-Fi", "JavaScript", "#f1e3e6", s_ckast(rose)),
        (3, "wavvie-spotify-engine", "New songs from every artist you follow, saved to one playlist", "Python", "#f5ecd8", s_wavvie(ember)),
    ]
    large = [
        ("goodmdreader", 1, "GoodMDReader", "The small, fast app that opens almost all document files", "Closed beta", "#ece7f4", "reader", documents(260, 150, 1.12), documents(220, 104, .92), False),
        ("s10-linux-server", 7, "s10-linux-server", "An old Galaxy S10 running real Linux as a silent 24/7 home server", "Shell", "#e0ebea", "phone", phone(104, 76, 1.25), phone(92, 30, .97), False),
        ("gods-hands", 4, "gods-hands", "Locks text and files until a time you choose. Nobody can open them early, not even you", "Python", "#e6e9f3", "indigo", timelock(51, 73, 1.1), timelock(41, 20, .95), True),
    ]
    jobs = [("header", *header(False, made["header"])), ("header-narrow", *header(True, made["header-narrow"]))]
    for mode in ("light", "dark"):
        d = mode == "dark"
        for n, name, desc, tag, tint, scene in small:
            jobs.append((f"{name}-{mode}", *card(n, name, desc, tag, GH[tag], tint, scene, d)))
        for slug, n, name, desc, tag, tint, c, scene, mini, flip in large:
            jobs.append((f"{slug}-{mode}", *wide(n, name, desc, tag, GH[tag], tint, scene, d, big[c], flip)))
            jobs.append((f"{slug}-narrow-{mode}", *card(n, name, desc, tag, GH[tag], tint, mini, d, big[c])))
    total = sum(pool.map(save, *zip(*jobs)))
    print(f"wrote {len(jobs)} pictures, {total // 1024} KB in all")


if __name__ == "__main__":
    main()
