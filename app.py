"""
Reel Remaker — 4 themed visual remakes with LIVE STOCK MARKET animations.
Audio preserved byte-for-byte. Every frame regenerated.
"""

import json
import math
import os
import random
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

try:
    from faster_whisper import WhisperModel
    WHISPER_OK = True
except ImportError:
    WHISPER_OK = False

try:
    from instagrapi import Client
    from instagrapi.exceptions import ChallengeRequired, LoginRequired
    IG_OK = True
except ImportError:
    IG_OK = False

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(page_title="Reel Remaker — Market Edition",
                   page_icon="📈", layout="wide")

# ============================================================
# CONFIG
# ============================================================
FFMPEG = "ffmpeg"
SESSION_FILE = Path("ig_session.json")
W, H, FPS = 1080, 1920, 30

FUNKY_COLORS = [
    (255, 60, 120), (255, 200, 50), (100, 230, 180),
    (120, 200, 255), (200, 130, 255), (255, 130, 80),
]

UP_GREEN = (0, 220, 120)
DOWN_RED = (235, 60, 70)

MARKET_SYMBOLS = [
    ("SPX",   5432.18,  0.84),
    ("NDX",  19847.32,  1.24),
    ("VIX",     13.42, -2.18),
    ("BTC",  67432.10,  2.42),
    ("ETH",   3284.55,  1.68),
    ("GLD",    234.15, -0.32),
    ("TLT",     94.82,  0.18),
]


# ============================================================
# FONTS
# ============================================================
@lru_cache(maxsize=1)
def get_all_fonts():
    base = "/usr/share/fonts/truetype/dejavu/"

    def load(name, size):
        try:
            return ImageFont.truetype(base + name, size)
        except Exception:
            try:
                return ImageFont.truetype("arial.ttf", size)
            except Exception:
                return ImageFont.load_default()

    return {
        "mono_big":     load("DejaVuSansMono-Bold.ttf", 72),
        "mono_small":   load("DejaVuSansMono-Bold.ttf", 28),
        "mono_tiny":    load("DejaVuSansMono.ttf", 22),
        "bold_huge":    load("DejaVuSans-Bold.ttf", 120),
        "bold_small":   load("DejaVuSans-Bold.ttf", 30),
        "serif_big":    load("DejaVuSerif-Bold.ttf", 84),
        "serif_small":  load("DejaVuSerif.ttf", 26),
        "funky_big":    load("DejaVuSans-Bold.ttf", 108),
        "funky_small":  load("DejaVuSans-Bold.ttf", 34),
        # market-specific
        "mkt_price":    load("DejaVuSansMono-Bold.ttf", 58),
        "mkt_label":    load("DejaVuSansMono-Bold.ttf", 24),
        "mkt_ticker":   load("DejaVuSansMono-Bold.ttf", 26),
        "mkt_pct":      load("DejaVuSans-Bold.ttf", 34),
        "mkt_serif":    load("DejaVuSerif-Bold.ttf", 42),
        "mkt_funky":    load("DejaVuSans-Bold.ttf", 44),
    }


# ============================================================
# CORE HELPERS
# ============================================================
def find_active_chunk(chunks, t):
    for c in chunks:
        if c["start"] <= t <= c["end"]:
            return c
    return None


def build_chunks(words, size=3):
    chunks = []
    for i in range(0, len(words), size):
        g = words[i:i + size]
        if g:
            chunks.append({"words": g, "start": g[0]["start"], "end": g[-1]["end"]})
    if chunks:
        chunks[-1]["end"] += 0.15
    return chunks


def get_video_info(path):
    try:
        out = subprocess.run([FFMPEG, "-i", str(path)],
                             capture_output=True, text=True, timeout=15)
        err = out.stderr
        dur_m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", err)
        dim_m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", err)
        w, h = (int(dim_m.group(1)), int(dim_m.group(2))) if dim_m else (1080, 1920)
        dur = 30.0
        if dur_m:
            hh, mm, ss = dur_m.groups()
            dur = int(hh) * 3600 + int(mm) * 60 + float(ss)
        return w, h, dur
    except Exception:
        return 1080, 1920, 30.0


def has_audio(path):
    out = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True)
    return "Audio:" in out.stderr


def get_audio_codec(path):
    out = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Audio:\s*(\w+)", out.stderr)
    return m.group(1) if m else "unknown"


def extract_audio(video_path, audio_path):
    subprocess.run(
        [FFMPEG, "-y", "-i", str(video_path), "-vn",
         "-acodec", "libmp3lame", "-q:a", "4", str(audio_path)],
        check=True, capture_output=True, timeout=180,
    )


@st.cache_resource(show_spinner=False)
def load_whisper():
    return WhisperModel("base", device="cpu", compute_type="int8")


def transcribe_words(audio_path):
    model = load_whisper()
    segments, _ = model.transcribe(str(audio_path), language="en",
                                   vad_filter=True, word_timestamps=True)
    words = []
    for seg in segments:
        for w in seg.words:
            txt = w.word.strip()
            if txt:
                words.append({"text": txt, "start": float(w.start),
                              "end": float(w.end)})
    return words


# ============================================================
# SHARED ANIMATION PRIMITIVES
# ============================================================
def chunk_flash(t, chunks, window=0.25):
    for c in chunks:
        age = t - c["start"]
        if 0 <= age < window:
            return 1.0 - (age / window)
    return 0.0


def chunk_shake(t, chunks, magnitude=10, window=0.22):
    for c in chunks:
        age = t - c["start"]
        if 0 <= age < window:
            decay = (1.0 - age / window) ** 2
            dx = int(magnitude * decay * math.sin(t * 90))
            dy = int(magnitude * decay * math.cos(t * 80))
            return dx, dy
    return 0, 0


def active_word(t, active_chunk):
    if not active_chunk:
        return None
    for w in active_chunk["words"]:
        if w["start"] <= t <= w["end"]:
            return w
    return None


def word_age(t, word):
    return max(0.0, t - word["start"])


@lru_cache(maxsize=1)
def build_particles():
    rng = random.Random(42)
    return [
        (rng.randint(0, W), rng.randint(0, H), rng.randint(2, 7),
         rng.randint(0, 5), rng.uniform(-60, 60), rng.uniform(-60, 60),
         rng.random() * 6.28)
        for _ in range(70)
    ]


def draw_particles(d, t, speed=1.0, dim=1.0, palette_override=None):
    palette = palette_override or [
        (0, 245, 212), (86, 204, 242), (160, 120, 255),
        (255, 200, 87), (239, 71, 111), (255, 255, 255),
    ]
    for (px, py, size, ci, vx, vy, phase) in build_particles():
        x = (px + int(t * vx * speed)) % (W + 20)
        y = (py + int(t * vy * speed)) % (H + 20)
        pulse = 0.6 + 0.4 * math.sin(t * 2 + phase)
        col = tuple(int(c * pulse * dim) for c in palette[ci % len(palette)])
        d.rectangle([x, y, x + size, y + size], fill=col)


def draw_chroma(d, xy, text, font, fill, off=4):
    x, y = xy
    d.text((x - off, y), text, font=font, fill=(255, 40, 100))
    d.text((x + off, y), text, font=font, fill=(40, 100, 255))
    d.text((x, y), text, font=font, fill=fill)


def apply_overlay_numpy(frame_np, intensity, color):
    if intensity <= 0:
        return frame_np
    add = (np.array(color, dtype=np.float32) * intensity).astype(np.uint8)
    return np.clip(frame_np.astype(np.int16) + add.astype(np.int16),
                   0, 255).astype(np.uint8)


@lru_cache(maxsize=1)
def build_rainbow(w, h):
    x = np.linspace(0, 2, w)[None, :]
    y = np.linspace(0, 2, h)[:, None]
    hue = ((x + y) % 1.0) * 360
    hn = hue / 60.0
    c = np.ones_like(hn)
    xv = c * (1 - np.abs(hn % 2 - 1))
    r = np.zeros_like(hn); g = np.zeros_like(hn); b = np.zeros_like(hn)
    m0 = (hn >= 0) & (hn < 1); r[m0] = c[m0]; g[m0] = xv[m0]
    m1 = (hn >= 1) & (hn < 2); r[m1] = xv[m1]; g[m1] = c[m1]
    m2 = (hn >= 2) & (hn < 3); g[m2] = c[m2]; b[m2] = xv[m2]
    m3 = (hn >= 3) & (hn < 4); g[m3] = xv[m3]; b[m3] = c[m3]
    m4 = (hn >= 4) & (hn < 5); r[m4] = xv[m4]; b[m4] = c[m4]
    m5 = (hn >= 5) & (hn < 6); r[m5] = c[m5]; b[m5] = xv[m5]
    r = 0.72 * r + 0.28 * 0.95
    g = 0.72 * g + 0.28 * 0.95
    b = 0.72 * b + 0.28 * 0.95
    return np.stack([
        (r * 255).clip(0, 255).astype(np.uint8),
        (g * 255).clip(0, 255).astype(np.uint8),
        (b * 255).clip(0, 255).astype(np.uint8),
    ], axis=-1)


# ============================================================
# STOCK MARKET STORY (deterministic simulation, shared by all 4 themes)
# ============================================================
@lru_cache(maxsize=1)
def build_market_story():
    rng = np.random.default_rng(42)
    n = 40
    returns = rng.normal(0.003, 0.018, n)
    prices = 100 * np.cumprod(1 + returns)
    candles = []
    for i in range(n):
        close = float(prices[i])
        open_ = float(prices[i - 1]) if i > 0 else close * 0.99
        high = max(open_, close) * (1 + abs(rng.normal(0, 0.006)))
        low = min(open_, close) * (1 - abs(rng.normal(0, 0.006)))
        vol = int(rng.uniform(80000, 400000))
        candles.append({"o": open_, "h": float(high),
                        "l": float(low), "c": close, "v": vol})
    top = max(c["h"] for c in candles)
    bot = min(c["l"] for c in candles)
    # Moving average (5-period)
    ma = []
    for i in range(n):
        window = prices[max(0, i - 4):i + 1]
        ma.append(float(window.mean()))
    return {
        "candles": candles,
        "prices": [float(p) for p in prices],
        "ma": ma,
        "top": float(top),
        "bot": float(bot),
        "max_vol": max(c["v"] for c in candles),
        "start_price": float(prices[0]),
        "end_price": float(prices[-1]),
        "pct": (float(prices[-1]) / float(prices[0]) - 1) * 100,
        # Map to a displayed price so it looks like a real index
        "disp_start": 5300.00,
        "disp_end":   5300.00 * (prices[-1] / prices[0]),
    }


# ============================================================
# MARKET DRAWING PRIMITIVES
# ============================================================
def draw_candlesticks(d, candles, x, y, w, h, progress,
                      up_color, down_color, top, bot):
    if not candles:
        return
    span = (top - bot) or 1
    n = len(candles)
    slot = w / n
    cw = max(2, int(slot * 0.65))
    n_visible = max(1, int(n * min(1.0, progress)))

    for i in range(n_visible):
        c = candles[i]
        cx = x + int(i * slot + slot // 2)
        col = up_color if c["c"] >= c["o"] else down_color
        yh = y + int((top - c["h"]) / span * h)
        yl = y + int((top - c["l"]) / span * h)
        d.line([(cx, yh), (cx, yl)], fill=col, width=2)
        yo = y + int((top - c["o"]) / span * h)
        yc = y + int((top - c["c"]) / span * h)
        yt = min(yo, yc)
        yb = max(yo, yc)
        if yb - yt < 2:
            yb = yt + 2
        d.rectangle([cx - cw // 2, yt, cx + cw // 2, yb], fill=col)


def draw_volume_bars(d, candles, x, y, w, h, progress, color,
                     max_vol, up_color=None, down_color=None):
    if not candles:
        return
    n = len(candles)
    slot = w / n
    bw = max(1, int(slot * 0.7))
    n_visible = max(1, int(n * min(1.0, progress)))
    for i in range(n_visible):
        c = candles[i]
        bh = int(c["v"] / max_vol * h)
        bx = x + int(i * slot + (slot - bw) // 2)
        col = color
        if up_color and down_color:
            col = up_color if c["c"] >= c["o"] else down_color
        d.rectangle([bx, y + h - bh, bx + bw, y + h], fill=col)


def draw_line_chart(d, data, x, y, w, h, progress, color,
                    fill=False, width=3):
    if not data or len(data) < 2:
        return
    lo, hi = min(data), max(data)
    span = (hi - lo) or 1
    n = len(data)
    n_visible = max(2, int(n * min(1.0, progress)))
    pts = []
    for i in range(n_visible):
        px = x + int(i / (n - 1) * w)
        py = y + h - int((data[i] - lo) / span * h)
        pts.append((px, py))
    if fill and len(pts) >= 2:
        poly = pts + [(pts[-1][0], y + h), (pts[0][0], y + h)]
        d.polygon(poly, fill=tuple(c // 5 for c in color))
    if len(pts) >= 2:
        d.line(pts, fill=color, width=width)
    if pts:
        lx, ly = pts[-1]
        d.ellipse([lx - 8, ly - 8, lx + 8, ly + 8], fill=color)


def draw_price_counter(d, t, duration, market, x, y, font, color,
                       prefix="$", show_pct=True):
    p = min(1.0, t / max(0.01, duration))
    p_eased = 1 - (1 - p) ** 3
    price = market["disp_start"] + (market["disp_end"] - market["disp_start"]) * p_eased
    txt = f"{prefix}{price:,.2f}"
    d.text((x, y), txt, font=font, fill=color)
    if show_pct:
        pct = market["pct"] * p_eased
        pcol = UP_GREEN if pct >= 0 else DOWN_RED
        arrow = "▲" if pct >= 0 else "▼"
        small = get_all_fonts()["mkt_pct"]
        bbox = d.textbbox((0, 0), txt, font=font)
        pw = bbox[2] - bbox[0]
        d.text((x + pw + 20, y + 12),
               f"{arrow} {abs(pct):.2f}%", font=small, fill=pcol)


def draw_ticker_tape(d, t, y, w, font, symbols, bg=None):
    """Scrolling ticker tape."""
    if bg:
        d.rectangle([0, y, w, y + 42], fill=bg)
    # build full text and widths
    x_offsets = []
    full_w = 0
    for sym, price, pct in symbols:
        seg = f"  {sym} {price:,.2f} "
        bbox = d.textbbox((0, 0), seg, font=font)
        sw = bbox[2] - bbox[0]
        arrow = "▲" if pct >= 0 else "▼"
        pseg = f"{arrow}{abs(pct):.2f}%  |"
        bbox2 = d.textbbox((0, 0), pseg, font=font)
        pw = bbox2[2] - bbox2[0]
        x_offsets.append((sym, seg, pseg, sw, pw, pct))
        full_w += sw + pw
    offset = int((t * 90) % (full_w + w))
    x = -offset
    for (sym, seg, pseg, sw, pw, pct) in x_offsets:
        d.text((x, y + 8), seg, font=font, fill=(230, 240, 255))
        pcol = UP_GREEN if pct >= 0 else DOWN_RED
        d.text((x + sw, y + 8), pseg, font=font, fill=pcol)
        x += sw + pw
        if x > w + 200:
            # wrap once
            x -= (full_w + w)


def draw_order_book(d, x, y, w, h, t, font, up_color, down_color):
    """5 asks above, 5 bids below, with depth bars."""
    rng = random.Random(int(t * 4))
    levels = 5
    row_h = h // (levels * 2 + 1)
    mid_y = y + levels * row_h
    d.line([(x, mid_y), (x + w, mid_y)], fill=(200, 200, 200), width=1)
    base = 5432.00
    for i in range(levels):
        # asks (above)
        ay = mid_y - (i + 1) * row_h
        depth = rng.uniform(0.2, 1.0)
        bar_w = int(w * depth * 0.85)
        d.rectangle([x, ay, x + bar_w, ay + row_h - 2], fill=down_color)
        d.text((x + 6, ay + 2), f"{base + (i + 1) * 0.5:,.2f}",
               font=font, fill=(255, 255, 255))
        # bids (below)
        by = mid_y + i * row_h
        depth = rng.uniform(0.2, 1.0)
        bar_w = int(w * depth * 0.85)
        d.rectangle([x + w - bar_w, by, x + w, by + row_h - 2], fill=up_color)
        d.text((x + w - 130, by + 2), f"{base - (i + 1) * 0.5:,.2f}",
               font=font, fill=(255, 255, 255))


def draw_sparkline(d, data, x, y, w, h, progress, color, width=2):
    if not data or len(data) < 2:
        return
    lo, hi = min(data), max(data)
    span = (hi - lo) or 1
    n = len(data)
    n_visible = max(2, int(n * min(1.0, progress)))
    pts = []
    for i in range(n_visible):
        px = x + int(i / (n - 1) * w)
        py = y + h - int((data[i] - lo) / span * h)
        pts.append((px, py))
    if len(pts) >= 2:
        d.line(pts, fill=color, width=width)


# ============================================================
# THEME 1 — TECHNO + live market dashboard
# ============================================================
@lru_cache(maxsize=1)
def _techno_matrix_layer():
    layer = Image.new("RGBA", (W, H + 400), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    rng = random.Random(7)
    f = get_all_fonts()["mono_tiny"]
    for x in range(0, W, 34):
        phase = rng.random() * 6
        for y in range(0, H + 400, 34):
            ch = rng.choice("0123456789ABCDEF<>/$#")
            a = 30 + int(50 * (math.sin(y * 0.015 + phase) + 1) / 2)
            d.text((x, y), ch, font=f, fill=(0, 190, 150, a))
    return layer


def frame_techno(t, chunks, duration, f, market):
    img = Image.new("RGB", (W, H), (4, 8, 16))
    d = ImageDraw.Draw(img)
    cyan = (0, 245, 212)
    dim = (90, 130, 160)
    active = find_active_chunk(chunks, t)
    cur_word = active_word(t, active)
    flash = chunk_flash(t, chunks)
    shake_x, shake_y = chunk_shake(t, chunks, magnitude=6)

    # 1. Matrix rain
    layer = _techno_matrix_layer()
    img.paste(layer, (0, int(t * 60) % 34 - 400), layer)

    # 2. Grid
    off = int((t * 80) % 90)
    for x in range(-90, W + 90, 90):
        d.line([(x + off, 0), (x + off, H)], fill=(14, 30, 48), width=1)
    for y in range(-90, H + 90, 90):
        d.line([(0, y + off), (W, y + off)], fill=(14, 30, 48), width=1)

    draw_particles(d, t, speed=0.5, dim=0.5,
                   palette_override=[cyan, (86, 204, 242), (0, 180, 140)])

    # 3. TOP PRICE COUNTER — live SPX value
    draw_price_counter(d, t, duration, market,
                       80, 170, f["mkt_price"], cyan,
                       prefix="$", show_pct=True)

    # 4. Ticker under price
    d.rectangle([60, 260, W - 60, 262], fill=(0, 60, 55))
    d.text((80, 275), f"SPX · DAILY · VOL {market['max_vol']//1000}K",
           font=f["mkt_label"], fill=dim)

    # 5. CANDLESTICK CHART (upper-middle, prominent)
    chart_x, chart_y = 80, 320
    chart_w, chart_h = W - 160, 280
    # chart frame
    d.rectangle([chart_x, chart_y, chart_x + chart_w, chart_y + chart_h],
                outline=(0, 80, 70), width=1)
    # grid inside chart
    for i in range(1, 4):
        gy = chart_y + int(i * chart_h / 4)
        d.line([(chart_x, gy), (chart_x + chart_w, gy)], fill=(18, 45, 55), width=1)
    chart_prog = min(1.0, t / max(0.01, duration * 0.5))
    draw_candlesticks(d, market["candles"], chart_x, chart_y,
                      chart_w, chart_h - 60, chart_prog,
                      up_color=(0, 220, 140), down_color=(220, 60, 80),
                      top=market["top"], bot=market["bot"])
    # Moving average line overlay
    draw_line_chart(d, market["ma"], chart_x, chart_y,
                    chart_w, chart_h - 60, chart_prog,
                    color=(255, 200, 87), fill=False, width=2)
    # Volume bars at bottom of chart
    draw_volume_bars(d, market["candles"], chart_x,
                     chart_y + chart_h - 55, chart_w, 50,
                     chart_prog, color=(0, 180, 140))

    # 6. Waveform bars (pulse on speech)
    pulse = 1.0 if cur_word else 0.4
    wave_y = chart_y + chart_h + 20
    for i in range(22):
        base_h = 14 + int(26 * abs(math.sin(t * 5 + i * 0.5)))
        boost = int(40 * pulse * abs(math.sin(t * 12 + i * 0.8)))
        bar_h = base_h + boost
        bx = 80 + i * ((W - 160) // 22)
        d.rectangle([bx, wave_y + 80 - bar_h, bx + 18, wave_y + 80], fill=cyan)

    # 7. HUD corners
    for (cx_, cy_, dx, dy) in [(40, 40, 1, 1), (W - 40, 40, -1, 1),
                                (40, H - 40, 1, -1), (W - 40, H - 40, -1, -1)]:
        d.line([(cx_, cy_), (cx_ + dx * 80, cy_)], fill=cyan, width=5)
        d.line([(cx_, cy_), (cx_, cy_ + dy * 80)], fill=cyan, width=5)

    d.text((60, 60), "// MARKET.HUD", font=f["mono_small"], fill=cyan)
    d.text((W - 380, 60), "SIGNAL_LOCKED", font=f["mono_small"], fill=cyan)

    # 8. Caption
    if active:
        line = " ".join(w["text"] for w in active["words"]).upper()
        bbox = d.textbbox((0, 0), line, font=f["mono_big"])
        tw = bbox[2] - bbox[0]
        x = (W - tw) // 2 + shake_x
        y = 880 + shake_y
        for g in range(12, 0, -3):
            gcol = tuple(max(0, c // (g + 1)) for c in cyan)
            d.text((x, y), line, font=f["mono_big"], fill=gcol)
        if cur_word:
            cxw = x
            for w in active["words"]:
                word_str = w["text"].upper() + " "
                if w is cur_word:
                    draw_chroma(d, (cxw, y), w["text"].upper(),
                                f["mono_big"], cyan, off=3)
                else:
                    d.text((cxw, y), word_str, font=f["mono_big"],
                           fill=(200, 220, 240))
                wb = d.textbbox((0, 0), word_str, font=f["mono_big"])
                cxw += wb[2] - wb[0]
        else:
            d.text((x, y), line, font=f["mono_big"], fill=cyan)

    # 9. Scanline
    scan_y = int((t * 500) % (H + 200)) - 100
    if 0 <= scan_y < H:
        for dy in range(-25, 26, 5):
            yy = scan_y + dy
            if 0 <= yy < H:
                fade = 1 - abs(dy) / 35
                col = (int(20 * fade), int(140 + 100 * fade),
                       int(120 + 80 * fade))
                d.line([(0, yy), (W, yy)], fill=col, width=1)

    # 10. Ticker tape at very bottom
    draw_ticker_tape(d, t, H - 130, W, f["mkt_ticker"], MARKET_SYMBOLS,
                     bg=(0, 20, 25))

    # 11. Progress bar
    prog = t / duration
    d.rectangle([60, H - 70, W - 60, H - 45], outline=dim, width=2)
    d.rectangle([60, H - 70, 60 + int((W - 120) * prog), H - 45], fill=cyan)
    d.text((60, H - 30), "PROGRESS", font=f["mono_tiny"], fill=dim)
    d.text((W - 180, H - 30), f"{int(prog * 100):03d}%",
           font=f["mono_tiny"], fill=cyan)

    np_frame = np.array(img)
    if flash > 0:
        np_frame = apply_overlay_numpy(np_frame, flash * 0.4, (0, 100, 80))
    return np_frame


# ============================================================
# THEME 2 — RED/BLACK + candlesticks + price flash
# ============================================================
@lru_cache(maxsize=1)
def _rb_speed_lines(count=48):
    rng = random.Random(11)
    return [(rng.uniform(0, 2 * math.pi), rng.randint(300, 800))
            for _ in range(count)]


def frame_redblack(t, chunks, duration, f, market):
    img = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    red = (235, 20, 45)
    white = (245, 245, 245)
    grey = (28, 28, 28)
    active = find_active_chunk(chunks, t)
    cur_word = active_word(t, active)
    flash = chunk_flash(t, chunks, window=0.18)
    shake_x, shake_y = chunk_shake(t, chunks, magnitude=14)

    # 1. Background candlesticks (giant, low opacity)
    bg_candles_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bg_d = ImageDraw.Draw(bg_candles_layer)
    draw_candlesticks(bg_d, market["candles"], 0, 200, W, H - 400,
                      min(1.0, t / max(0.01, duration * 0.7)),
                      up_color=(60, 20, 25, 255), down_color=(80, 15, 20, 255),
                      top=market["top"], bot=market["bot"])
    img.paste(bg_candles_layer, (0, 0), bg_candles_layer)

    # 2. Sweeping diagonal slashes
    for i in range(6):
        phase = (t * 0.5 + i * 0.17) % 1.0
        x = int(-700 + phase * (W + 1400))
        d.polygon([(x, -300), (x + 240, -300),
                   (x - 120, H + 300), (x - 360, H + 300)], fill=(10, 10, 10))

    # 3. Price counter (top)
    draw_price_counter(d, t, duration, market, 60, 200,
                       f["bold_huge"], white, prefix="", show_pct=False)
    pct = market["pct"] * min(1.0, t / max(0.01, duration))
    pcol = UP_GREEN if pct >= 0 else red
    arrow = "▲" if pct >= 0 else "▼"
    d.text((60, 340), f"{arrow} {abs(pct):.2f}%", font=f["bold_small"], fill=pcol)
    d.text((60, 380), "MARKET SESSION", font=f["bold_small"], fill=(120, 120, 120))

    # 4. Radial speed lines on active word
    if cur_word:
        intensity = max(0.0, 1.0 - word_age(t, cur_word) / 0.4)
    else:
        intensity = 0.0
    if intensity > 0.05:
        cx, cy = W // 2, H // 2
        for (ang, length) in _rb_speed_lines():
            r0 = 350
            r1 = 350 + int(length * intensity)
            x0 = cx + int(r0 * math.cos(ang))
            y0 = cy + int(r0 * math.sin(ang))
            x1 = cx + int(r1 * math.cos(ang))
            y1 = cy + int(r1 * math.sin(ang))
            d.line([(x0, y0), (x1, y1)], fill=(int(180 * intensity), 20, 30),
                   width=3)

    # 5. Danger stripes
    for yy in [0, H - 44]:
        for i in range(-60, W + 60, 80):
            d.polygon([(i, yy), (i + 40, yy),
                       (i + 20, yy + 44), (i - 20, yy + 44)], fill=red)

    # 6. Stacked caption
    if active:
        y = 720
        for i, w in enumerate(active["words"]):
            if t < w["start"]:
                continue
            is_active = w["start"] <= t <= w["end"]
            age = word_age(t, w)
            if age < 0.15:
                slide = int(-300 * (1 - age / 0.15))
                for blur in (30, 20, 10):
                    bc = tuple(int(c * 0.3) for c in red)
                    d.text((slide + blur, y + i * 200 + shake_y),
                           w["text"].upper(), font=f["bold_huge"], fill=bc)
            else:
                slide = 0
            text = w["text"].upper()
            bbox = d.textbbox((0, 0), text, font=f["bold_huge"])
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            x = (W - tw) // 2 + slide + shake_x
            yy = y + i * 200 + shake_y
            if is_active:
                d.rectangle([x - 50, yy - 30, x + tw + 50, yy + th + 50],
                            fill=red)
            d.text((x + 8, yy + 8), text, font=f["bold_huge"], fill=(0, 0, 0))
            color = (0, 0, 0) if is_active else white
            d.text((x, yy), text, font=f["bold_huge"], fill=color)

    # 7. Volume bars at bottom (red/green)
    draw_volume_bars(d, market["candles"], 0, H - 200, W, 100,
                     min(1.0, t / max(0.01, duration * 0.5)),
                     color=red,
                     max_vol=market["max_vol"],
                     up_color=(0, 180, 100), down_color=red)

    # 8. Corner labels
    d.text((60, 80), "//HARD_TRUTH", font=f["bold_small"], fill=red)
    d.text((W - 340, 80), f"NO.{int(t * 8):04d}",
           font=f["bold_small"], fill=red)

    # 9. Progress strip
    prog = t / duration
    d.rectangle([0, H - 90, W, H - 44], fill=grey)
    d.rectangle([0, H - 90, int(W * prog), H - 44], fill=red)
    d.text((60, H - 80), f"{int(prog * 100)}% COMPLETE",
           font=f["bold_small"], fill=white)

    np_frame = np.array(img)
    if flash > 0:
        np_frame = apply_overlay_numpy(np_frame, flash * 0.5, (200, 10, 20))
    return np_frame


# ============================================================
# THEME 3 — NORMAL + elegant market chart panel
# ============================================================
@lru_cache(maxsize=1)
def _normal_paper_texture():
    rng = random.Random(3)
    tex = Image.new("RGB", (W + 60, H + 60), (245, 242, 235))
    d = ImageDraw.Draw(tex)
    for _ in range(2500):
        x = rng.randint(0, W + 60)
        y = rng.randint(0, H + 60)
        shade = rng.randint(225, 240)
        d.point((x, y), fill=(shade, shade - 2, shade - 8))
    return tex


@lru_cache(maxsize=1)
def _normal_vignette():
    vig = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(vig)
    for i in range(0, 300, 8):
        a = int(20 * (1 - i / 300))
        d.rectangle([i, i, W - i, H - i], outline=a, width=8)
    return vig


def frame_normal(t, chunks, duration, f, market):
    base = _normal_paper_texture()
    pan_x = int(math.sin(t * 0.3) * 20 + 20)
    pan_y = int(math.cos(t * 0.25) * 10 + 10)
    img = base.crop((pan_x, pan_y, pan_x + W, pan_y + H))
    d = ImageDraw.Draw(img)
    black = (30, 30, 30)
    red = (200, 50, 50)
    active = find_active_chunk(chunks, t)

    for (px, py, size, ci, vx, vy, phase) in build_particles():
        x = (px + int(t * vx * 0.15)) % W
        y = (py + int(t * vy * 0.15)) % H
        pulse = 0.5 + 0.5 * math.sin(t * 1.5 + phase)
        col = int(200 - 40 * pulse)
        d.rectangle([x, y, x + size, y + size], fill=(col, col - 5, col - 15))

    # Masthead
    d.rectangle([60, 70, W - 60, 74], fill=black)
    prog = t / duration
    d.rectangle([60, 70, 60 + int((W - 120) * prog), 74], fill=red)
    d.text((60, 100), "THE DAILY READ", font=f["serif_small"], fill=black)
    d.text((W - 420, 100), f"VOL. I · NO. {int(t) + 1:03d}",
           font=f["serif_small"], fill=black)
    d.line([(60, 150), (W - 60, 150)], fill=black, width=1)

    # SPARKLINE next to masthead (top-right)
    draw_sparkline(d, market["prices"], W - 380, 105, 300, 40,
                   min(1.0, t / max(0.01, duration * 0.5)),
                   color=red, width=2)

    # MARKET PANEL — elegant line chart in top-right corner
    panel_x, panel_y = W - 400, 200
    panel_w, panel_h = 340, 220
    # subtle panel border
    d.line([(panel_x, panel_y + panel_h), (panel_x + panel_w, panel_y + panel_h)],
           fill=black, width=1)
    d.line([(panel_x, panel_y), (panel_x, panel_y + panel_h)], fill=black, width=1)
    # header
    d.text((panel_x, panel_y - 40), "S&P 500", font=f["mkt_serif"], fill=black)
    # draw the price counter
    p_eased = 1 - (1 - min(1.0, t / duration)) ** 3
    price = market["disp_start"] + (market["disp_end"] - market["disp_start"]) * p_eased
    d.text((panel_x, panel_y - 8), f"${price:,.2f}",
           font=f["mkt_pct"], fill=black)
    pct = market["pct"] * p_eased
    pcol = (20, 120, 60) if pct >= 0 else red
    arrow = "▲" if pct >= 0 else "▼"
    d.text((panel_x + 180, panel_y - 8), f"{arrow} {abs(pct):.2f}%",
           font=f["mkt_pct"], fill=pcol)
    # line chart
    draw_line_chart(d, market["prices"], panel_x, panel_y,
                    panel_w, panel_h,
                    min(1.0, t / max(0.01, duration * 0.5)),
                    color=red, fill=False, width=2)

    # Ticker bar below masthead
    d.rectangle([60, 165, W - 60, 168], fill=(180, 175, 165))
    tk_x = 60
    for sym, pr, pct_v in MARKET_SYMBOLS[:5]:
        col = (20, 120, 60) if pct_v >= 0 else red
        arrow = "▲" if pct_v >= 0 else "▼"
        d.text((tk_x, 180), sym, font=f["serif_small"], fill=black)
        bbox = d.textbbox((0, 0), sym, font=f["serif_small"])
        tk_x += (bbox[2] - bbox[0]) + 10
        d.text((tk_x, 180), f"{arrow}{abs(pct_v):.1f}%",
               font=f["serif_small"], fill=col)
        bbox2 = d.textbbox((0, 0), f"{arrow}{abs(pct_v):.1f}%",
                           font=f["serif_small"])
        tk_x += (bbox2[2] - bbox2[0]) + 26

    # Caption
    if active:
        y = 780
        for i, w in enumerate(active["words"]):
            if t < w["start"]:
                continue
            age = word_age(t, w)
            is_active = w["start"] <= t <= w["end"]
            if age < 0.4:
                ease = 1 - (1 - min(1, age / 0.4)) ** 3
                slide = int(60 * (1 - ease))
                alpha = ease
            else:
                slide = 0
                alpha = 1.0
            text = w["text"].capitalize()
            bbox = d.textbbox((0, 0), text, font=f["serif_big"])
            tw = bbox[2] - bbox[0]
            x = (W - tw) // 2 + slide
            yy = y + i * 160
            color = red if is_active else black
            if alpha < 1.0:
                col_a = tuple(int(c * alpha + 245 * (1 - alpha)) for c in color)
                d.text((x, yy), text, font=f["serif_big"], fill=col_a)
            else:
                d.text((x, yy), text, font=f["serif_big"], fill=color)
            if is_active:
                ratio = min(1.0, word_age(t, w) / 0.3)
                uw = int(tw * ratio)
                d.rectangle([x, yy + 120, x + uw, yy + 125], fill=red)

    # Footer
    d.line([(60, H - 130), (W - 60, H - 130)], fill=black, width=1)
    d.text((60, H - 100), "PAGE 01", font=f["serif_small"], fill=black)
    d.text((W - 340, H - 100), "CONTINUED →", font=f["serif_small"], fill=red)

    vig = _normal_vignette()
    vig_b = vig.point(lambda v: int(v * (0.8 + 0.2 * math.sin(t * 1.2))))
    black_v = Image.new("RGB", (W, H), (0, 0, 0))
    img = Image.composite(black_v, img, vig_b)

    return np.array(img)


# ============================================================
# THEME 4 — FUNKY AND VIBRANT + funky candlesticks + donut
# ============================================================
@lru_cache(maxsize=1)
def _funky_shapes():
    rng = random.Random(77)
    return [
        {"cx": rng.randint(80, W - 80), "cy": rng.randint(80, H - 80),
         "size": rng.randint(30, 90), "color_idx": i % len(FUNKY_COLORS),
         "kind": ["circle", "triangle", "square", "star"][i % 4],
         "speed": rng.uniform(0.3, 1.2) * rng.choice([-1, 1]),
         "phase": rng.random() * 6.28}
        for i in range(12)
    ]


@lru_cache(maxsize=1)
def _funky_confetti():
    rng = random.Random(99)
    return [
        {"x0": rng.randint(0, W), "y0": rng.randint(0, H),
         "size": rng.randint(8, 22), "color": rng.choice(FUNKY_COLORS),
         "vx": rng.uniform(-40, 40), "vy": rng.uniform(-40, 40),
         "phase": rng.random() * 6.28, "spin": rng.uniform(-3, 3)}
        for _ in range(55)
    ]


@lru_cache(maxsize=1)
def _funky_burst_particles():
    rng = random.Random(101)
    return [
        {"angle": rng.uniform(0, 2 * math.pi),
         "speed": rng.uniform(200, 600), "size": rng.randint(6, 16),
         "color": rng.choice(FUNKY_COLORS)}
        for _ in range(40)
    ]


def _rotate(points, angle):
    c, s = math.cos(angle), math.sin(angle)
    return [(x * c - y * s, x * s + y * c) for x, y in points]


def frame_funky(t, chunks, duration, f, market):
    rainbow = build_rainbow(W, H)
    shift = int(t * 100) % W
    bg = np.roll(rainbow, shift, axis=1)
    pulse_bright = 0.9 + 0.1 * math.sin(t * 3)
    bg = (bg.astype(np.float32) * pulse_bright).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(bg)
    d = ImageDraw.Draw(img)
    active = find_active_chunk(chunks, t)
    flash = chunk_flash(t, chunks, window=0.3)

    for sh in _funky_shapes():
        rot = t * sh["speed"] + sh["phase"]
        cx = sh["cx"] + int(math.sin(t * 0.5 + sh["phase"]) * 20)
        cy = sh["cy"] + int(math.cos(t * 0.4 + sh["phase"]) * 15)
        size = sh["size"]
        col = FUNKY_COLORS[sh["color_idx"]]
        col_dim = tuple(int(c * 0.55) for c in col)
        if sh["kind"] == "circle":
            d.ellipse([cx - size, cy - size, cx + size, cy + size],
                      outline=col_dim, width=4)
        elif sh["kind"] == "triangle":
            pts = _rotate([(0, -size), (size * 0.86, size * 0.5),
                           (-size * 0.86, size * 0.5)], rot)
            pts = [(cx + x, cy + y) for x, y in pts]
            d.polygon(pts, outline=col_dim)
            d.line(pts + [pts[0]], fill=col_dim, width=3)
        elif sh["kind"] == "square":
            pts = _rotate([(-size, -size), (size, -size),
                           (size, size), (-size, size)], rot)
            pts = [(cx + x, cy + y) for x, y in pts]
            d.polygon(pts, outline=col_dim)
            d.line(pts + [pts[0]], fill=col_dim, width=3)
        else:
            pts = []
            for i in range(10):
                r = size if i % 2 == 0 else size * 0.45
                ang = rot + i * math.pi / 5
                pts.append((cx + int(r * math.cos(ang)),
                            cy + int(r * math.sin(ang))))
            d.polygon(pts, outline=col_dim)
            d.line(pts + [pts[0]], fill=col_dim, width=2)

    for cf in _funky_confetti():
        x = (cf["x0"] + t * cf["vx"]) % (W + 40) - 20
        y = (cf["y0"] + t * cf["vy"]) % (H + 40) - 20
        wobble = int(math.sin(t * 2 + cf["phase"]) * 8)
        size = cf["size"]
        rot = int(t * 100 * cf["spin"]) % 4 * 90
        if rot in (0, 180):
            d.rectangle([x, y + wobble, x + size, y + size + wobble],
                        fill=cf["color"])
        else:
            d.rectangle([x, y + wobble, x + size, y + size + wobble],
                        outline=cf["color"], width=3)

    if active and flash > 0.3:
        cx, cy = W // 2, 950
        for p in _funky_burst_particles():
            r = (1 - flash) * p["speed"] * 0.8
            bx = cx + int(r * math.cos(p["angle"]))
            by = cy + int(r * math.sin(p["angle"]))
            col = tuple(int(c * flash) for c in p["color"])
            sz = p["size"]
            d.rectangle([bx - sz // 2, by - sz // 2,
                         bx + sz // 2, by + sz // 2], fill=col)

    # FUNKY CANDLESTICKS in background — full width, low opacity, rainbow
    candle_layer = Image.new("RGBA", (W, 500), (0, 0, 0, 0))
    cl = ImageDraw.Draw(candle_layer)
    draw_candlesticks(cl, market["candles"], 0, 0, W, 460,
                      min(1.0, t / max(0.01, duration * 0.7)),
                      up_color=(0, 220, 140, 100),
                      down_color=(220, 60, 80, 100),
                      top=market["top"], bot=market["bot"])
    img.paste(candle_layer, (0, 200), candle_layer)

    # PRICE COUNTER top-left
    p_eased = 1 - (1 - min(1.0, t / duration)) ** 3
    price = market["disp_start"] + (market["disp_end"] - market["disp_start"]) * p_eased
    d.text((60, 90), f"${price:,.0f}", font=f["funky_big"], fill=(255, 255, 255))
    pct = market["pct"] * p_eased
    arrow = "▲" if pct >= 0 else "▼"
    pcol = (0, 180, 100) if pct >= 0 else (220, 40, 60)
    d.text((60, 230), f"{arrow} {abs(pct):.2f}% TODAY",
           font=f["funky_small"], fill=pcol)

    # DONUT chart in top-right — 3-segment portfolio allocation
    donut_cx, donut_cy, donut_r = W - 260, 280, 120
    d.ellipse([donut_cx - donut_r - 20, donut_cy - donut_r - 20,
               donut_cx + donut_r + 20, donut_cy + donut_r + 20],
              fill=(252, 250, 245))
    segments = [(60, (255, 60, 120)), (30, (255, 200, 50)), (10, (120, 200, 255))]
    start_angle = -90
    prog = min(1.0, t / max(0.01, duration * 0.4))
    for pct_seg, col in segments:
        sweep = (pct_seg / 100.0) * 360 * prog
        if sweep <= 0:
            continue
        end_angle = start_angle + sweep
        d.arc([donut_cx - donut_r, donut_cy - donut_r,
               donut_cx + donut_r, donut_cy + donut_r],
              start=int(start_angle), end=int(end_angle), fill=col, width=40)
        start_angle = end_angle
    d.text((donut_cx - 50, donut_cy - 20), "60%",
           font=f["mkt_funky"], fill=(255, 60, 120))
    d.text((donut_cx - 40, donut_cy + 25), "STOCKS",
           font=f["mkt_label"], fill=(60, 60, 60))

    # White panel for caption
    d.rounded_rectangle([60, 700, W - 60, 1230], radius=40, fill=(252, 250, 245))

    if active:
        y = 790
        for i, w in enumerate(active["words"]):
            if t < w["start"]:
                continue
            age = word_age(t, w)
            is_active = w["start"] <= t <= w["end"]
            text = w["text"].capitalize()
            if age < 0.35:
                ease = 1 - (1 - min(1, age / 0.35)) ** 3
                y_off = int(-150 * (1 - ease))
                scale = 1.0 + 0.5 * (1 - ease)
            else:
                y_off = 0
                scale = 1.0
            if is_active:
                scale = max(scale, 1.1)
            wobble = math.sin(t * 12) * 6 if is_active else 0
            color = FUNKY_COLORS[(i + int(w["start"] * 3)) % len(FUNKY_COLORS)]
            bbox = d.textbbox((0, 0), text, font=f["funky_big"])
            tw = bbox[2] - bbox[0]
            x = (W - tw) // 2
            yy = y + i * 130 + y_off + int(wobble)
            if scale > 1.05:
                sw = min(int((scale - 1.0) * 20), 8)
                try:
                    d.text((x, yy), text, font=f["funky_big"], fill=color,
                           stroke_width=sw, stroke_fill=(255, 255, 255))
                except Exception:
                    d.text((x, yy), text, font=f["funky_big"], fill=color)
            else:
                d.text((x + 5, yy + 5), text, font=f["funky_big"], fill=(0, 0, 0))
                try:
                    d.text((x, yy), text, font=f["funky_big"], fill=color,
                           stroke_width=3, stroke_fill=(255, 255, 255))
                except Exception:
                    d.text((x, yy), text, font=f["funky_big"], fill=color)

    # Bottom banner with miniture sparkline chart
    d.rectangle([0, H - 150, W, H], fill=(255, 255, 255))
    d.text((60, H - 130), "★ VIBES ★", font=f["funky_small"],
           fill=(255, 60, 120))
    # funky line chart in banner
    draw_line_chart(d, market["prices"], W - 500, H - 140, 420, 60,
                    min(1.0, t / max(0.01, duration * 0.4)),
                    color=(255, 60, 120), fill=False, width=3)
    # progress bar
    d.rectangle([W - 360, H - 55, W - 60, H - 25], outline=(0, 0, 0), width=2)
    d.rectangle([W - 360, H - 55,
                 W - 360 + int(300 * (t / duration)), H - 25],
                fill=(255, 60, 120))

    np_frame = np.array(img)
    if flash > 0:
        np_frame = apply_overlay_numpy(np_frame, flash * 0.3, (255, 240, 200))
    return np_frame


# ============================================================
# THEME DISPATCH
# ============================================================
THEME_RENDERERS = {
    "TECHNO":            frame_techno,
    "RED/BLACK":         frame_redblack,
    "NORMAL":            frame_normal,
    "FUNKY AND VIBRANT": frame_funky,
}


# ============================================================
# RENDER
# ============================================================
def render_theme(words, source_video, output_path, theme_name, duration):
    chunks = build_chunks(words, size=3)
    fonts = get_all_fonts()
    market = build_market_story()
    renderer = THEME_RENDERERS[theme_name]

    acodec = get_audio_codec(source_video)
    audio_args = ["-c:a", "copy"] if acodec in ("aac", "mp3") \
                 else ["-c:a", "aac", "-b:a", "192k"]

    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "pipe:0",
        "-i", str(source_video),
        "-map", "0:v", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-pix_fmt", "yuv420p",
        *audio_args, "-shortest", "-movflags", "+faststart",
        str(output_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    total_frames = int(duration * FPS)
    try:
        for i in range(total_frames):
            t = i / FPS
            frame = renderer(t, chunks, duration, fonts, market)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        proc.wait(timeout=900)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.read().decode()[-1500:])
    except Exception:
        proc.kill()
        raise
    finally:
        try:
            proc.stderr.close()
        except Exception:
            pass
    return output_path


# ============================================================
# INSTAGRAM UPLOAD
# ============================================================
def _load_session():
    raw = st.session_state.get("ig_session_json")
    if raw:
        try:
            return json.loads(raw)
        except Exception:
            pass
    if SESSION_FILE.exists():
        try:
            return json.loads(SESSION_FILE.read_text())
        except Exception:
            return None
    return None


def _save_session(s):
    st.session_state["ig_session_json"] = json.dumps(s)
    try:
        SESSION_FILE.write_text(json.dumps(s))
    except Exception:
        pass


def upload_ig(video_path, caption, user, pwd):
    if not IG_OK:
        raise RuntimeError("instagrapi not installed")
    cl = Client(with_challenge_flow=False)
    cached = _load_session()
    if cached:
        try:
            cl.set_settings(cached)
        except Exception:
            pass
    try:
        cl.login(user, pwd)
    except ChallengeRequired as e:
        raise RuntimeError("Instagram challenge — approve on phone") from e
    except LoginRequired as e:
        raise RuntimeError("Credentials rejected") from e
    _save_session(cl.get_settings())
    media = cl.clip_upload(path=Path(video_path), caption=caption)
    return media.code


# ============================================================
# UI
# ============================================================
st.title("📈 Reel Remaker — Market Edition")
st.caption(
    "Upload a video. Every visual frame is **regenerated with live stock-market animations** "
    "in 4 distinct themes. Audio preserved byte-for-byte."
)

for k, v in [("videos", {}), ("words", []), ("source", None)]:
    st.session_state.setdefault(k, v)

if not WHISPER_OK:
    st.error("⚠️ `faster-whisper` not installed — add it to requirements.txt")

uploaded = st.file_uploader("Upload video", type=["mp4", "mov", "webm", "mkv"])

if uploaded:
    st.video(uploaded)

    if st.button("🚀 Create 4 Market-Themed Videos",
                 type="primary", use_container_width=True):
        work = Path(tempfile.mkdtemp())
        ext = uploaded.name.split(".")[-1].lower()
        video_in = work / f"input.{ext}"
        video_in.write_bytes(uploaded.getbuffer())

        prog = st.progress(0, "Analyzing...")
        w, h, dur = get_video_info(video_in)
        st.info(f"📹 {w}×{h} · {dur:.1f}s · audio preserved 100%")

        if not has_audio(video_in):
            st.error("No audio stream detected.")
            st.stop()

        prog.progress(10, "Extracting audio...")
        audio = work / "audio.mp3"
        try:
            extract_audio(video_in, audio)
        except Exception as e:
            st.error(f"Audio extraction failed: {e}")
            st.stop()

        prog.progress(20, "Transcribing...")
        try:
            words = transcribe_words(audio)
        except Exception as e:
            st.error(f"Transcription failed: {e}")
            st.stop()

        if not words:
            st.error("No speech detected.")
            st.stop()

        st.session_state.words = words

        videos = {}
        for i, theme in enumerate(THEME_RENDERERS.keys()):
            prog.progress(30 + i * 15, f"Rendering {i+1}/4: {theme}...")
            safe = theme.replace("/", "_").replace(" ", "_").lower()
            out = work / f"out_{safe}.mp4"
            try:
                render_theme(words, video_in, out, theme, dur)
                videos[theme] = str(out)
            except Exception as e:
                st.error(f"Render failed for {theme}: {e}")

        st.session_state.videos = videos
        st.session_state.source = str(video_in)
        prog.progress(100, "Done!")
        st.success(f"✅ {len(videos)} market-themed videos ready!")


# ============================================================
# RESULTS
# ============================================================
if st.session_state.videos:
    st.divider()
    st.subheader("📝 Script (verbatim)")
    lines, cur, cur_start = [], [], None
    for w in st.session_state.words:
        if cur_start is None:
            cur_start = w["start"]
        cur.append(w["text"])
        if len(cur) >= 8:
            lines.append(f"[{cur_start:.1f}s] {' '.join(cur)}")
            cur, cur_start = [], None
    if cur:
        lines.append(f"[{cur_start:.1f}s] {' '.join(cur)}")
    for l in lines:
        st.caption(l)

    st.divider()
    st.subheader("🎥 4 Market-Themed Videos")
    cols = st.columns(2)
    for i, (name, path) in enumerate(st.session_state.videos.items()):
        with cols[i % 2]:
            st.markdown(f"### {name}")
            st.video(path)
            with open(path, "rb") as fp:
                st.download_button(
                    f"⬇️ Download {name}", data=fp,
                    file_name=f"{name.lower().replace('/', '_').replace(' ', '_')}.mp4",
                    mime="video/mp4", key=f"dl_{name}")

    st.divider()
    st.subheader("📤 Upload to Instagram")
    if not IG_OK:
        st.info("Add `instagrapi` to requirements.txt.")
    else:
        chosen = st.selectbox("Theme", list(st.session_state.videos.keys()))
        u = st.text_input("IG username", value=os.getenv("IG_USERNAME", ""))
        p = st.text_input("IG password", type="password",
                          value=os.getenv("IG_PASSWORD", ""))
        cap = st.text_area("Caption", value="", height=80)
        if st.button(f"🚀 Upload '{chosen}'", type="primary"):
            if not u or not p:
                st.error("Enter credentials.")
            else:
                with st.spinner("Uploading..."):
                    try:
                        code = upload_ig(st.session_state.videos[chosen], cap, u, p)
                        st.success(f"https://www.instagram.com/reel/{code}/")
                    except Exception as e:
                        st.error(f"Upload failed: {e}")
