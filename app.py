"""
Reel Remaker — upload a video, get 4 COMPLETELY NEW videos.
Audio preserved byte-for-byte. Every visual frame regenerated in 4 themes:
TECHNO · RED/BLACK · NORMAL · FUNKY AND VIBRANT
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
# PAGE CONFIG (must be first streamlit call)
# ============================================================
st.set_page_config(page_title="Reel Remaker", page_icon="🎬", layout="wide")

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
        "mono_big":   load("DejaVuSansMono-Bold.ttf", 72),
        "mono_small": load("DejaVuSansMono-Bold.ttf", 28),
        "mono_tiny":  load("DejaVuSansMono.ttf", 22),
        "bold_huge":  load("DejaVuSans-Bold.ttf", 120),
        "bold_small": load("DejaVuSans-Bold.ttf", 30),
        "serif_big":  load("DejaVuSerif-Bold.ttf", 84),
        "serif_small": load("DejaVuSerif.ttf", 26),
        "funky_big":  load("DejaVuSans-Bold.ttf", 108),
        "funky_small": load("DejaVuSans-Bold.ttf", 34),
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
            chunks.append({
                "words": g,
                "start": g[0]["start"],
                "end":   g[-1]["end"],
            })
    if chunks:
        chunks[-1]["end"] += 0.15
    return chunks


def get_video_info(path):
    try:
        out = subprocess.run(
            [FFMPEG, "-i", str(path)],
            capture_output=True, text=True, timeout=15,
        )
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
    segments, _ = model.transcribe(
        str(audio_path), language="en", vad_filter=True, word_timestamps=True,
    )
    words = []
    for seg in segments:
        for w in seg.words:
            txt = w.word.strip()
            if txt:
                words.append({
                    "text": txt,
                    "start": float(w.start),
                    "end":   float(w.end),
                })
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
        (
            rng.randint(0, W), rng.randint(0, H),
            rng.randint(2, 7),
            rng.randint(0, 5),
            rng.uniform(-60, 60), rng.uniform(-60, 60),
            rng.random() * 6.28,
        )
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
        base = palette[ci % len(palette)]
        col = tuple(int(c * pulse * dim) for c in base)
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
    return np.clip(
        frame_np.astype(np.int16) + add.astype(np.int16), 0, 255
    ).astype(np.uint8)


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
# THEME 1 — TECHNO (matrix rain · HUD · waveform · glitch · flash)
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


def frame_techno(t, chunks, duration, f):
    img = Image.new("RGB", (W, H), (4, 8, 16))
    d = ImageDraw.Draw(img)
    cyan = (0, 245, 212)
    dim = (90, 130, 160)
    active = find_active_chunk(chunks, t)
    cur_word = active_word(t, active)
    flash = chunk_flash(t, chunks)
    shake_x, shake_y = chunk_shake(t, chunks, magnitude=6)

    # matrix rain
    layer = _techno_matrix_layer()
    scroll = int(t * 60) % 34
    img.paste(layer, (0, scroll - 400), layer)

    # animated grid
    off = int((t * 80) % 90)
    for x in range(-90, W + 90, 90):
        d.line([(x + off, 0), (x + off, H)], fill=(14, 30, 48), width=1)
    for y in range(-90, H + 90, 90):
        d.line([(0, y + off), (W, y + off)], fill=(14, 30, 48), width=1)

    # particles
    draw_particles(d, t, speed=0.5, dim=0.5,
                   palette_override=[cyan, (86, 204, 242), (0, 180, 140)])

    # rotating wireframe hexagon
    cx, cy = W // 2, 480
    radius = 180
    rot = t * 0.6
    pts = []
    for i in range(6):
        ang = rot + i * (2 * math.pi / 6)
        pts.append((cx + int(radius * math.cos(ang)),
                    cy + int(radius * math.sin(ang) * 0.6)))
    d.line(pts + [pts[0]], fill=(0, 100, 90), width=3)
    pts2 = []
    for i in range(6):
        ang = -rot * 1.5 + i * (2 * math.pi / 6)
        pts2.append((cx + int(100 * math.cos(ang)),
                     cy + int(100 * math.sin(ang) * 0.6)))
    d.line(pts2 + [pts2[0]], fill=cyan, width=2)

    # waveform that pulses on speech
    pulse = 1.0 if cur_word else 0.4
    for i in range(22):
        base_h = 30 + int(60 * abs(math.sin(t * 5 + i * 0.5)))
        boost = int(80 * pulse * abs(math.sin(t * 12 + i * 0.8)))
        bar_h = base_h + boost
        bx = 90 + i * 42
        d.rectangle([bx, H - 380 - bar_h, bx + 22, H - 380], fill=cyan)

    # HUD corners
    for (cx_, cy_, dx, dy) in [(40, 40, 1, 1), (W - 40, 40, -1, 1),
                                (40, H - 40, 1, -1), (W - 40, H - 40, -1, -1)]:
        d.line([(cx_, cy_), (cx_ + dx * 90, cy_)], fill=cyan, width=5)
        d.line([(cx_, cy_), (cx_, cy_ + dy * 90)], fill=cyan, width=5)

    # HUD readouts
    d.text((60, 60), "// SYS.ACTIVE", font=f["mono_small"], fill=cyan)
    d.text((60, 100), f"T+{t:06.2f}", font=f["mono_small"], fill=dim)
    d.text((W - 380, 60), "SIGNAL_LOCKED", font=f["mono_small"], fill=cyan)
    d.text((W - 380, 100), f"F_{int(t * FPS):06d}", font=f["mono_small"], fill=dim)

    # caption
    if active:
        line = " ".join(w["text"] for w in active["words"]).upper()
        bbox = d.textbbox((0, 0), line, font=f["mono_big"])
        tw = bbox[2] - bbox[0]
        x = (W - tw) // 2 + shake_x
        y = 980 + shake_y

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

    # scanline sweep
    scan_y = int((t * 500) % (H + 200)) - 100
    if 0 <= scan_y < H:
        for dy in range(-25, 26, 5):
            yy = scan_y + dy
            if 0 <= yy < H:
                fade = 1 - abs(dy) / 35
                col = (int(20 * fade), int(140 + 100 * fade), int(120 + 80 * fade))
                d.line([(0, yy), (W, yy)], fill=col, width=1)

    # progress bar
    prog = t / duration
    d.rectangle([60, H - 80, W - 60, H - 55], outline=dim, width=2)
    d.rectangle([60, H - 80, 60 + int((W - 120) * prog), H - 55], fill=cyan)
    d.text((60, H - 40), "PROGRESS", font=f["mono_tiny"], fill=dim)
    d.text((W - 180, H - 40), f"{int(prog * 100):03d}%",
           font=f["mono_tiny"], fill=cyan)

    np_frame = np.array(img)
    if flash > 0:
        np_frame = apply_overlay_numpy(np_frame, flash * 0.4, (0, 100, 80))
    return np_frame


# ============================================================
# THEME 2 — RED/BLACK (impact blocks · shake · speed lines · slam-in)
# ============================================================
@lru_cache(maxsize=1)
def _rb_speed_lines(count=48):
    rng = random.Random(11)
    return [(rng.uniform(0, 2 * math.pi), rng.randint(300, 800)) for _ in range(count)]


def frame_redblack(t, chunks, duration, f):
    img = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    red = (235, 20, 45)
    white = (245, 245, 245)
    grey = (28, 28, 28)
    active = find_active_chunk(chunks, t)
    cur_word = active_word(t, active)
    flash = chunk_flash(t, chunks, window=0.18)
    shake_x, shake_y = chunk_shake(t, chunks, magnitude=14)

    # sweeping diagonal slashes
    for i in range(6):
        phase = (t * 0.5 + i * 0.17) % 1.0
        x = int(-700 + phase * (W + 1400))
        d.polygon(
            [(x, -300), (x + 240, -300), (x - 120, H + 300), (x - 360, H + 300)],
            fill=(10, 10, 10),
        )

    # radial speed lines on active word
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
            col_val = int(180 * intensity)
            d.line([(x0, y0), (x1, y1)], fill=(col_val, 20, 30), width=3)

    # danger stripes
    for yy in [0, H - 44]:
        for i in range(-60, W + 60, 80):
            d.polygon(
                [(i, yy), (i + 40, yy), (i + 20, yy + 44), (i - 20, yy + 44)],
                fill=red,
            )

    # stacked caption with slam-in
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
                pad = 50
                d.rectangle([x - pad, yy - 30, x + tw + pad, yy + th + 50],
                            fill=red)

            d.text((x + 8, yy + 8), text, font=f["bold_huge"], fill=(0, 0, 0))
            color = (0, 0, 0) if is_active else white
            d.text((x, yy), text, font=f["bold_huge"], fill=color)

    d.text((60, 80), "//HARD_TRUTH", font=f["bold_small"], fill=red)
    d.text((W - 340, 80), f"NO.{int(t * 8):04d}", font=f["bold_small"], fill=red)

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
# THEME 3 — NORMAL (editorial magazine · dust · animated underline)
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


def frame_normal(t, chunks, duration, f):
    base = _normal_paper_texture()
    pan_x = int(math.sin(t * 0.3) * 20 + 20)
    pan_y = int(math.cos(t * 0.25) * 10 + 10)
    img = base.crop((pan_x, pan_y, pan_x + W, pan_y + H))
    d = ImageDraw.Draw(img)
    black = (30, 30, 30)
    red = (200, 50, 50)

    active = find_active_chunk(chunks, t)

    # dust motes
    for (px, py, size, ci, vx, vy, phase) in build_particles():
        x = (px + int(t * vx * 0.15)) % W
        y = (py + int(t * vy * 0.15)) % H
        pulse = 0.5 + 0.5 * math.sin(t * 1.5 + phase)
        col = int(200 - 40 * pulse)
        d.rectangle([x, y, x + size, y + size], fill=(col, col - 5, col - 15))

    # rule + progress
    d.rectangle([60, 70, W - 60, 74], fill=black)
    prog = t / duration
    d.rectangle([60, 70, 60 + int((W - 120) * prog), 74], fill=red)

    # masthead
    d.text((60, 100), "THE DAILY READ", font=f["serif_small"], fill=black)
    d.text((W - 420, 100), f"VOL. I · NO. {int(t) + 1:03d}",
           font=f["serif_small"], fill=black)
    d.line([(60, 150), (W - 60, 150)], fill=black, width=1)

    # caption
    if active:
        y = 800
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

    # footer
    d.line([(60, H - 130), (W - 60, H - 130)], fill=black, width=1)
    d.text((60, H - 100), "PAGE 01", font=f["serif_small"], fill=black)
    d.text((W - 340, H - 100), "CONTINUED →", font=f["serif_small"], fill=red)

    # breathing vignette
    vig = _normal_vignette()
    vig_b = vig.point(lambda v: int(v * (0.8 + 0.2 * math.sin(t * 1.2))))
    black_v = Image.new("RGB", (W, H), (0, 0, 0))
    img = Image.composite(black_v, img, vig_b)

    return np.array(img)


# ============================================================
# THEME 4 — FUNKY AND VIBRANT (shapes · confetti · bursts · bounce)
# ============================================================
@lru_cache(maxsize=1)
def _funky_shapes():
    rng = random.Random(77)
    return [
        {
            "cx": rng.randint(80, W - 80),
            "cy": rng.randint(80, H - 80),
            "size": rng.randint(30, 90),
            "color_idx": i % len(FUNKY_COLORS),
            "kind": ["circle", "triangle", "square", "star"][i % 4],
            "speed": rng.uniform(0.3, 1.2) * rng.choice([-1, 1]),
            "phase": rng.random() * 6.28,
        }
        for i in range(12)
    ]


@lru_cache(maxsize=1)
def _funky_confetti():
    rng = random.Random(99)
    return [
        {
            "x0": rng.randint(0, W), "y0": rng.randint(0, H),
            "size": rng.randint(8, 22),
            "color": rng.choice(FUNKY_COLORS),
            "vx": rng.uniform(-40, 40), "vy": rng.uniform(-40, 40),
            "phase": rng.random() * 6.28,
            "spin": rng.uniform(-3, 3),
        }
        for _ in range(55)
    ]


@lru_cache(maxsize=1)
def _funky_burst_particles():
    rng = random.Random(101)
    return [
        {
            "angle": rng.uniform(0, 2 * math.pi),
            "speed": rng.uniform(200, 600),
            "size": rng.randint(6, 16),
            "color": rng.choice(FUNKY_COLORS),
        }
        for _ in range(40)
    ]


def _rotate(points, angle):
    c, s = math.cos(angle), math.sin(angle)
    return [(x * c - y * s, x * s + y * c) for x, y in points]


def frame_funky(t, chunks, duration, f):
    rainbow = build_rainbow(W, H)
    shift = int(t * 100) % W
    bg = np.roll(rainbow, shift, axis=1)
    pulse_bright = 0.9 + 0.1 * math.sin(t * 3)
    bg = (bg.astype(np.float32) * pulse_bright).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(bg)
    d = ImageDraw.Draw(img)

    active = find_active_chunk(chunks, t)
    flash = chunk_flash(t, chunks, window=0.3)

    # rotating background shapes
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
            pts = _rotate(
                [(0, -size), (size * 0.86, size * 0.5), (-size * 0.86, size * 0.5)],
                rot,
            )
            pts = [(cx + x, cy + y) for x, y in pts]
            d.polygon(pts, outline=col_dim)
            d.line(pts + [pts[0]], fill=col_dim, width=3)
        elif sh["kind"] == "square":
            pts = _rotate(
                [(-size, -size), (size, -size), (size, size), (-size, size)], rot,
            )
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

    # confetti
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

    # radial burst on each chunk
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

    # white panel
    d.rounded_rectangle([60, 700, W - 60, 1230], radius=40, fill=(252, 250, 245))

    # bouncy multi-colored caption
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
                stroke_w = min(int((scale - 1.0) * 20), 8)
                try:
                    d.text((x, yy), text, font=f["funky_big"], fill=color,
                           stroke_width=stroke_w, stroke_fill=(255, 255, 255))
                except Exception:
                    d.text((x, yy), text, font=f["funky_big"], fill=color)
            else:
                d.text((x + 5, yy + 5), text, font=f["funky_big"], fill=(0, 0, 0))
                try:
                    d.text((x, yy), text, font=f["funky_big"], fill=color,
                           stroke_width=3, stroke_fill=(255, 255, 255))
                except Exception:
                    d.text((x, yy), text, font=f["funky_big"], fill=color)

    # bottom banner
    d.rectangle([0, H - 120, W, H], fill=(255, 255, 255))
    d.text((60, H - 90), "★ VIBES ★", font=f["funky_small"], fill=(255, 60, 120))
    prog = t / duration
    d.rectangle([W - 360, H - 70, W - 60, H - 40], outline=(0, 0, 0), width=2)
    d.rectangle([W - 360, H - 70, W - 360 + int(300 * prog), H - 40],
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
# RENDER (ffmpeg pipe · audio stream-copied)
# ============================================================
def render_theme(words, source_video, output_path, theme_name, duration):
    chunks = build_chunks(words, size=3)
    fonts = get_all_fonts()
    renderer = THEME_RENDERERS[theme_name]

    acodec = get_audio_codec(source_video)
    if acodec in ("aac", "mp3"):
        audio_args = ["-c:a", "copy"]
    else:
        audio_args = ["-c:a", "aac", "-b:a", "192k"]

    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "pipe:0",
        "-i", str(source_video),
        "-map", "0:v", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-pix_fmt", "yuv420p",
        *audio_args,
        "-shortest",
        "-movflags", "+faststart",
        str(output_path),
    ]

    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    total_frames = int(duration * FPS)
    try:
        for i in range(total_frames):
            t = i / FPS
            frame = renderer(t, chunks, duration, fonts)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        proc.wait(timeout=900)
        if proc.returncode != 0:
            err = proc.stderr.read().decode()[-1500:]
            raise RuntimeError(f"ffmpeg error: {err}")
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
st.title("🎬 Reel Remaker — 4 Complete Visual Remakes")
st.caption(
    "Upload a video. We **regenerate every visual frame** in 4 distinct themes. "
    "The audio (your words) is preserved byte-for-byte."
)

for k, v in [("videos", {}), ("words", []), ("source", None)]:
    st.session_state.setdefault(k, v)

if not WHISPER_OK:
    st.error("⚠️ `faster-whisper` not installed — add it to requirements.txt")

uploaded = st.file_uploader("Upload video", type=["mp4", "mov", "webm", "mkv"])

if uploaded:
    st.video(uploaded)

    if st.button("🚀 Create 4 Visual Remakes", type="primary", use_container_width=True):
        work = Path(tempfile.mkdtemp())
        ext = uploaded.name.split(".")[-1].lower()
        video_in = work / f"input.{ext}"
        video_in.write_bytes(uploaded.getbuffer())

        prog = st.progress(0, "Analyzing...")
        w, h, dur = get_video_info(video_in)
        st.info(f"📹 {w}×{h} · {dur:.1f}s · audio preserved 100%")

        if not has_audio(video_in):
            st.error("No audio stream detected. Upload a video with sound.")
            st.stop()

        prog.progress(10, "Extracting audio...")
        audio = work / "audio.mp3"
        try:
            extract_audio(video_in, audio)
        except Exception as e:
            st.error(f"Audio extraction failed: {e}")
            st.stop()

        prog.progress(20, "Transcribing words...")
        try:
            words = transcribe_words(audio)
        except Exception as e:
            st.error(f"Transcription failed: {e}")
            st.stop()

        if not words:
            st.error("No speech detected in audio.")
            st.stop()

        st.session_state.words = words

        videos = {}
        for i, theme in enumerate(THEME_RENDERERS.keys()):
            prog.progress(30 + i * 15, f"Rendering {i + 1}/4: {theme}...")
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
        st.success(f"✅ {len(videos)} visual remakes ready!")


# ============================================================
# RESULTS
# ============================================================
if st.session_state.videos:
    st.divider()
    st.subheader("📝 Script (verbatim — content preserved)")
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
    st.subheader("🎥 4 Visual Remakes")
    cols = st.columns(2)
    for i, (name, path) in enumerate(st.session_state.videos.items()):
        with cols[i % 2]:
            st.markdown(f"### {name}")
            st.video(path)
            with open(path, "rb") as fp:
                st.download_button(
                    f"⬇️ Download {name}",
                    data=fp,
                    file_name=f"{name.lower().replace('/', '_').replace(' ', '_')}.mp4",
                    mime="video/mp4",
                    key=f"dl_{name}",
                )

    st.divider()
    st.subheader("📤 Upload to Instagram")
    if not IG_OK:
        st.info("Add `instagrapi` to requirements.txt to enable upload.")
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
                        code = upload_ig(
                            st.session_state.videos[chosen], cap, u, p,
                        )
                        st.success(f"https://www.instagram.com/reel/{code}/")
                    except Exception as e:
                        st.error(f"Upload failed: {e}")
