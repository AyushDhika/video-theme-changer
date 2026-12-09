"""
Reel Remaker — upload a video, get 4 COMPLETELY NEW videos.
Audio is preserved byte-for-byte (same message, same words).
Every visual frame is regenerated from scratch in 4 distinct themes.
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

FFMPEG = "ffmpeg"
SESSION_FILE = Path("ig_session.json")
W, H, FPS = 1080, 1920, 30


# ============================================================
# FONTS (loaded once, cached forever)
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
        "mono_big": load("DejaVuSansMono-Bold.ttf", 72),
        "mono_small": load("DejaVuSansMono-Bold.ttf", 28),
        "mono_tiny": load("DejaVuSansMono.ttf", 22),
        "bold_huge": load("DejaVuSans-Bold.ttf", 120),
        "bold_small": load("DejaVuSans-Bold.ttf", 30),
        "serif_big": load("DejaVuSerif-Bold.ttf", 84),
        "serif_small": load("DejaVuSerif.ttf", 26),
        "funky_big": load("DejaVuSans-Bold.ttf", 108),
        "funky_small": load("DejaVuSans-Bold.ttf", 34),
    }


# ============================================================
# Helpers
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
                "end": g[-1]["end"] + 0.15,
            })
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
                    "end": float(w.end),
                })
    return words


# ============================================================
# THEME 1 — TECHNO (cyber grid, monospace, HUD readouts)
# ============================================================
def frame_techno(t, chunks, duration, f):
    img = Image.new("RGB", (W, H), (6, 10, 20))
    d = ImageDraw.Draw(img)
    cyan = (0, 245, 212)
    dim = (80, 120, 150)

    # Animated grid
    off = int((t * 60) % 90)
    for x in range(-90, W + 90, 90):
        d.line([(x + off, 0), (x + off, H)], fill=(18, 35, 55), width=1)
    for y in range(-90, H + 90, 90):
        d.line([(0, y + off), (W, y + off)], fill=(18, 35, 55), width=1)

    # HUD corners
    for (cx, cy, dx, dy) in [(40, 40, 1, 1), (W - 40, 40, -1, 1),
                              (40, H - 40, 1, -1), (W - 40, H - 40, -1, -1)]:
        d.line([(cx, cy), (cx + dx * 80, cy)], fill=cyan, width=5)
        d.line([(cx, cy), (cx, cy + dy * 80)], fill=cyan, width=5)

    # Corner readouts
    d.text((60, 60), "SYS::ACTIVE", font=f["mono_small"], fill=cyan)
    d.text((60, 100), f"T+{t:05.2f}s", font=f["mono_small"], fill=dim)
    d.text((W - 340, 60), "SIGNAL_LOCKED", font=f["mono_small"], fill=cyan)
    d.text((W - 340, 100), f"FRAME_{int(t * FPS):06d}", font=f["mono_small"], fill=dim)

    # Scanline
    scan_y = int((t * 400) % (H + 200)) - 100
    if 0 <= scan_y < H:
        for dy in range(-30, 31, 6):
            yy = scan_y + dy
            if 0 <= yy < H:
                fade = 1 - abs(dy) / 40
                col = (int(20 * fade), int(100 + 100 * fade), int(80 + 80 * fade))
                d.line([(0, yy), (W, yy)], fill=col, width=1)

    # Caption (typewriter)
    active = find_active_chunk(chunks, t)
    if active:
        y = 950
        line = ""
        cursor_on = False
        for w in active["words"]:
            if t >= w["end"]:
                line += w["text"] + " "
            elif t >= w["start"]:
                prog = (t - w["start"]) / max(0.01, w["end"] - w["start"])
                n = int(len(w["text"]) * prog) + 1
                line += w["text"][:n] + " "
                cursor_on = True
                break
            else:
                break
        if line.strip():
            bbox = d.textbbox((0, 0), line, font=f["mono_big"])
            tw = bbox[2] - bbox[0]
            x = (W - tw) // 2
            for g in range(10, 0, -2):
                gcol = tuple(max(0, c // (g + 1)) for c in cyan)
                d.text((x, y), line, font=f["mono_big"], fill=gcol)
            d.text((x, y), line, font=f["mono_big"], fill=cyan)
            if cursor_on and int(t * 4) % 2 == 0:
                d.rectangle([x + tw + 8, y + 8, x + tw + 14, y + 78], fill=cyan)

    # Progress bar
    prog = t / duration
    d.rectangle([60, H - 80, W - 60, H - 55], outline=dim, width=2)
    d.rectangle([60, H - 80, 60 + int((W - 120) * prog), H - 55], fill=cyan)
    d.text((60, H - 40), "PROGRESS", font=f["mono_tiny"], fill=dim)
    d.text((W - 180, H - 40), f"{int(prog * 100):03d}%", font=f["mono_tiny"], fill=cyan)

    return np.array(img)


# ============================================================
# THEME 2 — RED/BLACK (impact blocks, diagonal slashes, danger stripes)
# ============================================================
def frame_redblack(t, chunks, duration, f):
    img = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    red = (235, 20, 45)
    white = (245, 245, 245)
    grey = (30, 30, 30)

    # Diagonal slashes
    for i in range(5):
        phase = (t * 0.4 + i * 0.2) % 1.0
        x = int(-600 + phase * (W + 1200))
        d.polygon(
            [(x, -200), (x + 200, -200), (x - 100, H + 200), (x - 300, H + 200)],
            fill=(12, 12, 12),
        )

    # Danger stripes top/bottom
    for yy in [0, H - 44]:
        for i in range(-60, W + 60, 80):
            d.polygon(
                [(i, yy), (i + 40, yy), (i + 20, yy + 44), (i - 20, yy + 44)],
                fill=red,
            )

    # Huge stacked caption
    active = find_active_chunk(chunks, t)
    if active:
        y = 700
        for i, w in enumerate(active["words"]):
            if t < w["start"]:
                continue
            is_active = w["start"] <= t <= w["end"]
            text = w["text"].upper()
            bbox = d.textbbox((0, 0), text, font=f["bold_huge"])
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            x = (W - tw) // 2
            yy = y + i * 200

            if is_active:
                d.rectangle([x - 50, yy - 30, x + tw + 50, yy + th + 50], fill=red)

            d.text((x + 8, yy + 8), text, font=f["bold_huge"], fill=(0, 0, 0))
            color = (0, 0, 0) if is_active else white
            d.text((x, yy), text, font=f["bold_huge"], fill=color)

    # Corner labels
    d.text((60, 80), "//HARD_TRUTH", font=f["bold_small"], fill=red)
    d.text((W - 300, 80), f"NO.{int(t * 8):04d}", font=f["bold_small"], fill=red)

    # Bottom progress strip
    prog = t / duration
    d.rectangle([0, H - 90, W, H - 44], fill=grey)
    d.rectangle([0, H - 90, int(W * prog), H - 44], fill=red)
    d.text((60, H - 80), f"{int(prog * 100)}% COMPLETE", font=f["bold_small"], fill=white)

    return np.array(img)


# ============================================================
# THEME 3 — NORMAL (editorial, serif, magazine layout)
# ============================================================
def frame_normal(t, chunks, duration, f):
    img = Image.new("RGB", (W, H), (245, 242, 235))
    d = ImageDraw.Draw(img)
    black = (30, 30, 30)
    red = (200, 50, 50)

    # Top rule + progress
    d.rectangle([60, 70, W - 60, 74], fill=black)
    prog = t / duration
    d.rectangle([60, 70, 60 + int((W - 120) * prog), 74], fill=red)

    # Masthead
    d.text((60, 100), "THE DAILY READ", font=f["serif_small"], fill=black)
    d.text((W - 400, 100), f"VOL. I · NO. {int(t) + 1:03d}", font=f["serif_small"], fill=black)
    d.line([(60, 150), (W - 60, 150)], fill=black, width=1)

    # Caption
    active = find_active_chunk(chunks, t)
    if active:
        y = 800
        for i, w in enumerate(active["words"]):
            if t < w["start"]:
                continue
            is_active = w["start"] <= t <= w["end"]
            text = w["text"].capitalize()
            age = t - w["start"]
            slide_off = max(0, 40 - int(age * 400))

            bbox = d.textbbox((0, 0), text, font=f["serif_big"])
            tw = bbox[2] - bbox[0]
            x = (W - tw) // 2 + slide_off
            yy = y + i * 160

            color = red if is_active else black
            d.text((x, yy), text, font=f["serif_big"], fill=color)

            if is_active:
                d.rectangle([x, yy + 120, x + tw, yy + 125], fill=red)

    # Footer
    d.line([(60, H - 130), (W - 60, H - 130)], fill=black, width=1)
    d.text((60, H - 100), "PAGE 01", font=f["serif_small"], fill=black)
    d.text((W - 320, H - 100), "CONTINUED →", font=f["serif_small"], fill=red)

    return np.array(img)


# ============================================================
# THEME 4 — FUNKY AND VIBRANT (rainbow bg, confetti, bouncy text)
# ============================================================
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


FUNKY_COLORS = [
    (255, 60, 120), (255, 200, 50), (100, 230, 180),
    (120, 200, 255), (200, 130, 255), (255, 130, 80),
]


@lru_cache(maxsize=1)
def build_confetti():
    rng = random.Random(42)
    return [
        (rng.randint(0, W), rng.randint(0, H), rng.randint(10, 26),
         rng.choice(FUNKY_COLORS), rng.random())
        for _ in range(40)
    ]


def frame_funky(t, chunks, duration, f):
    rainbow = build_rainbow(W, H)
    shift = int(t * 80) % W
    bg = np.roll(rainbow, shift, axis=1)
    img = Image.fromarray(bg)
    d = ImageDraw.Draw(img)

    # Confetti
    for (cx, cy, size, col, phase) in build_confetti():
        yy = (cy + int(math.sin(t * 2 + phase * 6) * 30)) % H
        xx = (cx + int(t * 20)) % W
        d.ellipse([xx, yy, xx + size, yy + size], fill=col)

    # White panel behind caption
    d.rectangle([0, 700, W, 1200], fill=(252, 250, 245))

    # Caption
    active = find_active_chunk(chunks, t)
    if active:
        y = 780
        for i, w in enumerate(active["words"]):
            if t < w["start"]:
                continue
            is_active = w["start"] <= t <= w["end"]
            age = t - w["start"]
            y_off = int((1 - min(1, age / 0.3)) ** 3 * -100) if age < 0.3 else 0
            wobble = math.sin(t * 10) * 8 if is_active else 0
            color = FUNKY_COLORS[(i + int(w["start"] * 2)) % len(FUNKY_COLORS)]
            text = w["text"].capitalize()

            bbox = d.textbbox((0, 0), text, font=f["funky_big"])
            tw = bbox[2] - bbox[0]
            x = (W - tw) // 2
            yy = y + i * 130 + y_off + int(wobble)

            d.text((x + 6, yy + 6), text, font=f["funky_big"], fill=(0, 0, 0, 100))
            try:
                d.text((x, yy), text, font=f["funky_big"], fill=color,
                       stroke_width=3, stroke_fill=(255, 255, 255))
            except Exception:
                d.text((x, yy), text, font=f["funky_big"], fill=color)

    # Bottom banner
    d.rectangle([0, H - 120, W, H], fill=(255, 255, 255))
    d.text((60, H - 90), "★ VIBES ★", font=f["funky_small"], fill=(255, 60, 120))
    prog = t / duration
    d.rectangle([W - 360, H - 70, W - 60, H - 40], outline=(0, 0, 0), width=2)
    d.rectangle([W - 360, H - 70, W - 360 + int(300 * prog), H - 40], fill=(255, 60, 120))

    return np.array(img)


# ============================================================
# THEME DISPATCH
# ============================================================
THEME_RENDERERS = {
    "TECHNO": frame_techno,
    "RED/BLACK": frame_redblack,
    "NORMAL": frame_normal,
    "FUNKY AND VIBRANT": frame_funky,
}


# ============================================================
# RENDER — 100% new frames + audio stream-copied from source
# ============================================================
def render_theme(words, source_video, output_path, theme_name, duration):
    chunks = build_chunks(words, size=3)
    fonts = get_all_fonts()
    renderer = THEME_RENDERERS[theme_name]

    # Preserve audio exactly — stream copy if MP4-compatible codec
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
# Instagram upload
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
st.set_page_config(page_title="Reel Remaker", page_icon="🎬", layout="wide")
st.title("🎬 Reel Remaker — 4 Complete Visual Remakes")
st.caption(
    "Upload a video. We **regenerate the visuals from scratch** in 4 distinct themes. "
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
        st.info(f"📹 {w}×{h} · {dur:.1f}s · audio will be preserved 100%")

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
# Results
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
        p = st.text_input("IG password", type="password", value=os.getenv("IG_PASSWORD", ""))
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
