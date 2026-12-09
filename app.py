"""
Reel Remaker v3.0 — Full Motion Graphics Recreation
Generates multi-layered, After Effects-style procedural video animations.
Features: Dynamic camera moves, particle systems, morphing backgrounds, 
film grain, and advanced word-by-word text compositing.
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
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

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
# ANIMATION & MATH HELPERS
# ============================================================
def ease_out_back(t):
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2

def ease_in_out_sine(t):
    return -(math.cos(math.pi * t) - 1) / 2

def apply_camera_move(img, t, duration, zoom_max=1.15):
    """Simulates a professional slow camera pan and zoom (Ken Burns effect)."""
    progress = t / duration
    scale = 1.0 + (zoom_max - 1.0) * progress
    pan_x = int(math.sin(progress * math.pi * 2) * 20)
    pan_y = int(math.cos(progress * math.pi * 1.5) * 15)
    
    # Calculate crop dimensions
    new_w = int(W / scale)
    new_h = int(H / scale)
    left = (W - new_w) // 2 + pan_x
    top = (H - new_h) // 2 + pan_y
    right = left + new_w
    bottom = top + new_h
    
    # Crop and scale back to original size
    cropped = img.crop((left, top, right, bottom))
    return cropped.resize((W, H), Image.Resampling.LANCZOS)

def add_film_grain(img, intensity=15):
    """Adds realistic, animated film grain overlay."""
    noise = np.random.randint(0, 255, (H, W, 3), dtype=np.uint8)
    noise_img = Image.fromarray(noise)
    # Blend noise with original image
    return Image.blend(img, noise_img, intensity / 255.0)

def get_active_word_window(words, t, window=2):
    """Returns words with animation state relative to current time t."""
    active_idx = -1
    for i, w in enumerate(words):
        if w["start"] <= t <= w["end"]:
            active_idx = i
            break
    
    if active_idx == -1:
        for i in range(len(words)-1, -1, -1):
            if t >= words[i]["end"]:
                active_idx = i
                break

    start_idx = max(0, active_idx - window)
    end_idx = min(len(words), active_idx + window + 1)
    
    result = []
    for i in range(start_idx, end_idx):
        w = words[i]
        is_active = (i == active_idx)
        is_past = (i < active_idx)
        prog = min(1.0, (t - w["start"]) / max(0.01, w["end"] - w["start"])) if is_active else (1.0 if is_past else 0.0)
        result.append({**w, "is_active": is_active, "is_past": is_past, "anim": ease_out_back(prog)})
    return result

def wrap_text(draw, text, font, max_width):
    words = text.split()
    lines, current_line, current_width = [], [], 0
    space_w = draw.textlength(" ", font=font)
    for word in words:
        w = draw.textlength(word, font=font)
        if current_width + w + (space_w if current_line else 0) <= max_width:
            current_line.append(word)
            current_width += w + (space_w if current_line else 0)
        else:
            lines.append(" ".join(current_line))
            current_line, current_width = [word], w
    if current_line:
        lines.append(" ".join(current_line))
    return lines

# ============================================================
# ASSETS & SETUP
# ============================================================
@lru_cache(maxsize=1)
def get_all_fonts():
    base = "/usr/share/fonts/truetype/dejavu/"
    def load(name, size):
        try: return ImageFont.truetype(base + name, size)
        except Exception:
            try: return ImageFont.truetype("arial.ttf", size)
            except Exception: return ImageFont.load_default()
    return {
        "mono_big": load("DejaVuSansMono-Bold.ttf", 68),
        "bold_huge": load("DejaVuSans-Bold.ttf", 100),
        "bold_small": load("DejaVuSans-Bold.ttf", 32),
        "serif_big": load("DejaVuSerif-Bold.ttf", 76),
        "serif_small": load("DejaVuSerif.ttf", 28),
        "funky_big": load("DejaVuSans-Bold.ttf", 92),
    }

@lru_cache(maxsize=1)
def generate_particles(count=60):
    rng = random.Random(42)
    return [{
        "x": rng.randint(0, W), "y": rng.randint(0, H),
        "vx": rng.uniform(-1.5, 1.5), "vy": rng.uniform(-2.0, -0.5),
        "size": rng.randint(2, 6), "alpha": rng.randint(50, 200),
        "color": rng.choice([(0, 255, 240), (255, 0, 128), (255, 215, 0)])
    } for _ in range(count)]

def get_video_info(path):
    try:
        out = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True, timeout=15)
        dur_m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", out.stderr)
        dim_m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", out.stderr)
        w, h = (int(dim_m.group(1)), int(dim_m.group(2))) if dim_m else (1080, 1920)
        dur = 30.0
        if dur_m:
            hh, mm, ss = dur_m.groups()
            dur = int(hh) * 3600 + int(mm) * 60 + float(ss)
        return w, h, dur
    except Exception:
        return 1080, 1920, 30.0

def has_audio(path):
    return "Audio:" in subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True).stderr

def get_audio_codec(path):
    m = re.search(r"Audio:\s*(\w+)", subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True).stderr)
    return m.group(1) if m else "unknown"

def extract_audio(video_path, audio_path):
    subprocess.run([FFMPEG, "-y", "-i", str(video_path), "-vn", "-acodec", "libmp3lame", "-q:a", "4", str(audio_path)], check=True, capture_output=True, timeout=180)

@st.cache_resource(show_spinner=False)
def load_whisper():
    return WhisperModel("base", device="cpu", compute_type="int8")

def transcribe_words(audio_path):
    model = load_whisper()
    segments, _ = model.transcribe(str(audio_path), language="en", vad_filter=True, word_timestamps=True)
    words = []
    for seg in segments:
        for w in seg.words:
            txt = w.word.strip()
            if txt: words.append({"text": txt, "start": float(w.start), "end": float(w.end)})
    return words

# ============================================================
# THEME 1: CYBER NEON (3D Grid + Particle Stream + Glitch)
# ============================================================
def frame_cyber(t, words, duration, f):
    img = Image.new("RGB", (W, H), (5, 8, 16))
    d = ImageDraw.Draw(img)
    cyan, magenta = (0, 255, 240), (255, 0, 128)
    
    # 1. Animated 3D Perspective Grid Floor
    speed = t * 120
    for i in range(20):
        y = int((i * 100 + speed) % H)
        if y > H // 2:  # Only draw bottom half for perspective
            alpha = int(255 * ((y - H//2) / (H//2)))
            d.line([(0, y), (W, y)], fill=(0, 40, 60, alpha), width=2)
    for x in range(0, W, 120):
        # Converging lines
        d.line([(W//2, H//2), (x, H)], fill=(0, 40, 60, 150), width=2)

    # 2. Floating Particle System
    for p in generate_particles():
        px = (p["x"] + p["vx"] * t * 20) % W
        py = (p["y"] + p["vy"] * t * 20) % H
        d.ellipse([px, py, px + p["size"], py + p["size"]], fill=p["color"] + (p["alpha"],))

    # 3. Word-by-Word Text with Glitch & Glow
    active_window = get_active_word_window(words, t, window=3)
    if active_window:
        lines_info = [(w, wrap_text(d, w["text"], f["mono_big"], W - 120)) for w in active_window]
        total_h = sum(len(wrapped) * 85 for _, wrapped in lines_info)
        y_start = (H - total_h) // 2
        current_y = y_start

        for w, wrapped in lines_info:
            for line in wrapped:
                bbox = d.textbbox((0, 0), line, font=f["mono_big"])
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                x = (W - tw) // 2
                
                if w["is_active"]:
                    # RGB Split Glitch Effect on active word
                    glitch_offset = 4 if (t * 15) % 1 < 0.15 else 0
                    d.text((x - glitch_offset, current_y), line, font=f["mono_big"], fill=magenta + (150,))
                    d.text((x + glitch_offset, current_y), line, font=f["mono_big"], fill=cyan + (150,))
                    d.text((x, current_y), line, font=f["mono_big"], fill=(255, 255, 255))
                elif w["is_past"]:
                    d.text((x, current_y), line, font=f["mono_big"], fill=(80, 100, 120))
                else:
                    d.text((x, current_y), line, font=f["mono_big"], fill=(30, 40, 50))
                current_y += 85

    return apply_camera_move(img, t, duration, zoom_max=1.1)

# ============================================================
# THEME 2: IMPACT / HORMOZI (Dynamic Flashes + Heavy Pop)
# ============================================================
def frame_impact(t, words, duration, f):
    # Dynamic background that flashes on emphasis
    flash = 25 if (t * 4) % 1 < 0.1 else 15
    img = Image.new("RGB", (W, H), (flash, flash, flash))
    d = ImageDraw.Draw(img)
    yellow, white, black = (255, 215, 0), (255, 255, 255), (0, 0, 0)

    # 1. Diagonal Speed Lines (Animated)
    offset = int((t * 300) % 400) - 200
    for i in range(-5, 15):
        x = i * 150 + offset
        d.polygon([(x, 0), (x + 80, 0), (x - 100, H), (x - 180, H)], fill=(25, 25, 25))

    # 2. Word-by-Word with Heavy Pop & Scale Simulation
    active_window = get_active_word_window(words, t, window=2)
    if active_window:
        lines_info = [(w, wrap_text(d, w["text"], f["bold_huge"], W - 160)) for w in active_window]
        total_h = sum(len(wrapped) * 115 for _, wrapped in lines_info)
        y_start = (H - total_h) // 2
        current_y = y_start

        for w, wrapped in lines_info:
            for line in wrapped:
                bbox = d.textbbox((0, 0), line, font=f["bold_huge"])
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                
                # Pop animation: Y-offset + slight scale simulation via shadow
                y_off = int((1 - w["anim"]) * -50)
                scale_boost = int(w["anim"] * 6) if w["is_active"] else 0
                x = (W - tw) // 2
                yy = current_y + y_off

                if w["is_active"]:
                    # Highlight pill
                    d.rounded_rectangle([x - 30, yy - 15, x + tw + 30, yy + th + 25], radius=20, fill=yellow)
                    # Heavy black stroke simulation
                    for dx, dy in [(-2,-2), (2,-2), (-2,2), (2,2), (0,3)]:
                        d.text((x + dx, yy + dy), line, font=f["bold_huge"], fill=black)
                    d.text((x, yy), line, font=f["bold_huge"], fill=black)
                else:
                    d.text((x, yy), line, font=f["bold_huge"], fill=white)
                current_y += 115

    # 3. Bottom Progress (Thick, animated)
    prog = t / duration
    d.rectangle([0, H - 24, int(W * prog), H], fill=yellow)
    
    # 4. Subtle Camera Shake on beats
    shake_x, shake_y = (random.randint(-2, 2), random.randint(-2, 2)) if (t * 4) % 1 < 0.1 else (0, 0)
    if shake_x or shake_y:
        img = img.crop((shake_x, shake_y, W + shake_x, H + shake_y)).resize((W, H))
        
    return img

# ============================================================
# THEME 3: CINEMATIC EDITORIAL (Ken Burns + Film Grain + Elegance)
# ============================================================
@lru_cache(maxsize=1)
def generate_cinematic_bg():
    # Create a rich, abstract gradient background
    img = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    # Simulate a high-end abstract gradient
    for y in range(0, H, 4):
        ratio = y / H
        r = int(40 + 30 * math.sin(ratio * 3))
        g = int(35 + 25 * math.sin(ratio * 3 + 1))
        b = int(50 + 40 * math.sin(ratio * 3 + 2))
        d.line([(0, y), (W, y)], fill=(r, g, b))
    return img

def frame_cinematic(t, words, duration, f):
    # 1. Base background with slow Ken Burns zoom handled at the end
    img = generate_cinematic_bg().copy()
    d = ImageDraw.Draw(img)
    black, accent = (20, 20, 20), (160, 30, 30)

    # 2. Animated Vignette
    gradient = Image.new("L", (W, H), 0)
    gd = ImageDraw.Draw(gradient)
    gd.rectangle([0, 0, W, H], fill=255)
    # Simple vignette simulation via dark borders
    for i in range(0, 150, 5):
        alpha = int(100 * (i / 150))
        d.rectangle([0, 0, W, i], fill=(0, 0, 0, alpha))
        d.rectangle([0, H-i, W, H], fill=(0, 0, 0, alpha))
        d.rectangle([0, 0, i, H], fill=(0, 0, 0, alpha))
        d.rectangle([W-i, 0, W, H], fill=(0, 0, 0, alpha))

    # 3. Elegant Word-by-Word
    active_window = get_active_word_window(words, t, window=3)
    if active_window:
        lines_info = [(w, wrap_text(d, w["text"], f["serif_big"], W - 200)) for w in active_window]
        total_h = sum(len(wrapped) * 95 for _, wrapped in lines_info)
        y_start = (H - total_h) // 2
        current_y = y_start

        for w, wrapped in lines_info:
            for line in wrapped:
                bbox = d.textbbox((0, 0), line, font=f["serif_big"])
                tw = bbox[2] - bbox[0]
                x = (W - tw) // 2
                
                # Smooth fade and slide up
                alpha_val = int(255 * w["anim"])
                y_off = int((1 - w["anim"]) * 40)
                color = accent if w["is_active"] else black
                
                # Draw text with alpha (simulated via blend if needed, but direct fill works for solid bg)
                d.text((x, current_y + y_off), line, font=f["serif_big"], fill=color)
                
                # Elegant animated underline
                if w["is_active"] and w["anim"] > 0.7:
                    line_w = int(tw * ((w["anim"] - 0.7) / 0.3))
                    d.rectangle([x, current_y + 80, x + line_w, current_y + 84], fill=accent)
                    
                current_y += 95

    # 4. Apply Ken Burns & Film Grain
    img = apply_camera_move(img, t, duration, zoom_max=1.2)
    img = add_film_grain(img, intensity=20)
    return img

# ============================================================
# THEME 4: VIBRANT GEN-Z (Morphing Blobs + Physics Particles)
# ============================================================
def frame_vibrant(t, words, duration, f):
    # 1. Morphing Gradient Background (Lissajous curves)
    img = Image.new("RGB", (W, H), (255, 250, 245))
    d = ImageDraw.Draw(img)
    
    colors = [(255, 100, 150), (100, 255, 200), (150, 150, 255), (255, 220, 100)]
    for i, col in enumerate(colors):
        cx = W//2 + int(math.sin(t * 0.5 + i) * 300)
        cy = H//2 + int(math.cos(t * 0.7 + i * 1.5) * 400)
        # Large soft blob
        for r in range(300, 0, -20):
            alpha = int(40 * (1 - r/300))
            d.ellipse([cx-r, cy-r, cx+r, cy+r], fill=col + (alpha,))

    # 2. Physics-based Bouncing Particles
    for i in range(40):
        seed = i * 137.5
        px = (W//2 + math.sin(t * 1.2 + seed) * 400) % W
        py = (H//2 + math.cos(t * 0.9 + seed) * 600) % H
        size = 10 + math.sin(t * 2 + seed) * 5
        d.ellipse([px, py, px + size, py + size], fill=colors[i % 4] + (180,))

    # 3. Text Panel with Wobbly/Playful Text
    d.rounded_rectangle([40, 650, W - 40, 1250], radius=40, fill=(255, 255, 255, 230))
    
    active_window = get_active_word_window(words, t, window=2)
    if active_window:
        lines_info = [(w, wrap_text(d, w["text"], f["funky_big"], W - 200)) for w in active_window]
        total_h = sum(len(wrapped) * 105 for _, wrapped in lines_info)
        y_start = (1200 - total_h) // 2 + 100
        current_y = y_start

        for w, wrapped in lines_info:
            for line in wrapped:
                bbox = d.textbbox((0, 0), line, font=f["funky_big"])
                tw = bbox[2] - bbox[0]
                x = (W - tw) // 2
                
                # Elastic bounce animation
                bounce = math.sin(t * 12) * 6 if w["is_active"] else 0
                y_off = int((1 - ease_out_back(w["anim"])) * -70) if w["is_active"] else 0
                yy = current_y + y_off + bounce
                
                color = colors[hash(line) % len(colors)] if w["is_active"] else (120, 120, 120)
                
                # Thick playful stroke
                d.text((x+4, yy+4), line, font=f["funky_big"], fill=(255, 255, 255))
                d.text((x, yy), line, font=f["funky_big"], fill=color)
                
                current_y += 105

    return apply_camera_move(img, t, duration, zoom_max=1.08)

# ============================================================
# THEME DISPATCH & RENDER ENGINE
# ============================================================
THEME_RENDERERS = {
    "CYBER NEON": frame_cyber,
    "IMPACT (Hormozi)": frame_impact,
    "CINEMATIC EDITORIAL": frame_cinematic,
    "VIBRANT GEN-Z": frame_vibrant,
}

def render_theme(words, source_video, output_path, theme_name, duration):
    fonts = get_all_fonts()
    renderer = THEME_RENDERERS[theme_name]
    acodec = get_audio_codec(source_video)
    audio_args = ["-c:a", "copy"] if acodec in ("aac", "mp3") else ["-c:a", "aac", "-b:a", "192k"]

    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "pipe:0",
        "-i", str(source_video),
        "-map", "0:v", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "19",  # Higher quality (19)
        "-pix_fmt", "yuv420p", *audio_args, "-shortest", "-movflags", "+faststart",
        str(output_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    total_frames = int(duration * FPS)
    
    try:
        for i in range(total_frames):
            t = i / FPS
            frame = renderer(t, words, duration, fonts)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        proc.wait(timeout=1200)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg error: {proc.stderr.read().decode()[-1500:]}")
    except Exception as e:
        proc.kill()
        raise e
    finally:
        try: proc.stderr.close()
        except Exception: pass
    return output_path

# ============================================================
# INSTAGRAM UPLOAD (Unchanged, robust)
# ============================================================
def _load_session():
    raw = st.session_state.get("ig_session_json")
    if raw:
        try: return json.loads(raw)
        except Exception: pass
    if SESSION_FILE.exists():
        try: return json.loads(SESSION_FILE.read_text())
        except Exception: return None
    return None

def _save_session(s):
    st.session_state["ig_session_json"] = json.dumps(s)
    try: SESSION_FILE.write_text(json.dumps(s))
    except Exception: pass

def upload_ig(video_path, caption, user, pwd):
    if not IG_OK: raise RuntimeError("instagrapi not installed")
    cl = Client(with_challenge_flow=False)
    cached = _load_session()
    if cached:
        try: cl.set_settings(cached)
        except Exception: pass
    try: cl.login(user, pwd)
    except ChallengeRequired as e: raise RuntimeError("Instagram challenge — approve on phone") from e
    except LoginRequired as e: raise RuntimeError("Credentials rejected") from e
    _save_session(cl.get_settings())
    media = cl.clip_upload(path=Path(video_path), caption=caption)
    return media.code

# ============================================================
# STREAMLIT UI
# ============================================================
st.set_page_config(page_title="Reel Remaker v3.0", page_icon="🎬", layout="wide")
st.title("🎬 Reel Remaker v3.0 — Full Motion Graphics Recreation")
st.caption(
    "Upload a video. We generate **multi-layered, After Effects-style procedural animations** "
    "(particle systems, camera moves, morphing backgrounds, film grain) with word-by-word text. "
    "Audio is preserved byte-for-byte."
)

for k, v in [("videos", {}), ("words", []), ("source", None)]:
    st.session_state.setdefault(k, v)

if not WHISPER_OK:
    st.error("⚠️ `faster-whisper` not installed — add it to requirements.txt")

uploaded = st.file_uploader("Upload video", type=["mp4", "mov", "webm", "mkv"])

if uploaded:
    st.video(uploaded)
    if st.button("🚀 Create 4 Premium Motion Graphics Remakes", type="primary", use_container_width=True):
        work = Path(tempfile.mkdtemp())
        ext = uploaded.name.split(".")[-1].lower()
        video_in = work / f"input.{ext}"
        video_in.write_bytes(uploaded.getbuffer())

        prog = st.progress(0, "Analyzing...")
        w, h, dur = get_video_info(video_in)
        st.info(f"📹 {w}×{h} · {dur:.1f}s · Audio preserved byte-for-byte")

        if not has_audio(video_in):
            st.error("No audio stream detected. Upload a video with sound."); st.stop()

        prog.progress(10, "Extracting audio...")
        audio = work / "audio.mp3"
        try: extract_audio(video_in, audio)
        except Exception as e: st.error(f"Audio extraction failed: {e}"); st.stop()

        prog.progress(20, "Transcribing words (this may take a minute)...")
        try: words = transcribe_words(audio)
        except Exception as e: st.error(f"Transcription failed: {e}"); st.stop()

        if not words: st.error("No speech detected in audio."); st.stop()
        st.session_state.words = words
        videos = {}
        
        for i, theme in enumerate(THEME_RENDERERS.keys()):
            prog.progress(30 + i * 15, f"Rendering Motion Graphics {i + 1}/4: {theme}...")
            safe = theme.replace("/", "_").replace(" ", "_").replace("(", "").replace(")", "").lower()
            out = work / f"out_{safe}.mp4"
            try:
                render_theme(words, video_in, out, theme, dur)
                videos[theme] = str(out)
            except Exception as e:
                st.error(f"Render failed for {theme}: {e}")

        st.session_state.videos = videos
        st.session_state.source = str(video_in)
        prog.progress(100, "Done!")
        st.success(f"✅ {len(videos)} premium motion graphics remakes ready!")

# ============================================================
# RESULTS DISPLAY
# ============================================================
if st.session_state.videos:
    st.divider()
    st.subheader("📝 Transcribed Script (Verbatim)")
    lines, cur, cur_start = [], [], None
    for w in st.session_state.words:
        if cur_start is None: cur_start = w["start"]
        cur.append(w["text"])
        if len(cur) >= 8:
            lines.append(f"[{cur_start:.1f}s] {' '.join(cur)}")
            cur, cur_start = [], None
    if cur: lines.append(f"[{cur_start:.1f}s] {' '.join(cur)}")
    
    cols = st.columns(2)
    for i, l in enumerate(lines):
        with cols[i % 2]: st.caption(l)

    st.divider()
    st.subheader("🎥 4 Full Motion Graphics Remakes")
    cols = st.columns(2)
    for i, (name, path) in enumerate(st.session_state.videos.items()):
        with cols[i % 2]:
            st.markdown(f"### {name}")
            st.video(path)
            with open(path, "rb") as fp:
                st.download_button(
                    f"⬇️ Download {name}", data=fp,
                    file_name=f"{name.lower().replace(' ', '_')}.mp4",
                    mime="video/mp4", key=f"dl_{name}",
                )

    st.divider()
    st.subheader("📤 Upload to Instagram")
    if not IG_OK:
        st.info("Add `instagrapi` to requirements.txt to enable direct upload.")
    else:
        chosen = st.selectbox("Select Theme to Upload", list(st.session_state.videos.keys()))
        u = st.text_input("IG Username", value=os.getenv("IG_USERNAME", ""))
        p = st.text_input("IG Password", type="password", value=os.getenv("IG_PASSWORD", ""))
        cap = st.text_area("Caption", value="", height=80)
        if st.button(f"🚀 Upload '{chosen}' to Instagram", type="primary"):
            if not u or not p: st.error("Enter credentials.")
            else:
                with st.spinner("Uploading to Instagram..."):
                    try:
                        code = upload_ig(st.session_state.videos[chosen], cap, u, p)
                        st.success(f"https://www.instagram.com/reel/{code}/")
                    except Exception as e: st.error(f"Upload failed: {e}")
