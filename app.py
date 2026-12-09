"""
Reel Rethemer — upload a video, AI rewrites captions, render 4 themed versions.
Video pixels and audio are preserved EXACTLY. Only captions + watermarks differ.
"""

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import requests
import streamlit as st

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

# ---------------------------------------------------------------------------
# Themes — differ ONLY in caption styling + watermark. No video filters.
# ---------------------------------------------------------------------------
THEMES = {
    "TECHNO": {
        "font": "DejaVu Sans Mono",
        "size": 72,
        "primary": "&H00D4F500",        # cyan (BGR)
        "secondary": "&H00D4F500",
        "outline": "&H00000000",
        "back": "&H99000000",           # 60% black box
        "bold": -1,
        "border_style": 3,               # opaque box behind text
        "border": 22,                    # box padding
        "shadow": 0,
        "alignment": 2,                  # bottom center
        "margin_v": 200,
        "fad": 120,
        "watermark_text": "// TECHNO",
        "wm_font": "DejaVu Sans Mono",
        "wm_size": 34,
        "wm_color": "&H00D4F500",
        "wm_alignment": 7,               # top-left
        "wm_margin": 40,
    },
    "RED/BLACK": {
        "font": "DejaVu Sans",
        "size": 92,
        "primary": "&H000000FF",        # red
        "secondary": "&H000000FF",
        "outline": "&H00FFFFFF",        # white outline
        "back": "&H80000000",           # 50% black shadow
        "bold": -1,
        "border_style": 1,               # outline + shadow
        "border": 5,
        "shadow": 3,
        "alignment": 2,
        "margin_v": 260,
        "fad": 0,
        "watermark_text": "● LIVE",
        "wm_font": "DejaVu Sans",
        "wm_size": 36,
        "wm_color": "&H000000FF",
        "wm_alignment": 9,               # top-right
        "wm_margin": 40,
    },
    "NORMAL": {
        "font": "DejaVu Sans",
        "size": 64,
        "primary": "&H00FFFFFF",        # white
        "secondary": "&H00FFFFFF",
        "outline": "&H00000000",
        "back": "&H80000000",
        "bold": 0,
        "border_style": 1,
        "border": 2,
        "shadow": 2,
        "alignment": 2,
        "margin_v": 160,
        "fad": 200,
        "watermark_text": "",           # no watermark
        "wm_font": "DejaVu Sans",
        "wm_size": 30,
        "wm_color": "&H00FFFFFF",
        "wm_alignment": 7,
        "wm_margin": 40,
    },
    "FUNKY AND VIBRANT": {
        "font": "DejaVu Sans",
        "size": 88,
        "primary": "&H00FFFFFF",
        "secondary": "&H00FFFFFF",
        "outline": "&H00000000",
        "back": "&H80000000",
        "bold": -1,
        "border_style": 1,
        "border": 4,
        "shadow": 3,
        "alignment": 8,                  # TOP center — very different position
        "margin_v": 240,
        "fad": 250,
        "watermark_text": "★ VIBES ★",
        "wm_font": "DejaVu Sans",
        "wm_size": 36,
        "wm_color": "&H0000D2FF",       # yellow
        "wm_alignment": 7,
        "wm_margin": 40,
    },
}

FUNKY_COLORS = ["&HD4F500&", "&H00D2FF&", "&HB469FF&", "&H008CFF&", "&H82F500&"]


# ---------------------------------------------------------------------------
# ASS helpers
# ---------------------------------------------------------------------------
def fmt_time(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def escape_text(s: str) -> str:
    return s.replace("{", "").replace("}", "").replace("\n", " ").replace("\r", "")


def scaled_theme(theme_key: str, video_h: int) -> dict:
    t = dict(THEMES[theme_key])
    scale = video_h / 1920
    t["size"] = max(28, int(t["size"] * scale))
    t["border"] = max(2, int(t["border"] * scale))
    t["shadow"] = max(1, int(t["shadow"] * scale))
    t["wm_size"] = max(16, int(t["wm_size"] * scale))
    return t


def build_ass(chunks: list, theme_key: str, play_res: tuple, duration: float) -> str:
    W, H = play_res
    th = scaled_theme(theme_key, H)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0
ScaledBorderAndShadow: yes
Collisions: Normal

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{th['font']},{th['size']},{th['primary']},{th['secondary']},{th['outline']},{th['back']},{th['bold']},0,0,0,100,100,0,0,{th['border_style']},{th['border']},{th['shadow']},{th['alignment']},60,60,{th['margin_v']},1
Style: Watermark,{th['wm_font']},{th['wm_size']},{th['wm_color']},{th['wm_color']},&H00000000,&H00000000,-1,0,0,0,100,100,2,0,1,0,0,{th['wm_alignment']},40,40,{th['wm_margin']},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events = []

    if th["watermark_text"]:
        events.append(
            f"Dialogue: 0,0:00:00.00,{fmt_time(duration)},Watermark,,0,0,0,,"
            f"{th['watermark_text']}"
        )

    for c in chunks:
        text = escape_text(c["text"])
        if not text:
            continue

        if theme_key == "FUNKY AND VIBRANT":
            parts = []
            for i, w in enumerate(text.split()):
                parts.append(f"{{\\c{FUNKY_COLORS[i % len(FUNKY_COLORS)]}}}{w}")
            text = " ".join(parts)

        fad = f"{{\\fad({th['fad']},{th['fad']})}}" if th["fad"] > 0 else ""

        events.append(
            f"Dialogue: 0,{fmt_time(c['start'])},{fmt_time(c['end'])},"
            f"Default,,0,0,0,,{fad}{text}"
        )

    return header + "\n".join(events)


# ---------------------------------------------------------------------------
# Video helpers
# ---------------------------------------------------------------------------
def get_video_info(path):
    try:
        out = subprocess.run(
            [FFMPEG, "-i", str(path)],
            capture_output=True, text=True, timeout=15,
        )
        err = out.stderr
        dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", err)
        dim_match = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", err)
        w, h = (int(dim_match.group(1)), int(dim_match.group(2))) if dim_match else (1080, 1920)
        if dur_match:
            hh, mm, ss = dur_match.groups()
            dur = int(hh) * 3600 + int(mm) * 60 + float(ss)
        else:
            dur = 30.0
        return w, h, dur
    except Exception:
        return 1080, 1920, 30.0


def extract_audio(video_path, audio_path):
    subprocess.run(
        [FFMPEG, "-y", "-i", str(video_path), "-vn",
         "-acodec", "libmp3lame", "-q:a", "4", str(audio_path)],
        check=True, capture_output=True, timeout=180,
    )


@st.cache_resource(show_spinner=False)
def load_whisper():
    return WhisperModel("base", device="cpu", compute_type="int8")


def transcribe(audio_path):
    model = load_whisper()
    segments, _ = model.transcribe(str(audio_path), language="en", vad_filter=True)
    out = []
    for s in segments:
        txt = s.text.strip()
        if txt:
            out.append({"text": txt, "start": float(s.start), "end": float(s.end)})
    return out


# ---------------------------------------------------------------------------
# AI rewrite
# ---------------------------------------------------------------------------
def ai_rewrite(sentences):
    if not sentences:
        return sentences

    prompt = (
        "Rewrite each sentence below to be punchier and Reel-optimized. "
        "Keep the exact same meaning and roughly the same length (within ±20% words). "
        "Preserve numbers, percentages, and dollar amounts exactly. "
        "Return ONLY a valid JSON array of strings, one per input sentence, in order. "
        "No markdown, no prose.\n\n"
        f"Input: {json.dumps(sentences)}"
    )
    try:
        r = requests.post(
            "https://text.pollinations.ai/openai",
            json={
                "model": "openai",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.6,
            },
            timeout=30,
        )
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"].strip()
        start, end = content.find("["), content.rfind("]")
        if start >= 0 and end > start:
            arr = json.loads(content[start:end + 1])
            if isinstance(arr, list) and len(arr) == len(sentences):
                return [str(x).strip() for x in arr]
    except Exception:
        pass
    return sentences


def rewrite_to_chunks(segments, rewritten):
    chunks = []
    for orig, new_text in zip(segments, rewritten):
        words = new_text.split()
        if not words:
            continue
        groups = [words] if len(words) <= 4 else [
            words[i:i + 4] for i in range(0, len(words), 4)
        ]
        total_chars = sum(len(" ".join(g)) for g in groups) or 1
        duration = orig["end"] - orig["start"]
        cur = orig["start"]
        for g in groups:
            text = " ".join(g)
            share = len(text) / total_chars
            chunks.append({"text": text, "start": cur, "end": cur + duration * share})
            cur += duration * share
    return chunks


# ---------------------------------------------------------------------------
# Render — video stream is STREAM-COPIED (never re-encoded with filters).
# Only the video track has subtitles baked in; audio is copied verbatim.
# ---------------------------------------------------------------------------
def render_theme(video_path, ass_path, output_path, theme_key):
    # CRITICAL: we only apply the subtitles filter. No hue, no eq, no curves.
    safe_path = str(ass_path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    vf = f"subtitles=filename='{safe_path}'"

    cmd = [
        FFMPEG, "-y",
        "-i", str(video_path),
        "-vf", vf,
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",              # ← audio is copied, not re-encoded
        "-movflags", "+faststart",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr[-1500:]}")
    return output_path


# ---------------------------------------------------------------------------
# Instagram upload
# ---------------------------------------------------------------------------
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
        raise RuntimeError("Instagram challenge required — approve on phone") from e
    except LoginRequired as e:
        raise RuntimeError("Instagram rejected the credentials") from e
    _save_session(cl.get_settings())
    media = cl.clip_upload(path=Path(video_path), caption=caption)
    return media.code


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Reel Rethemer", page_icon="🎬", layout="wide")
st.title("🎬 Reel Rethemer — AI Captions · 4 Themes")
st.caption(
    "Upload a video. AI rewrites captions. Get 4 themed versions. "
    "**Video pixels and audio are preserved exactly — only captions change.**"
)

for k, v in [("videos", {}), ("transcript", []), ("rewrites", []), ("source", None)]:
    st.session_state.setdefault(k, v)

if not WHISPER_OK:
    st.warning("⚠️ `faster-whisper` not installed. Add it to `requirements.txt`, or paste transcript below.")

uploaded = st.file_uploader("Upload video (mp4, mov, webm, mkv)", type=["mp4", "mov", "webm", "mkv"])

manual_text = ""
if not WHISPER_OK:
    manual_text = st.text_area("Paste your script (one sentence per line)", height=200)

if uploaded:
    st.video(uploaded)

    if st.button("🚀 Generate 4 Themed Videos", type="primary", use_container_width=True):
        work = Path(tempfile.mkdtemp())
        ext = uploaded.name.split(".")[-1].lower()
        video_in = work / f"input.{ext}"
        video_in.write_bytes(uploaded.getbuffer())

        prog = st.progress(0, "Analyzing video...")
        w, h, dur = get_video_info(video_in)
        st.info(f"📹 {w}×{h} · {dur:.1f}s · footages + audio will be preserved 100%")

        prog.progress(10, "Extracting audio...")
        audio = work / "audio.mp3"
        try:
            extract_audio(video_in, audio)
        except Exception as e:
            st.error(f"Audio extraction failed: {e}")
            st.stop()

        segments = []
        if WHISPER_OK:
            prog.progress(25, "Transcribing (first run downloads Whisper base ~75 MB)...")
            try:
                segments = transcribe(audio)
            except Exception as e:
                st.error(f"Transcription failed: {e}")
                st.stop()
        elif manual_text.strip():
            lines = [l.strip() for l in manual_text.strip().split("\n") if l.strip()]
            step = dur / max(len(lines), 1)
            segments = [
                {"text": l, "start": i * step, "end": (i + 1) * step}
                for i, l in enumerate(lines)
            ]

        if not segments:
            st.error("No transcript. Install faster-whisper or paste script.")
            st.stop()

        st.session_state.transcript = segments

        prog.progress(40, "AI rewriting captions...")
        originals = [s["text"] for s in segments]
        rewrites = ai_rewrite(originals)
        st.session_state.rewrites = rewrites
        chunks = rewrite_to_chunks(segments, rewrites)

        videos = {}
        theme_list = list(THEMES.keys())
        for i, theme_key in enumerate(theme_list):
            prog.progress(50 + int(i * 12), f"Rendering {i + 1}/4: {theme_key}...")
            ass_path = work / f"subs_{i}.ass"
            ass_path.write_text(
                build_ass(chunks, theme_key, play_res=(w, h), duration=dur),
                encoding="utf-8",
            )
            safe = theme_key.replace("/", "_").replace(" ", "_").lower()
            out = work / f"out_{safe}.mp4"
            try:
                render_theme(video_in, ass_path, out, theme_key)
                videos[theme_key] = str(out)
            except Exception as e:
                st.error(f"Render failed for '{theme_key}': {e}")

        st.session_state.videos = videos
        st.session_state.source = str(video_in)
        prog.progress(100, "Done!")
        st.success(f"✅ Generated {len(videos)} themed videos")

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
if st.session_state.videos:
    st.divider()
    st.subheader("📝 Rewrite Comparison")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Original (from Whisper)**")
        for s in st.session_state.transcript[:8]:
            st.caption(f"[{s['start']:.1f}s] {s['text']}")
    with col2:
        st.markdown("**AI Rewritten**")
        for r in st.session_state.rewrites[:8]:
            st.caption(r)

    st.divider()
    st.subheader("🎥 4 Themed Versions")
    cols = st.columns(2)
    for i, (name, path) in enumerate(st.session_state.videos.items()):
        with cols[i % 2]:
            st.markdown(f"### {name}")
            st.video(path)
            with open(path, "rb") as f:
                st.download_button(
                    f"⬇️ Download {name}",
                    data=f,
                    file_name=f"{name.lower().replace('/', '_').replace(' ', '_')}.mp4",
                    mime="video/mp4",
                    key=f"dl_{name}",
                )

    st.divider()
    st.subheader("📤 Upload to Instagram")
    if not IG_OK:
        st.info("Add `instagrapi` to `requirements.txt` to enable upload.")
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
