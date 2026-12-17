r"""
VoiceScribe — Custom Studio Web Application (`app.py`)
Run with:
    .\.venv\Scripts\streamlit.exe run app.py

Clean, non-generic single-canvas studio UI connecting directly to:
- `src/audio_utils.py`    : FFmpeg 16 kHz loading, Log-Mel Spectrogram & MFCC visualization
- `src/lid_classifier.py` : Custom 24-D spectral MFCC Random Forest classifier
- `src/asr_engine.py`     : Local Whisper Transformer inference & Language ID
- `src/subtitle_utils.py` : SubRip (.srt) and plain text (.txt) formatting & export
- `src/vad_mic.py`        : Live Microphone capture & Voice Activity Detection (VAD)
"""

import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import streamlit as st

from src.asr_engine import load_whisper_model, transcribe_audio
from src.audio_utils import (
    extract_log_mel_spectrogram,
    extract_mfcc_features,
    get_audio_stats,
    load_and_preprocess_audio,
    plot_audio_features,
)
from src.lid_classifier import predict_language_mfcc
from src.subtitle_utils import segments_to_srt, segments_to_txt
from src.vad_mic import apply_vad_filter, record_from_microphone

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"

st.set_page_config(
    page_title="VoiceScribe Studio — EN/FR ASR & Subtitles",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_custom_css() -> None:
    """Apply clean, simple studio styling distinct from the default Streamlit template."""
    st.markdown(
        """
        <style>
        /* Hide default Streamlit deploy/menu chrome & collapse unused sidebar gap */
        #MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; height: 0; }
        [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1220px;
        }

        /* Custom top studio banner */
        .vs-banner {
            background: linear-gradient(120deg, #0F172A 0%, #1E3A8A 65%, #2563EB 100%);
            color: #FFFFFF;
            padding: 1.15rem 1.5rem;
            border-radius: 14px;
            margin-bottom: 1.1rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
        }
        .vs-banner h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: -0.02em;
        }
        .vs-banner p {
            margin: 0.2rem 0 0 0;
            font-size: 0.92rem;
            color: #DBEAFE;
        }
        .vs-pill {
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.25);
            color: #FFFFFF;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            white-space: nowrap;
        }

        /* Clean card containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }

        /* Metric tiles */
        div[data-testid="stMetric"] {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.7rem 0.9rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.35rem !important;
            color: #0F172A;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_cached_whisper_model(model_size: str) -> Any:
    """Cache the loaded PyTorch Whisper model in memory across Streamlit reruns."""
    return load_whisper_model(model_size=model_size, device="cpu")


def render_top_controls() -> Dict[str, Any]:
    """Render compact horizontal Engine Controls instead of a generic sidebar."""
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1.3, 1.2, 1.1])
        with c1:
            model_size = st.selectbox(
                "Whisper Model",
                options=["tiny", "base", "small"],
                index=1,
                help="tiny (39M): fastest | base (74M): balanced | small (244M): highest accuracy",
            )
        with c2:
            lang_choice = st.selectbox(
                "Language",
                options=["Auto-Detect (EN / FR)", "Force English (en)", "Force French (fr)"],
                index=0,
            )
            if "English" in lang_choice:
                forced_language: Optional[str] = "en"
            elif "French" in lang_choice:
                forced_language = "fr"
            else:
                forced_language = None
        with c3:
            task_choice = st.selectbox(
                "Task Mode",
                options=["Transcribe (Original)", "Translate (FR -> EN)"],
                index=0,
            )
            task = "translate" if task_choice.startswith("Translate") else "transcribe"
        with c4:
            beam_size = st.slider("Beam Size", min_value=1, max_value=5, value=3, step=1)

        with st.expander("Advanced Decoding & VAD Settings", expanded=False):
            a1, a2, a3 = st.columns(3)
            with a1:
                temperature = st.slider("Sampling Temperature", 0.0, 1.0, 0.0, 0.2)
            with a2:
                vad_enabled = st.checkbox("Enable VAD Silence Filter (Live Mic)", value=True)
            with a3:
                vad_top_db = st.slider("VAD Threshold (top_db)", 15, 45, 28, 1)

    return {
        "model_size": model_size,
        "language": forced_language,
        "task": task,
        "beam_size": beam_size,
        "temperature": temperature,
        "vad_enabled": vad_enabled,
        "vad_top_db": float(vad_top_db),
    }


def resolve_input_audio() -> Optional[Path]:
    """Render clean audio source selector inside the left studio card."""
    input_source = st.radio(
        "Audio Source",
        options=["Upload File (.mp3 / .wav / .mp4)", "Demo Clip (Real EN / FR)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if input_source.startswith("Upload"):
        uploaded = st.file_uploader(
            "Drop an English or French audio/video file",
            type=["wav", "mp3", "mp4", "m4a", "flac", "ogg"],
        )
        if uploaded is None:
            return None

        temp_dir = Path(tempfile.gettempdir()) / "voicescribe_uploads"
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / uploaded.name
        temp_path.write_bytes(uploaded.getbuffer())
        st.audio(uploaded)
        return temp_path

    options_list = []
    real_en = PROJECT_ROOT / "data" / "real_raw" / "eng" / "rec.81.eng 81.wav"
    real_fr = PROJECT_ROOT / "data" / "real_raw" / "fr" / "rec.64.fr64.wav"
    if real_en.exists():
        options_list.append(("Real Test Clip — English (rec.81.eng 81.wav)", real_en))
    if real_fr.exists():
        options_list.append(("Real Test Clip — French (rec.64.fr64.wav)", real_fr))
    if (SAMPLES_DIR / "sample_en.wav").exists():
        options_list.append(("TTS Demo — English (sample_en.wav)", SAMPLES_DIR / "sample_en.wav"))
    if (SAMPLES_DIR / "sample_fr.wav").exists():
        options_list.append(("TTS Demo — French (sample_fr.wav)", SAMPLES_DIR / "sample_fr.wav"))

    if not options_list:
        st.warning("No demo samples found.")
        return None

    labels = [lbl for lbl, _ in options_list]
    sample_choice = st.selectbox("Select Demo Sample", options=labels)
    sample_path = dict(options_list)[sample_choice]
    st.audio(str(sample_path))
    return sample_path


def render_results_panel(data: Dict[str, Any], key_prefix: str = "mvp") -> None:
    """Render clean metric tiles, tabbed transcript/.srt/plots, and download actions."""
    asr = data["asr"]
    lid = asr["language_info"]
    mfcc_lid = predict_language_mfcc(data["waveform"])

    mfcc_val = (
        f"{mfcc_lid['predicted_lang'].upper()} ({mfcc_lid['confidence'] * 100:.1f}%)"
        if mfcc_lid is not None
        else "Not Trained"
    )
    whisper_val = f"{lid['predicted_lang'].upper()} ({lid['confidence'] * 100:.1f}%)"
    dur_val = f"{asr['audio_duration_sec']} s"
    rtf_val = f"{asr['inference_time_sec']}s ({asr['rtf']}x)"

    st.markdown(
        f"""
        <div style="display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:0.65rem; margin-bottom:0.85rem;">
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:0.65rem 0.85rem;">
                <div style="font-size:0.78rem; color:#64748B; font-weight:600;">Whisper ID</div>
                <div style="font-size:1.25rem; color:#0F172A; font-weight:700; margin-top:2px;">{whisper_val}</div>
            </div>
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:0.65rem 0.85rem;">
                <div style="font-size:0.78rem; color:#64748B; font-weight:600;">Custom MFCC Classifier</div>
                <div style="font-size:1.25rem; color:#0F172A; font-weight:700; margin-top:2px;">{mfcc_val}</div>
            </div>
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:0.65rem 0.85rem;">
                <div style="font-size:0.78rem; color:#64748B; font-weight:600;">Audio Duration</div>
                <div style="font-size:1.25rem; color:#0F172A; font-weight:700; margin-top:2px;">{dur_val}</div>
            </div>
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:0.65rem 0.85rem;">
                <div style="font-size:0.78rem; color:#64748B; font-weight:600;">CPU Inference (RTF)</div>
                <div style="font-size:1.25rem; color:#0F172A; font-weight:700; margin-top:2px;">{rtf_val}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if data.get("vad_stats") is not None:
        vs = data["vad_stats"]
        st.info(
            f"VAD Filter: kept **{vs['voiced_duration_sec']}s** of speech, "
            f"removed **{vs['silence_removed_sec']}s** silence ({vs['speech_ratio'] * 100:.1f}% speech)."
        )

    sub_t1, sub_t2, sub_t3 = st.tabs(["Transcript & .SRT", "Segments Table", "Acoustic Features"])

    with sub_t1:
        st.text_area(
            "Decoded Transcript",
            value=asr["text"],
            height=110,
            key=f"{key_prefix}_text_area",
        )
        st.markdown("**SubRip Subtitles (`.srt`)**")
        st.code(data["srt"], language="text")

    with sub_t2:
        st.dataframe(asr["segments"], width="stretch", hide_index=True)

    with sub_t3:
        fig = plot_audio_features(
            waveform=data["waveform"],
            log_mel=data["log_mel"],
            mfcc_matrix=data["mfcc_matrix"],
            title=f"Acoustic Features — {data['file_stem']}",
        )
        st.pyplot(fig)
        plt.close(fig)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "Download .SRT",
            data=data["srt"].encode("utf-8"),
            file_name=f"{data['file_stem']}.srt",
            mime="text/plain",
            type="primary",
            key=f"{key_prefix}_dl_srt",
            width="stretch",
        )
    with d2:
        st.download_button(
            "Download .TXT",
            data=data["txt_plain"].encode("utf-8"),
            file_name=f"{data['file_stem']}.txt",
            mime="text/plain",
            key=f"{key_prefix}_dl_txt",
            width="stretch",
        )
    with d3:
        st.download_button(
            "Timestamped .TXT",
            data=data["txt_timed"].encode("utf-8"),
            file_name=f"{data['file_stem']}_timestamped.txt",
            mime="text/plain",
            key=f"{key_prefix}_dl_timed",
            width="stretch",
        )


def render_file_studio_tab(settings: Dict[str, Any]) -> None:
    """Two-column clean layout for Media Upload / Demo Transcription."""
    left_col, right_col = st.columns([1.0, 1.45], gap="large")

    with left_col:
        with st.container(border=True):
            st.subheader("1. Audio Input")
            audio_path = resolve_input_audio()

            if audio_path is not None:
                if st.button(
                    f"Transcribe with Whisper ({settings['model_size'].upper()})",
                    type="primary",
                    width="stretch",
                ):
                    with st.spinner("Decoding speech locally on CPU..."):
                        waveform = load_and_preprocess_audio(audio_path)
                        audio_stats = get_audio_stats(waveform)
                        log_mel = extract_log_mel_spectrogram(waveform, pad_to_30s=False)
                        mfcc_matrix, mfcc_vec = extract_mfcc_features(waveform, n_mfcc=13)
                        model = get_cached_whisper_model(settings["model_size"])
                        result = transcribe_audio(
                            model=model,
                            waveform=waveform,
                            language=settings["language"],
                            beam_size=settings["beam_size"],
                            temperature=settings["temperature"],
                            task=settings["task"],
                        )

                    st.session_state["last_result"] = {
                        "file_stem": audio_path.stem,
                        "audio_stats": audio_stats,
                        "vad_stats": None,
                        "waveform": waveform,
                        "log_mel": log_mel,
                        "mfcc_matrix": mfcc_matrix,
                        "mfcc_vec": mfcc_vec,
                        "asr": result,
                        "srt": segments_to_srt(result["segments"]),
                        "txt_plain": segments_to_txt(result["segments"], include_timestamps=False),
                        "txt_timed": segments_to_txt(result["segments"], include_timestamps=True),
                    }

    with right_col:
        with st.container(border=True):
            st.subheader("2. Results & Subtitle Export")
            if "last_result" in st.session_state:
                render_results_panel(st.session_state["last_result"], key_prefix="mvp")
            else:
                st.info(
                    "Select an audio file or demo clip on the left and click **Transcribe**.\n\n"
                    "VoiceScribe will run **dual EN/FR detection** (Whisper + Custom MFCC Random Forest), "
                    "display acoustic features, and generate downloadable **`.srt`** and **`.txt`** files."
                )


def render_live_microphone_tab(settings: Dict[str, Any]) -> None:
    """Two-column clean layout for Live Microphone Capture & VAD Session."""
    if "live_segments" not in st.session_state:
        st.session_state["live_segments"] = []
    if "live_time_cursor" not in st.session_state:
        st.session_state["live_time_cursor"] = 0.0

    left_col, right_col = st.columns([1.0, 1.35], gap="large")

    with left_col:
        with st.container(border=True):
            st.subheader("1. Record Live Speech")
            rec_mode = st.radio(
                "Capture Method",
                options=["Browser Mic Recorder", "System Mic (Fixed Duration)"],
                horizontal=True,
                label_visibility="collapsed",
            )

            live_wav_path: Optional[Path] = None
            if rec_mode.startswith("Browser"):
                audio_bytes = st.audio_input("Record English or French speech")
                if audio_bytes is not None:
                    temp_dir = Path(tempfile.gettempdir()) / "voicescribe_live"
                    temp_dir.mkdir(parents=True, exist_ok=True)
                    live_wav_path = temp_dir / "browser_mic_recording.wav"
                    live_wav_path.write_bytes(audio_bytes.getvalue())
            else:
                rec_seconds = st.slider("Duration (seconds)", 3, 15, 5)
                if st.button(f"Record {rec_seconds}s from System Mic", type="primary", width="stretch"):
                    temp_dir = Path(tempfile.gettempdir()) / "voicescribe_live"
                    temp_dir.mkdir(parents=True, exist_ok=True)
                    live_wav_path = temp_dir / "system_mic_recording.wav"
                    with st.spinner(f"Recording for {rec_seconds}s..."):
                        record_from_microphone(duration_sec=float(rec_seconds), save_path=live_wav_path)
                    st.audio(str(live_wav_path))

            if live_wav_path is not None and st.button(
                f"Transcribe & Append ({settings['model_size'].upper()})",
                type="primary",
                width="stretch",
            ):
                raw_waveform = load_and_preprocess_audio(live_wav_path)
                vad_stats = None
                active_waveform = raw_waveform

                if settings["vad_enabled"]:
                    vad_stats = apply_vad_filter(raw_waveform, top_db=settings["vad_top_db"])
                    if vad_stats["is_silent"]:
                        st.warning("Silence detected by VAD gate — skipping Whisper to avoid hallucinations.")
                        return
                    active_waveform = vad_stats["cleaned_waveform"]

                with st.spinner("Transcribing live speech..."):
                    log_mel = extract_log_mel_spectrogram(active_waveform, pad_to_30s=False)
                    mfcc_matrix, mfcc_vec = extract_mfcc_features(active_waveform, n_mfcc=13)
                    model = get_cached_whisper_model(settings["model_size"])
                    result = transcribe_audio(
                        model=model,
                        waveform=active_waveform,
                        language=settings["language"],
                        beam_size=settings["beam_size"],
                        temperature=settings["temperature"],
                        task=settings["task"],
                    )

                cursor = float(st.session_state["live_time_cursor"])
                existing_count = len(st.session_state["live_segments"])
                for idx, seg in enumerate(result["segments"], start=existing_count + 1):
                    st.session_state["live_segments"].append(
                        {
                            "id": idx,
                            "start": round(cursor + seg["start"], 3),
                            "end": round(cursor + seg["end"], 3),
                            "lang": result["language"].upper(),
                            "text": seg["text"],
                        }
                    )
                st.session_state["live_time_cursor"] = round(cursor + result["audio_duration_sec"], 3)

                st.session_state["last_live_result"] = {
                    "file_stem": "live_recording",
                    "audio_stats": get_audio_stats(active_waveform),
                    "vad_stats": vad_stats,
                    "waveform": active_waveform,
                    "log_mel": log_mel,
                    "mfcc_matrix": mfcc_matrix,
                    "mfcc_vec": mfcc_vec,
                    "asr": result,
                    "srt": segments_to_srt(result["segments"]),
                    "txt_plain": segments_to_txt(result["segments"], include_timestamps=False),
                    "txt_timed": segments_to_txt(result["segments"], include_timestamps=True),
                }

    with right_col:
        with st.container(border=True):
            st.subheader("2. Live Transcript & Session Export")
            if "last_live_result" in st.session_state:
                render_results_panel(st.session_state["last_live_result"], key_prefix="live")
            else:
                st.info("Record an utterance on the left to test VAD silence filtering and live transcription.")

            if st.session_state["live_segments"]:
                st.divider()
                h_col, b_col = st.columns([3, 1])
                h_col.markdown("**Cumulative Session Log**")
                if b_col.button("Clear", width="stretch"):
                    st.session_state["live_segments"] = []
                    st.session_state["live_time_cursor"] = 0.0
                    st.session_state.pop("last_live_result", None)
                    st.rerun()

                st.dataframe(st.session_state["live_segments"], width="stretch", hide_index=True)
                session_srt = segments_to_srt(st.session_state["live_segments"])
                session_txt = segments_to_txt(st.session_state["live_segments"], include_timestamps=True)
                sc1, sc2 = st.columns(2)
                sc1.download_button(
                    "Export Full Session (.SRT)",
                    data=session_srt.encode("utf-8"),
                    file_name="voicescribe_live_session.srt",
                    mime="text/plain",
                    type="primary",
                    key="session_dl_srt",
                    width="stretch",
                )
                sc2.download_button(
                    "Export Full Session (.TXT)",
                    data=session_txt.encode("utf-8"),
                    file_name="voicescribe_live_session.txt",
                    mime="text/plain",
                    key="session_dl_txt",
                    width="stretch",
                )


def main() -> None:
    inject_custom_css()

    st.markdown(
        """
        <div class="vs-banner">
            <div>
                <h1>VoiceScribe Studio</h1>
                <p>Bilingual (English / French) Speech Recognition &amp; Timestamped Subtitles</p>
            </div>
            <div class="vs-pill">100% Local CPU • MFCC + Whisper</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    settings = render_top_controls()

    tab_file, tab_live = st.tabs(["Audio / Video File Studio", "Live Microphone (VAD)"])
    with tab_file:
        render_file_studio_tab(settings)
    with tab_live:
        render_live_microphone_tab(settings)


if __name__ == "__main__":
    main()
