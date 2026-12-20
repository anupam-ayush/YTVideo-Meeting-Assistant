# app.py
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

from utils.audio_processor import (
    DOWNLOAD_DIR,
    download_youtube_audio,
    convert_to_wav,
    chunk_audio,
    cleanup_files,
)
from utils.exporter import build_text_report, build_pdf_report, safe_filename
from core.transcriber import transcribe_all
from core.summariser import summarise, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, load_rag_chain, ask_question
from core.vector_store import list_saved_collections
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

icon_path = BASE_DIR / "assets" / "chat_display_24dp_E3E3E3_FILL0_wght400_GRAD0_opsz24.png"



MAX_TURNS = 5  # Last 5 exchanges (10 messages)

MIME_MAP = {
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".webm": "audio/webm",
    ".opus": "audio/ogg",
    ".wav": "audio/wav",
}

st.set_page_config(
    page_title="AI Meeting & Video Assistant",
    page_icon=str(icon_path),
    layout="wide",
)

# --- Session State Defaults ---
defaults = {
    "mode": "new",
    "result": None,
    "rag_chain": None,
    "active_title": None,
    "chat_history": [],
    "standalone_audio_path": None,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


def save_uploaded_file(uploaded_file) -> str:
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    dest = os.path.join(DOWNLOAD_DIR, uploaded_file.name)
    with open(dest, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest


def run_pipeline_with_progress(
    source_type: str,
    youtube_url: str,
    uploaded_file,
    language: str,
    translate: bool,
):
    progress_bar = st.progress(0, text="Starting pipeline...")
    status = st.status("Processing meeting...", expanded=True)

    original_audio_path = None
    converted_wav = None
    chunks = []

    try:
        # Stage 1: Acquire Audio (0% -> 15%)
        if source_type == "YouTube URL":
            status.write("Downloading original YouTube audio...")
            progress_bar.progress(8, text="Stage 1/7: Downloading YouTube audio...")
            original_audio_path = download_youtube_audio(youtube_url.strip())
            raw_input_path = original_audio_path
        else:
            status.write("Saving uploaded file...")
            progress_bar.progress(8, text="Stage 1/7: Saving uploaded file...")
            raw_input_path = save_uploaded_file(uploaded_file)

        # Stage 2: Convert & Chunk (15% -> 25%)
        status.write("Converting to 16kHz mono WAV and splitting into chunks...")
        progress_bar.progress(18, text="Stage 2/7: Converting & chunking audio...")
        converted_wav = convert_to_wav(raw_input_path)
        chunks = chunk_audio(converted_wav)
        status.write(f"Audio ready — {len(chunks)} chunk(s) created.")
        progress_bar.progress(25, text="Stage 3/7: Starting transcription...")

        # Stage 3: Transcribe (25% -> 60%)
        def on_chunk_progress(current: int, total: int):
            pct = 25 + int(((current - 1) / max(total, 1)) * 35)
            progress_bar.progress(
                pct,
                text=f"Stage 3/7: Transcribing chunk {current}/{total}...",
            )

        status.write(f"Transcribing audio ({language})...")
        transcript = transcribe_all(
            chunks,
            language=language,
            translate=translate,
            on_progress=on_chunk_progress,
        )
        if not transcript.strip():
            raise RuntimeError("Transcription returned empty text. Check the audio source.")
        progress_bar.progress(60, text="Stage 3/7: Transcription complete.")

        # Stage 4: Title (60% -> 68%)
        status.write("Generating meeting title...")
        progress_bar.progress(65, text="Stage 4/7: Generating title...")
        title = generate_title(transcript).strip().strip('"')

        # Stage 5: Summary (68% -> 78%)
        status.write("Generating summary...")
        progress_bar.progress(75, text="Stage 5/7: Summarising transcript...")
        summary = summarise(transcript)

        # Stage 6: Extractions (78% -> 90%)
        status.write("Extracting action items, key decisions, and open questions...")
        progress_bar.progress(83, text="Stage 6/7: Extracting action items...")
        action_items = extract_action_items(transcript)
        progress_bar.progress(87, text="Stage 6/7: Extracting decisions & questions...")
        key_decisions = extract_key_decisions(transcript)
        open_questions = extract_questions(transcript)

        # Stage 7: Vector Store & RAG (90% -> 100%)
        status.write("Indexing transcript into ChromaDB for Q&A...")
        progress_bar.progress(94, text="Stage 7/7: Building RAG index...")
        rag_chain = build_rag_chain(transcript, title, summary)

        progress_bar.progress(100, text="Done!")
        status.update(label="Meeting processed successfully!", state="complete", expanded=False)

        result = {
            "title": title,
            "transcript": transcript,
            "summary": summary,
            "action_items": action_items,
            "key_decisions": key_decisions,
            "open_questions": open_questions,
            "original_audio_path": original_audio_path,  # Kept only for YouTube download
        }

        st.session_state.mode = "new"
        st.session_state.result = result
        st.session_state.rag_chain = rag_chain
        st.session_state.active_title = title
        st.session_state.chat_history = []
        st.session_state.standalone_audio_path = None

    except Exception as e:
        status.update(label="Processing failed", state="error", expanded=True)
        st.error(f"Error: {e}")

    finally:
        # Delete temporary chunks & 16kHz converted WAV; preserve original YouTube audio
        to_delete = list(chunks)
        if converted_wav:
            to_delete.append(converted_wav)
        cleanup_files(to_delete)


def render_chat_interface():
    st.subheader(f"Chat: {st.session_state.active_title}")

    col_info, col_btn = st.columns([5, 1])
    with col_info:
        st.caption("Answers are grounded in the meeting transcript via ChromaDB RAG.")
    with col_btn:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    
    chat_box = st.container()
    
    # Render existing conversation
    with chat_box:
        for msg in st.session_state.chat_history:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            with st.chat_message(role):
                st.markdown(msg.content)

    # Chat input
    question = st.chat_input("Ask a question about this meeting...")
    if question:
        with chat_box:
            with st.chat_message("user"):
                st.markdown(question)

            recent_history = st.session_state.chat_history[-(MAX_TURNS * 2):]
            with st.chat_message("assistant"):
                with st.spinner("Searching transcript..."):
                    answer = ask_question(
                        st.session_state.rag_chain,
                        question,
                        chat_history=recent_history,
                    )
                    st.markdown(answer)

        st.session_state.chat_history.append(HumanMessage(content=question))
        st.session_state.chat_history.append(AIMessage(content=answer))


# ===================== SIDEBAR =====================
with st.sidebar:
    st.title("Assistant Options")
    nav = st.radio(
        "Workspace",
        ["Process New Video / Audio", "Chat With Saved Meeting"],
        index=0,
    )

    st.divider()

    if nav == "Process New Video / Audio":
        source_type = st.radio("Input Source", ["YouTube URL", "Upload File"], horizontal=True)

        youtube_url = ""
        uploaded_file = None

        if source_type == "YouTube URL":
            youtube_url = st.text_input(
                "YouTube URL",
                placeholder="https://youtu.be/...",
            )
        else:
            uploaded_file = st.file_uploader(
                "Upload Audio / Video",
                type=["mp3", "wav", "m4a", "mp4", "mkv", "webm", "ogg"],
            )

        language = st.selectbox(
            "Audio Language",
            options=["english", "hinglish"],
            format_func=lambda x: "English (Local Whisper)" if x == "english" else "Hinglish (Sarvam AI)",
        )

        # Default Translate ON for Hinglish so output matches English prompts
        translate = st.checkbox(
            "Translate to English",
            value=(language == "hinglish"),
        )

        process_clicked = st.button("Process and Analyze", type="primary", use_container_width=True)

        audio_only_clicked = False
        if source_type == "YouTube URL":
            audio_only_clicked = st.button(
                "⬇ Download Original Audio of Video",
                use_container_width=True,
                help="Downloads the original YouTube audio track without running transcription.",
            )

    else:
        saved_collections = list_saved_collections()
        if not saved_collections:
            st.info("No saved meetings found in vector_db yet.")
        else:
            selected_col = st.selectbox("Saved Meetings (newest first)", saved_collections)
            if st.button("Load Meeting for Chat", type="primary", use_container_width=True):
                with st.spinner(f"Loading '{selected_col}'..."):
                    try:
                        st.session_state.rag_chain = load_rag_chain(selected_col)
                        st.session_state.mode = "saved"
                        st.session_state.result = None
                        st.session_state.active_title = selected_col
                        st.session_state.chat_history = []
                        st.session_state.standalone_audio_path = None
                        st.success("Loaded!")
                    except Exception as e:
                        st.error(f"Could not load meeting: {e}")


# ===================== MAIN CONTENT =====================
st.header("AI Video & Meeting Assistant")

# Handle sidebar actions
if nav == "Process New Video / Audio":
    if process_clicked:
        if source_type == "YouTube URL" and not youtube_url.strip():
            st.warning("Please enter a valid YouTube URL.")
        elif source_type == "Upload File" and uploaded_file is None:
            st.warning("Please upload an audio or video file.")
        else:
            run_pipeline_with_progress(source_type, youtube_url, uploaded_file, language, translate)

    if audio_only_clicked:
        if not youtube_url.strip():
            st.warning("Please enter a YouTube URL first.")
        else:
            with st.spinner("Downloading original YouTube audio..."):
                try:
                    st.session_state.standalone_audio_path = download_youtube_audio(youtube_url.strip())
                    st.success("Original YouTube audio ready below!")
                except Exception as e:
                    st.error(f"Download failed: {e}")

# Standalone YouTube audio download box (if used)
if st.session_state.standalone_audio_path and os.path.exists(st.session_state.standalone_audio_path):
    apath = st.session_state.standalone_audio_path
    ext = os.path.splitext(apath)[1].lower()
    with open(apath, "rb") as f:
        audio_bytes = f.read()

    st.subheader("Downloaded Original YouTube Audio")
    st.audio(audio_bytes, format=MIME_MAP.get(ext, "audio/mp4"))
    st.download_button(
        label=f"⬇ Save Original Audio ({ext})",
        data=audio_bytes,
        file_name=os.path.basename(apath),
        mime=MIME_MAP.get(ext, "application/octet-stream"),
    )
    st.divider()

# Full Meeting Dashboard (Mode: new)
if st.session_state.result:
    res = st.session_state.result
    st.subheader(res["title"])

    # --- Export & Download Bar (All text except chats + Original YouTube Audio) ---
    txt_bytes = build_text_report(res).encode("utf-8")
    pdf_bytes = build_pdf_report(res)

    has_yt_audio = (
        res.get("original_audio_path")
        and os.path.exists(res["original_audio_path"])
    )

    cols = st.columns(3 if has_yt_audio else 2)

    with cols[0]:
        st.download_button(
            label="Export Report (.txt)",
            data=txt_bytes,
            file_name=safe_filename(res["title"], "txt"),
            mime="text/plain",
            use_container_width=True,
        )

    with cols[1]:
        st.download_button(
            label="Export Report (.pdf)",
            data=pdf_bytes,
            file_name=safe_filename(res["title"], "pdf"),
            mime="application/pdf",
            use_container_width=True,
        )

    if has_yt_audio:
        apath = res["original_audio_path"]
        ext = os.path.splitext(apath)[1].lower()
        with open(apath, "rb") as f:
            yt_audio_bytes = f.read()

        with cols[2]:
            st.download_button(
                label=f"Download Original Audio ({ext})",
                data=yt_audio_bytes,
                file_name=safe_filename(res["title"], ext),
                mime=MIME_MAP.get(ext, "application/octet-stream"),
                use_container_width=True,
            )

        with st.expander("🎧 Listen to Original YouTube Audio"):
            st.audio(yt_audio_bytes, format=MIME_MAP.get(ext, "audio/mp4"))

    st.divider()

    # --- Results & Chat Tabs ---
    tab_summary, tab_insights, tab_transcript, tab_chat = st.tabs(
        ["Summary", "Action Items & Decisions", "Full Transcript", "Chat With Meeting"]
    )

    with tab_summary:
        st.markdown(res["summary"])

    with tab_insights:
        st.markdown("### Action Items")
        st.markdown(res["action_items"])
        st.divider()
        st.markdown("### Key Decisions")
        st.markdown(res["key_decisions"])
        st.divider()
        st.markdown("### Open Questions")
        st.markdown(res["open_questions"])

    with tab_transcript:
        st.text_area(
            "Transcript",
            value=res["transcript"],
            height=420,
            label_visibility="collapsed",
        )

    with tab_chat:
        render_chat_interface()

# Saved Meeting Chat-Only View (Mode: saved)
elif st.session_state.mode == "saved" and st.session_state.rag_chain:
    render_chat_interface()

# Empty Welcome State
else:
    st.info(
        "Paste a YouTube link or upload an audio/video file in the sidebar to transcribe, "
        "summarise, extract action items, export reports, and chat with the meeting or "
        "switch to **Chat With Saved Meeting** to revisit a previous session."
    )
# app.py
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

from utils.audio_processor import (
    DOWNLOAD_DIR,
    download_youtube_audio,
    convert_to_wav,
    chunk_audio,
    cleanup_files,
)
from utils.exporter import build_text_report, build_pdf_report, safe_filename
from core.transcriber import transcribe_all
from core.summariser import summarise, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, load_rag_chain, ask_question
from core.vector_store import list_saved_collections
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

icon_path = BASE_DIR / "assets" / "chat_display_24dp_E3E3E3_FILL0_wght400_GRAD0_opsz24.png"



MAX_TURNS = 5  # Last 5 exchanges (10 messages)

MIME_MAP = {
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".webm": "audio/webm",
    ".opus": "audio/ogg",
    ".wav": "audio/wav",
}

st.set_page_config(
    page_title="AI Meeting & Video Assistant",
    page_icon=str(icon_path),
    layout="wide",
)

# --- Session State Defaults ---
defaults = {
    "mode": "new",
    "result": None,
    "rag_chain": None,
    "active_title": None,
    "chat_history": [],
    "standalone_audio_path": None,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


def save_uploaded_file(uploaded_file) -> str:
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    dest = os.path.join(DOWNLOAD_DIR, uploaded_file.name)
    with open(dest, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest


def run_pipeline_with_progress(
    source_type: str,
    youtube_url: str,
    uploaded_file,
    language: str,
    translate: bool,
):
    progress_bar = st.progress(0, text="Starting pipeline...")
    status = st.status("Processing meeting...", expanded=True)

    original_audio_path = None
    converted_wav = None
    chunks = []

    try:
        # Stage 1: Acquire Audio (0% -> 15%)
        if source_type == "YouTube URL":
            status.write("Downloading original YouTube audio...")
            progress_bar.progress(8, text="Stage 1/7: Downloading YouTube audio...")
            original_audio_path = download_youtube_audio(youtube_url.strip())
            raw_input_path = original_audio_path
        else:
            status.write("Saving uploaded file...")
            progress_bar.progress(8, text="Stage 1/7: Saving uploaded file...")
            raw_input_path = save_uploaded_file(uploaded_file)

        # Stage 2: Convert & Chunk (15% -> 25%)
        status.write("Converting to 16kHz mono WAV and splitting into chunks...")
        progress_bar.progress(18, text="Stage 2/7: Converting & chunking audio...")
        converted_wav = convert_to_wav(raw_input_path)
        chunks = chunk_audio(converted_wav)
        status.write(f"Audio ready — {len(chunks)} chunk(s) created.")
        progress_bar.progress(25, text="Stage 3/7: Starting transcription...")

        # Stage 3: Transcribe (25% -> 60%)
        def on_chunk_progress(current: int, total: int):
            pct = 25 + int(((current - 1) / max(total, 1)) * 35)
            progress_bar.progress(
                pct,
                text=f"Stage 3/7: Transcribing chunk {current}/{total}...",
            )

        status.write(f"Transcribing audio ({language})...")
        transcript = transcribe_all(
            chunks,
            language=language,
            translate=translate,
            on_progress=on_chunk_progress,
        )
        if not transcript.strip():
            raise RuntimeError("Transcription returned empty text. Check the audio source.")
        progress_bar.progress(60, text="Stage 3/7: Transcription complete.")

        # Stage 4: Title (60% -> 68%)
        status.write("Generating meeting title...")
        progress_bar.progress(65, text="Stage 4/7: Generating title...")
        title = generate_title(transcript).strip().strip('"')

        # Stage 5: Summary (68% -> 78%)
        status.write("Generating summary...")
        progress_bar.progress(75, text="Stage 5/7: Summarising transcript...")
        summary = summarise(transcript)

        # Stage 6: Extractions (78% -> 90%)
        status.write("Extracting action items, key decisions, and open questions...")
        progress_bar.progress(83, text="Stage 6/7: Extracting action items...")
        action_items = extract_action_items(transcript)
        progress_bar.progress(87, text="Stage 6/7: Extracting decisions & questions...")
        key_decisions = extract_key_decisions(transcript)
        open_questions = extract_questions(transcript)

        # Stage 7: Vector Store & RAG (90% -> 100%)
        status.write("Indexing transcript into ChromaDB for Q&A...")
        progress_bar.progress(94, text="Stage 7/7: Building RAG index...")
        rag_chain = build_rag_chain(transcript, title, summary)

        progress_bar.progress(100, text="Done!")
        status.update(label="Meeting processed successfully!", state="complete", expanded=False)

        result = {
            "title": title,
            "transcript": transcript,
            "summary": summary,
            "action_items": action_items,
            "key_decisions": key_decisions,
            "open_questions": open_questions,
            "original_audio_path": original_audio_path,  # Kept only for YouTube download
        }

        st.session_state.mode = "new"
        st.session_state.result = result
        st.session_state.rag_chain = rag_chain
        st.session_state.active_title = title
        st.session_state.chat_history = []
        st.session_state.standalone_audio_path = None

    except Exception as e:
        status.update(label="Processing failed", state="error", expanded=True)
        st.error(f"Error: {e}")

    finally:
        # Delete temporary chunks & 16kHz converted WAV; preserve original YouTube audio
        to_delete = list(chunks)
        if converted_wav:
            to_delete.append(converted_wav)
        cleanup_files(to_delete)


def render_chat_interface():
    st.subheader(f"Chat: {st.session_state.active_title}")

    col_info, col_btn = st.columns([5, 1])
    with col_info:
        st.caption("Answers are grounded in the meeting transcript via ChromaDB RAG.")
    with col_btn:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    
    chat_box = st.container()
    
    # Render existing conversation
    with chat_box:
        for msg in st.session_state.chat_history:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            with st.chat_message(role):
                st.markdown(msg.content)

    # Chat input
    question = st.chat_input("Ask a question about this meeting...")
    if question:
        with chat_box:
            with st.chat_message("user"):
                st.markdown(question)

            recent_history = st.session_state.chat_history[-(MAX_TURNS * 2):]
            with st.chat_message("assistant"):
                with st.spinner("Searching transcript..."):
                    answer = ask_question(
                        st.session_state.rag_chain,
                        question,
                        chat_history=recent_history,
                    )
                    st.markdown(answer)

        st.session_state.chat_history.append(HumanMessage(content=question))
        st.session_state.chat_history.append(AIMessage(content=answer))


# ===================== SIDEBAR =====================
with st.sidebar:
    st.title("Assistant Options")
    nav = st.radio(
        "Workspace",
        ["Process New Video / Audio", "Chat With Saved Meeting"],
        index=0,
    )

    st.divider()

    if nav == "Process New Video / Audio":
        source_type = st.radio("Input Source", ["YouTube URL", "Upload File"], horizontal=True)

        youtube_url = ""
        uploaded_file = None

        if source_type == "YouTube URL":
            youtube_url = st.text_input(
                "YouTube URL",
                placeholder="https://youtu.be/...",
            )
        else:
            uploaded_file = st.file_uploader(
                "Upload Audio / Video",
                type=["mp3", "wav", "m4a", "mp4", "mkv", "webm", "ogg"],
            )

        language = st.selectbox(
            "Audio Language",
            options=["english", "hinglish"],
            format_func=lambda x: "English (Local Whisper)" if x == "english" else "Hinglish (Sarvam AI)",
        )

        # Default Translate ON for Hinglish so output matches English prompts
        translate = st.checkbox(
            "Translate to English",
            value=(language == "hinglish"),
        )

        process_clicked = st.button("Process and Analyze", type="primary", use_container_width=True)

        audio_only_clicked = False
        if source_type == "YouTube URL":
            audio_only_clicked = st.button(
                "⬇ Download Original Audio of Video",
                use_container_width=True,
                help="Downloads the original YouTube audio track without running transcription.",
            )

    else:
        saved_collections = list_saved_collections()
        if not saved_collections:
            st.info("No saved meetings found in vector_db yet.")
        else:
            selected_col = st.selectbox("Saved Meetings (newest first)", saved_collections)
            if st.button("Load Meeting for Chat", type="primary", use_container_width=True):
                with st.spinner(f"Loading '{selected_col}'..."):
                    try:
                        st.session_state.rag_chain = load_rag_chain(selected_col)
                        st.session_state.mode = "saved"
                        st.session_state.result = None
                        st.session_state.active_title = selected_col
                        st.session_state.chat_history = []
                        st.session_state.standalone_audio_path = None
                        st.success("Loaded!")
                    except Exception as e:
                        st.error(f"Could not load meeting: {e}")


# ===================== MAIN CONTENT =====================
st.header("AI Video & Meeting Assistant")

# Handle sidebar actions
if nav == "Process New Video / Audio":
    if process_clicked:
        if source_type == "YouTube URL" and not youtube_url.strip():
            st.warning("Please enter a valid YouTube URL.")
        elif source_type == "Upload File" and uploaded_file is None:
            st.warning("Please upload an audio or video file.")
        else:
            run_pipeline_with_progress(source_type, youtube_url, uploaded_file, language, translate)

    if audio_only_clicked:
        if not youtube_url.strip():
            st.warning("Please enter a YouTube URL first.")
        else:
            with st.spinner("Downloading original YouTube audio..."):
                try:
                    st.session_state.standalone_audio_path = download_youtube_audio(youtube_url.strip())
                    st.success("Original YouTube audio ready below!")
                except Exception as e:
                    st.error(f"Download failed: {e}")

# Standalone YouTube audio download box (if used)
if st.session_state.standalone_audio_path and os.path.exists(st.session_state.standalone_audio_path):
    apath = st.session_state.standalone_audio_path
    ext = os.path.splitext(apath)[1].lower()
    with open(apath, "rb") as f:
        audio_bytes = f.read()

    st.subheader("Downloaded Original YouTube Audio")
    st.audio(audio_bytes, format=MIME_MAP.get(ext, "audio/mp4"))
    st.download_button(
        label=f"⬇ Save Original Audio ({ext})",
        data=audio_bytes,
        file_name=os.path.basename(apath),
        mime=MIME_MAP.get(ext, "application/octet-stream"),
    )
    st.divider()

# Full Meeting Dashboard (Mode: new)
if st.session_state.result:
    res = st.session_state.result
    st.subheader(res["title"])

    # --- Export & Download Bar (All text except chats + Original YouTube Audio) ---
    txt_bytes = build_text_report(res).encode("utf-8")
    pdf_bytes = build_pdf_report(res)

    has_yt_audio = (
        res.get("original_audio_path")
        and os.path.exists(res["original_audio_path"])
    )

    cols = st.columns(3 if has_yt_audio else 2)

    with cols[0]:
        st.download_button(
            label="Export Report (.txt)",
            data=txt_bytes,
            file_name=safe_filename(res["title"], "txt"),
            mime="text/plain",
            use_container_width=True,
        )

    with cols[1]:
        st.download_button(
            label="Export Report (.pdf)",
            data=pdf_bytes,
            file_name=safe_filename(res["title"], "pdf"),
            mime="application/pdf",
            use_container_width=True,
        )

    if has_yt_audio:
        apath = res["original_audio_path"]
        ext = os.path.splitext(apath)[1].lower()
        with open(apath, "rb") as f:
            yt_audio_bytes = f.read()

        with cols[2]:
            st.download_button(
                label=f"Download Original Audio ({ext})",
                data=yt_audio_bytes,
                file_name=safe_filename(res["title"], ext),
                mime=MIME_MAP.get(ext, "application/octet-stream"),
                use_container_width=True,
            )

        with st.expander("🎧 Listen to Original YouTube Audio"):
            st.audio(yt_audio_bytes, format=MIME_MAP.get(ext, "audio/mp4"))

    st.divider()

    # --- Results & Chat Tabs ---
    tab_summary, tab_insights, tab_transcript, tab_chat = st.tabs(
        ["Summary", "Action Items & Decisions", "Full Transcript", "Chat With Meeting"]
    )

    with tab_summary:
        st.markdown(res["summary"])

    with tab_insights:
        st.markdown("### Action Items")
        st.markdown(res["action_items"])
        st.divider()
        st.markdown("### Key Decisions")
        st.markdown(res["key_decisions"])
        st.divider()
        st.markdown("### Open Questions")
        st.markdown(res["open_questions"])

    with tab_transcript:
        st.text_area(
            "Transcript",
            value=res["transcript"],
            height=420,
            label_visibility="collapsed",
        )

    with tab_chat:
        render_chat_interface()

# Saved Meeting Chat-Only View (Mode: saved)
elif st.session_state.mode == "saved" and st.session_state.rag_chain:
    render_chat_interface()

# Empty Welcome State
else:
    st.info(
        "Paste a YouTube link or upload an audio/video file in the sidebar to transcribe, "
        "summarise, extract action items, export reports, and chat with the meeting or "
        "switch to **Chat With Saved Meeting** to revisit a previous session."
    )