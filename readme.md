<!-- # ![Logo](assets/chat_display_24dp_E3E3E3_FILL0_wght400_GRAD0_opsz24.png) YTVideo-Meeting-Assistant -->
<h1 align="center">
  <img src="assets/chat_display_24dp_E3E3E3_FILL0_wght400_GRAD0_opsz24.png" />
  YTVideo-Meeting-Assistant
</h1>

<p align="center">
  AI-Powered Meeting Intelligence from YouTube Videos and Audio Recordings
</p>

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20UI-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-1C3C3C?logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-orange)

An end-to-end Generative AI application that transforms **YouTube videos** and **local audio/video recordings** into structured meeting intelligence—complete with multi-language transcription (English & Hinglish), map-reduce summarization, action-item extraction, PDF/TXT report exports, original YouTube audio downloads, and a persistent, history-aware **Retrieval-Augmented Generation (RAG)** chat interface.

Built with **LangChain (LCEL)**, **OpenAI Whisper**, **Sarvam AI (`saaras:v4`)**, **ChromaDB**, **Groq**, **Google AI Studio**, and **Streamlit**.

---


## 📑 Table of Contents


- [✨ Features](#-features)
- [🛠️ Tech Stack](#️-tech-stack)
- [🏗️ System Architecture](#️-system-architecture)
  - [How It Works](#how-it-works)
- [⚙️ Installation \& Setup](#️-installation--setup)
  - [1. Prerequisites](#1-prerequisites)
  - [2. Clone the Repository \& Create a Virtual Environment](#2-clone-the-repository--create-a-virtual-environment)
  - [3. Install Python Dependencies](#3-install-python-dependencies)
  - [4. Configure Environment Variables](#4-configure-environment-variables)
- [🚀 Usage](#-usage)
  - [Option A: Streamlit Web App (Recommended)](#option-a-streamlit-web-app-recommended)
  - [Option B: Command-Line Interface (CLI)](#option-b-command-line-interface-cli)
- [📸 Screenshots / Demo](#-screenshots--demo)
- [🧠 RAG Implementation Details](#-rag-implementation-details)
- [📁 Project Structure](#-project-structure)
- [🔮 Future Improvements](#-future-improvements)
- [⚠️ Limitations](#️-limitations)



## ✨ Features

- **Flexible Audio Acquisition:** Process any YouTube URL (`yt-dlp` + Deno JS runtime) or upload local audio/video files (`.mp3`, `.wav`, `.m4a`, `.mp4`, `.mkv`, `.webm`, `.ogg`).
- **Original YouTube Audio Download:** Download and play back the untouched original YouTube audio stream (`.m4a`/`.webm`)—either alongside full analysis or via a standalone *Download Original Audio Only* button.
- **Dual-Engine Multi-Language Transcription:**
  - **English:** Local OpenAI Whisper (`small` by default) with automatic CUDA/CPU detection and sliding `initial_prompt` context stitching across chunks.
  - **Hinglish / Indian Languages:** Sarvam AI `saaras:v4` (`/speech-to-text`) supporting both `translate` (English output) and `codemix` (Hinglish output), with automatic 25-second FFmpeg stream-copy slicing.
- **Task-Based LLM Routing & Fallbacks:** Routes fast tasks (titles, map chunks, query rewriting) and heavy reasoning tasks (summaries, extraction, RAG Q&A) across **Groq** and **Google AI Studio** with automatic `.with_fallbacks()` resilience.
- **Structured Meeting Intelligence:**
  - Auto-generated concise meeting title
  - Map-reduce bulleted summary
  - Action items (task, owner, deadline), key decisions, and open questions
- **History-Aware Conversational RAG:** Ask follow-up questions grounded strictly in the transcript using `HumanMessage`/`AIMessage` memory and standalone query rewriting.
- **Multi-Meeting Persistence:** Every processed meeting is saved in its own timestamped ChromaDB collection, allowing you to revisit and chat with any previous meeting without re-transcribing.
- **One-Click Exports:** Export the title, summary, action items, key decisions, open questions, and full transcript (excluding chat history) to **`.txt`** and **`.pdf`** (`fpdf2`).
- **Live Progress Tracking:** Multi-stage Streamlit progress bar and status log covering download, conversion, chunk-by-chunk transcription, summarization, extraction, and vector indexing.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| **Frontend / UI** | Streamlit (`app.py`), Interactive CLI (`main.py`) |
| **LLM Orchestration** | LangChain Core (LCEL), `langchain-groq`, `langchain-google-genai`, `langchain-text-splitters` |
| **LLM Models** | Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`), Google AI Studio (`gemma-4-26b-a4b-it`) |
| **Speech-to-Text** | OpenAI Whisper (local PyTorch), Sarvam AI (`saaras:v4`) |
| **Vector Database & Embeddings** | ChromaDB (`langchain-chroma`), HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`) |
| **Audio & Media Processing** | `yt-dlp`, Deno (JS challenge solver), FFmpeg (16kHz mono WAV conversion & stream-copy chunking) |
| **Document Export** | `fpdf2` (Unicode PDF generation), Plain-Text (`.txt`) |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[YouTube URL / Local Audio-Video] --> B[utils/audio_processor.py<br/>yt-dlp + FFmpeg 16kHz Mono WAV + 10m Chunks]
    B --> C{Language Router<br/>core/transcriber.py}
    C -->|English| D[Local Whisper<br/>+ prev_context stitching]
    C -->|Hinglish| E[Sarvam AI saaras:v4<br/>25s FFmpeg slices]
    D --> F[Full Transcript]
    E --> F

    F --> G[core/summariser.py<br/>Title + Map-Reduce Summary]
    F --> H[core/extractor.py<br/>Action Items, Decisions, Questions]
    F --> I[core/vector_store.py<br/>Chunking + Overview Doc + ChromaDB]

    G --> J[utils/exporter.py<br/>PDF & TXT Report]
    H --> J
    F --> J

    I --> K[core/rag_engine.py<br/>History-Aware Query Rewriter + MMR Retriever]
    K --> L[Streamlit UI / CLI Chat<br/>HumanMessage & AIMessage Memory]
```

### How It Works
1. **Ingestion Pipeline:** Audio is extracted (`yt-dlp` or local upload), normalized to 16kHz mono WAV via FFmpeg, chunked, and transcribed via Whisper or Sarvam AI. The resulting transcript is summarized, parsed for action items/decisions/questions, and indexed into a persistent ChromaDB collection alongside an overview document.
2. **Query Pipeline:** User questions and recent chat history are passed to a fast LLM to rewrite ambiguous follow-ups into standalone queries. ChromaDB retrieves diverse, relevant chunks using MMR, and the primary LLM generates a grounded response.

---

## ⚙️ Installation & Setup

### 1. Prerequisites
- **Python 3.10+**
- **FFmpeg** installed and available on your system `PATH`
- **Deno** (required by `yt-dlp` to solve YouTube JS challenges)

On Windows (using `winget`):
```bash
winget install Gyan.FFmpeg
winget install DenoLand.Deno
```
*(Restart your terminal after installing FFmpeg/Deno so your `PATH` updates.)*

Verify FFmpeg installation:
```bash
ffmpeg -version
```

### 2. Clone the Repository & Create a Virtual Environment
```bash
git clone https://github.com/anupam-ayush/YTVideo-Meeting-Assistant.git
cd YTVideo-Meeting-Assistant
python -m venv gen_ai
```

Activate the virtual environment:
- **Windows (CMD/PowerShell):** `gen_ai\Scripts\activate`
- **macOS / Linux:** `source gen_ai/bin/activate`

### 3. Install Python Dependencies
```bash
pip install -r requirements.txt
pip install -U "yt-dlp[default]" streamlit fpdf2
```

### 4. Configure Environment Variables
Create a `.env` file in the project root:

```env
# Required for LLM model routing & fallbacks
GOOGLE_API_KEY=your_google_ai_studio_api_key
GROQ_API_KEY=your_groq_api_key

# Required only for Hinglish / Sarvam AI transcription
SARVAM_API_KEY=your_sarvam_api_key

# Optional overrides (defaults shown)
WHISPER_MODEL=small
SARVAM_STT_MODEL=saaras:v4
HF_TOKEN=your_huggingface_token_optional
```

---

## 🚀 Usage

### Option A: Streamlit Web App (Recommended)
```bash
streamlit run app.py
```
1. Select **Process New Video / Audio** in the sidebar.
2. Paste a **YouTube URL** or upload a local audio/video file.
3. Choose the audio language (**English** or **Hinglish**) and whether to translate to English.
4. Click **🚀 Process & Analyze** to run the full pipeline with live progress updates—or **⬇️ Download Original Audio Only** for a quick YouTube audio download.
5. Explore the summary, action items, key decisions, and transcript tabs, export `.txt` / `.pdf` reports, or switch to **Chat With Saved Meeting** in the sidebar to query any previously indexed meeting.

### Option B: Command-Line Interface (CLI)
```bash
python main.py
```
- Choose **`1`** to process a new YouTube URL or local file and enter the interactive Q&A loop.
- Choose **`2`** to select and chat with any previously saved meeting from `vector_db/`.

---

## 📸 Screenshots / Demo

| Processing & Progress Bar | Summary, Insights & Exports |
| :---: | :---: |
| ![Processing Progress](assets/clip_1.gif) | ![Summary & Exports](assets/clip_2.gif) |

| Interactive RAG Chat | Saved Meetings Selector |
| :---: | :---: |
| ![RAG Chat](assets/clip_3.gif) | ![Saved Meetings](assets/clip_4.gif) |

---

## 🧠 RAG Implementation Details

The Q&A pipeline (`core/vector_store.py` & `core/rag_engine.py`) is built to handle both granular lookups and high-level questions across long recordings:

1. **Chunking Strategy:** Transcripts are split using `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=150`) to preserve speaker context across boundaries.
2. **Overview Document Injection:** Alongside transcript chunks, an `overview` `Document` containing the generated **Meeting Title** and **Summary** is embedded into the same collection—enabling global questions (e.g., *"What was the main topic?"* or *"List all key points"*) even when reloading a saved meeting later.
3. **Embeddings & Persistent Collections:** Uses `sentence-transformers/all-MiniLM-L6-v2` (cached as a module singleton) stored locally in ChromaDB (`vector_db/`). Each meeting gets a unique, Chroma-valid collection name (`<sanitized_title>_<timestamp>`).
4. **MMR Retrieval:** Uses **Maximal Marginal Relevance** (`search_type="mmr"`, `k=8`, `fetch_k=20`, `lambda_mult=0.6`) to balance relevance with diversity across the full timeline of the video.
5. **Conversational Memory & Query Rewriting:** Chat turns are stored as native LangChain `HumanMessage` and `AIMessage` objects (sliding window of the last 5 exchanges / 10 messages). On follow-up turns, a fast LLM (`openai/gpt-oss-20b`) rewrites ambiguous follow-ups (e.g., *"Explain the second one"*) into standalone search queries before querying ChromaDB.

---

## 📁 Project Structure

```text
YTVideo-Meeting-Assistant/
├── app.py                     # Streamlit web UI (progress bar, exports, audio download, RAG chat)
├── main.py                    # CLI entry point (process new or chat with saved meetings)
├── requirements.txt           # Python dependencies
├── .env                       # API keys & model configuration (not committed)
├── core/
│   ├── llm.py                 # Task-based LLM router (Groq + Google AI Studio) with fallbacks
│   ├── transcriber.py         # Local Whisper + Sarvam AI saaras:v4 transcription router
│   ├── summariser.py          # Map-reduce LCEL summarization & title generation
│   ├── extractor.py           # Action items, key decisions, and open questions extraction
│   ├── vector_store.py        # ChromaDB persistence, MMR retriever, & collection management
│   └── rag_engine.py          # History-aware RAG chain with query rewriting
├── utils/
│   ├── audio_processor.py     # yt-dlp downloader, FFmpeg 16kHz converter, chunker, & cleanup
│   └── exporter.py            # Plain-text (.txt) and Unicode PDF (.pdf) report builder
├── audio_downloads/           # Temporary & downloaded audio storage (auto-created)
└── vector_db/                 # Persistent ChromaDB collections (auto-created)
```

---

## 🔮 Future Improvements

- **Single-Call Structured Extraction:** Consolidate action items, key decisions, and open questions into a single Pydantic `with_structured_output()` call to reduce API calls by 3x and add map-reduce support for 2+ hour transcripts.
- **Sarvam Batch API & Speaker Diarization:** Migrate long Hinglish recordings to Sarvam's async Batch API (`/speech-to-text/job/v1`) to support up to 2-hour files natively with speaker labels.
- **Timestamped Citations in RAG:** Store Whisper segment timestamps in ChromaDB metadata so RAG answers can cite exact `[MM:SS]` moments in the video.
- **Saved Meeting Metadata Store:** Persist full summaries and action items alongside ChromaDB collections (via SQLite/JSON) so reloaded meetings display their complete dashboard, not just chat.
- **Collection Management UI:** Add delete/rename controls for saved meetings in the Streamlit sidebar.

---

## ⚠️ Limitations

- **Sarvam Sync API 30-Second Limit:** The synchronous REST endpoint requires slicing audio into 25-second pieces, which increases latency on very long Hinglish recordings.
- **Local Whisper CPU Speed:** Without an NVIDIA CUDA GPU, local Whisper (`small`) runs on CPU and can take several minutes for hour-long meetings.
- **Free-Tier API Rate Limits:** Back-to-back summarization and extraction calls on very long transcripts may trigger RPM/TPM limits on free API tiers (mitigated by cross-provider fallbacks).
- **Local Disk Storage:** Downloaded original YouTube audio files remain in `audio_downloads/` for playback/download until manually cleared, and `vector_db/` grows locally as new meetings are indexed.

---