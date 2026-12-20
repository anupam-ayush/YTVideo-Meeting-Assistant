import whisper
import os
import requests
import subprocess
import glob
import torch # to detect if cuda available and avoid warnings
from dotenv import load_dotenv
load_dotenv()

#using small whisper model
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

# Sarvam's sync STT-translate API rejects audio longer than 30s.
# We slice each chunk into 25s pieces (5s for safety margin) before sending.
SARVAM_PIECE_SECONDS = 25
#creating sarvam endpoints
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v4")

_model = None


def load_whisper_model():
    global _model

    #if model is not downloaded
    if _model is None:
        print(f"Loading Whisper {WHISPER_MODEL} model...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded successfully.")
    
    return _model

# using prev_context so Whisper maintains consistent spelling of 
# names, acronyms, and punctuation across chunk boundaries
def transcribe_chunk_whisper(chunk_path: str, prev_context: str = "", translate: bool = False) -> str:
    """
    Transcribing audio files into spoken language, or translate it to english.
    """
    
    model = load_whisper_model()
    task = "translate" if translate else "transcribe"

    result = model.transcribe(chunk_path, initial_prompt=prev_context or None, task=task, fp16=torch.cuda.is_available())
    return result['text'].strip()



# for sarvam audio processing
def _chunk_audio_for_sarvam(chunk_path: str, piece_seconds: int = SARVAM_PIECE_SECONDS) -> list[str]:
    
    """
    Split a WAV chunk into <=30s pieces using ffmpeg stream copy.
    """

    base_path, _ = os.path.splitext(chunk_path)
    pattern = f"{base_path}_sv_%03d.wav"

    # remove any stale slices from previous interrupted runs
    for old_file in glob.glob(glob.escape(base_path) + "_sv_*.wav"):#glob.glob(f"{base_path}_sv_*.wav"):
        os.remove(old_file)
    
    cmd = [
        "ffmpeg",
        "-y",
        "-i", chunk_path,
        "-f", "segment",
        "-segment_time", str(piece_seconds),
        "-c", "copy",
        pattern
    ]
    

    result = subprocess.run(
        cmd,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace"
    )

    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg slicing for Sarvam failed:\n{result.stderr}")

    return sorted(glob.glob(glob.escape(base_path) + "_sv_*.wav")) #glob.glob(f"{base_path}_sv_*.wav"))


def _send_to_sarvam(piece_path: str, mode: str = "translate") -> str:

    """
    Send one ≤30s WAV file to Sarvam and return the English transcript.
    """

    headers = {"api-subscription-key": SARVAM_API_KEY}

    with open(piece_path, "rb") as f:
        files = {"file": (os.path.basename(piece_path), f, "audio/wav")}
        data = {
            "model": SARVAM_MODEL,
            "mode": mode,   # "translate" -> English, "transcribe" -> original, "codemix" -> Hinglish
            "language_code": "unknown"  # Auto-detect language (or set e.g. "hi-IN")
        }

        response = requests.post(
            SARVAM_STT_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=120
        )

    if not response.ok:
        print(f"\nSarvam returned {response.status_code}: {response.text}\n")
        response.raise_for_status()

    return response.json().get("transcript", "").strip()



def transcribe_chunk_sarvam(chunk_path: str, mode: str = "translate") -> str:

    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set in environment / .env")
    
    pieces = _chunk_audio_for_sarvam(chunk_path)
    parts = []

    try:
        for i, piece_path in enumerate(pieces, start=1):
            print(f" -> Sarvam piece {i}/{len(pieces)}...")
            text = _send_to_sarvam(piece_path, mode = mode)

            if text:
                parts.append(text)
    finally:
        for piece_path in pieces:
            if os.path.exists(piece_path):
                os.remove(piece_path)

    return " ".join(parts)


def transcribe_chunk(chunk_path: str, language: str = "english", prev_context: str = "", translate: bool = False) -> str:
    """
    Route one chunk to Whisper or Sarvam based on language choice:
    - 'english'  -> Local Whisper
    - 'hinglish' -> Sarvam saaras:v4 (mode='translate' -> English output)
    """
    if language.lower() == "hinglish":
        mode = "translate" if translate else "codemix"
        return transcribe_chunk_sarvam(chunk_path, mode=mode)
    return transcribe_chunk_whisper(chunk_path, prev_context=prev_context, translate=translate)




def transcribe_all(chunks: list, language: str = "english", translate: bool = False, on_progress = None) -> str:

    transcript_parts = []
    prev_context = ""

    engine = f"Sarvam AI ({SARVAM_MODEL})" if language.lower() == "hinglish" else f"Whisper ({WHISPER_MODEL})"
    print(f"Using {engine} for transcription.")

    total = len(chunks)
    for i, chunk in enumerate(chunks, start=1):
        print(f"Transcribed chunk {i}/{total}...")
        if on_progress:
            on_progress(i, total)
        
        text = transcribe_chunk(chunk, language, prev_context, translate)
                
        if text:
            transcript_parts.append(text)
            prev_context = text[-200:]
    
    print("Transcription completed")

    full_transcript = " ".join(transcript_parts)

    return full_transcript