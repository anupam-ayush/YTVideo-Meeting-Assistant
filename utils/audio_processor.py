import yt_dlp
# from pydub import AudioSegment #deprecated or removed
import os
import subprocess
import glob
from rich import print

DOWNLOAD_DIR = 'audio_downloads'
os.makedirs(DOWNLOAD_DIR,exist_ok=True)

def download_youtube_audio(url: str) -> str:
    """
    Download the original best-quality audio stream from YouTube
    (untouched — no 16kHz mono conversion).
    """
    #saving file as id_of_video.extension eg. abc123.wav
    output_path = os.path.join(DOWNLOAD_DIR, "%(id)s.%(ext)s") #"%(title)s.%(ext)s")  # Avoids invalid Windows filename chars
    
    #set config to download from youtube
    ydl_opts = {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "noplaylist": True,  # Prevents downloading an entire playlist if URL contains &list=
        "outtmpl": output_path,  #saving name of the file
        # "postprocessors": [
        #     {
        #         "key": "FFmpegExtractAudio",
        #         "preferredcodec": "wav",   # Change to "wav" if you prefer uncompressed audio
        #         "preferredquality": "192",
        #     }
        # ],
        "quiet": True,      #supress download logs in the terminal
        "no_warnings": True,    #supress any warning
    }

    #opening file with error handling and with
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)

            # # Returns the exact path AFTER FFmpegExtractAudio finishes converting
            # requested = info.get("requested_downloads")
            # if requested and requested[0].get("filepath"):
            #     return requested[0]["filepath"]

            # return os.path.join(DOWNLOAD_DIR, f"{info['id']}.wav")

            # print(info)

            # filename = ydl.prepare_filename(info).replace(".webm", ".wav").replace(".m4a", ".wav")
            # filename = os.path.splitext(ydl.prepare_filename(info))[0] + ".wav"
            # return filename

            requested = info.get("requested_downloads")
            if requested and requested[0].get("filepath"):
                return requested[0]["filepath"]
            return ydl.prepare_filename(info)

    except yt_dlp.utils.DownloadError as e:
        raise RuntimeError(f"Failed to download YouTube audio: {e}") from e

# print('\n\n',download_youtube_audio("https://youtu.be/oe4XJ851oOk?si=vzA3VOOuXuc8HOPF"))
# data = download_youtube_audio("https://youtu.be/mtiOK2QG9Q0")

#but whisper works best with 16khz monoaudio formats
# pydub has compatibility issues with python 3.13+
# def convert_to_wav(input_path: str) -> str:
#     """
#     Convert any audio/video file to wav format using pydub
#     """
#     #split bsis of name and extension
#     output_path = os.path.splitext(input_path)[0] + "_converted.wav"
#     #detects the audio format
#     audio = AudioSegment.from_file(input_path)
#     #sets to monoaudio 16kHz
#     audio = audio.set_channels(1).set_frame_rate(16000)
#     #save as wav
#     audio.export(output_path, format="wav")
#     return output_path


#using ffmpeg
def convert_to_wav(input_path: str) -> str:
    """
    Convert any audio/video file to 16kHz mono 16-bit PCM WAV using ffmpeg.
    """
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"

    cmd = [
        "ffmpeg",
        "-y",                  # Overwrite if output already exists
        "-i", input_path,
        "-vn",                 # Strip video stream if input is .mp4/.mkv
        "-ac", "1",            # Mono
        "-ar", "16000",        # 16kHz sample rate
        "-c:a", "pcm_s16le",   # Standard 16-bit PCM WAV
        output_path,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg conversion failed:\n{result.stderr}")

    return output_path

# data_final = convert_to_wav(data)


# chunking audio so that whisper can process properly in chunks
# def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> List:
#     #get and loading audio
#     audio = AudioSegment.from_wav(wav_path)
#     #chunk size in milli secs
#     chunk_ms = chunk_minutes * 60 * 1000

#     chunks = []

#     for i, start in enumerate(range(0, len(audio), chunk_ms)):
#         #chunk slicing
#         chunk = audio[start : start + chunk_ms]
#         chunk_path = f"{wav_path}_chunk_{i}.wav"
#         chunk.export(chunk_path, format="wav")

#         chunks.append(chunk_path)

#     return chunks


#using ffmpeg
def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list[str]:
    """
    Split a WAV file into fixed-length chunks using ffmpeg stream copy.
    """
    base_path, _ = os.path.splitext(wav_path)
    output_pattern = f"{base_path}_chunk_%03d.wav"
    segment_seconds = str(chunk_minutes * 60)
    #re-running the same video never picks up old chunks
    for old in glob.glob(glob.escape(base_path) + "_chunk_*.wav"): 
        os.remove(old)
    
    cmd = [
        "ffmpeg",
        "-y",
        "-i", wav_path,
        "-f", "segment",
        "-segment_time", segment_seconds,
        "-c", "copy",
        output_pattern,
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg chunking failed:\n{result.stderr}")

    # chunks = sorted(glob.glob(f"{base_path}_chunk_*.wav"))
    #escapes special glob characters in the filename
    chunks = sorted(glob.glob(glob.escape(base_path) + "_chunk_*.wav"))
    return chunks

# print(chunk_audio(data_final))


#creating a trigger function which uses all above functions
def process_input(source: str) -> list:
    source = source.strip()

    if source.startswith(("http://", "https://")):
        print("Detected YouTube URL. Downloading audio...")
        wav_path = download_youtube_audio(source)
        wav_path = convert_to_wav(wav_path) # converting youtube video into monoaudio 16kHz
    else:
        if not os.path.exists(source):
            raise FileNotFoundError(f"Local audio/video file not found: {source}")
        print("Detected local file. Converting to wav...")
        wav_path = convert_to_wav(source)
    
    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready - {len(chunks)} chunk(s) created.")
    return chunks

def cleanup_files(file_paths: list[str]) -> None:
    """Safely delete temporary audio files without crashing if one is missing."""
    for path in file_paths:
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError as e:
                print(f"Warning: Could not delete {path}: {e}")