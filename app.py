import os
import re
import subprocess
from datetime import datetime
from yt_dlp import YoutubeDL
from faster_whisper import WhisperModel

# torchcodec (used by torchaudio for audio IO since torch 2.9) needs FFmpeg's shared
# libav*.dll files on PATH. Windows ships no such DLLs by default, so we bundle our own
# (see ffmpeg-shared/bin) and prepend it here, before torch/torchaudio get imported anywhere.
_FFMPEG_SHARED_BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ffmpeg-shared", "bin")
if os.path.isdir(_FFMPEG_SHARED_BIN):
    os.environ["PATH"] = _FFMPEG_SHARED_BIN + os.pathsep + os.environ.get("PATH", "")

# TTS engine: Chatterbox Multilingual (Resemble AI, MIT license -> safe for a commercial product).
# faster-whisper returns ISO 639-1 codes, which match Chatterbox's language_id values directly.
TTS_SUPPORTED_LANGUAGES = {
    "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja",
    "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh",
}
TTS_FALLBACK_LANGUAGE = "en"

# Where the Chatterbox weights live (~2 GB, downloaded on first run) and which files to fetch.
TTS_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "chatterbox")
TTS_MODEL_FILES = [
    "ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json",
]

# Chatterbox is trained on short utterances; longer inputs degrade or get cut off,
# so transcripts are split into chunks of at most this many characters.
TTS_MAX_CHUNK_CHARS = 250
# Silence inserted between stitched chunks, in seconds.
TTS_CHUNK_GAP_SECONDS = 0.25


# ----------------------------
# 1. DOWNLOAD VIDEO
# ----------------------------
def download_video(url, output_dir="downloads"):
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = os.path.join(output_dir, f"video_{timestamp}.mp4")

    ydl_opts = {
        "outtmpl": output_path,
        "format": "mp4/best",
        "quiet": True,
    }

    with YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    return output_path


# ----------------------------
# 2. CLEAN TEXT (light Hindi fix)
# ----------------------------
def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ----------------------------
# 3. TRANSCRIBE
# ----------------------------
def transcribe(video_path, output_dir="transcripts"):
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    raw_file = os.path.join(output_dir, f"raw_{timestamp}.txt")
    clean_file = os.path.join(output_dir, f"clean_{timestamp}.txt")

    # BEST FREE MODEL
    model = WhisperModel(
        "large-v3",
        device="cpu",
        compute_type="int8"
    )

    segments, info = model.transcribe(
        video_path,
        beam_size=5,
        best_of=5,
        temperature=0.0
    )

    print("\nDetected language:", info.language)
    print("\n--- TRANSCRIPT ---\n")

    clean_lines = []

    with open(raw_file, "w", encoding="utf-8") as f_raw, \
         open(clean_file, "w", encoding="utf-8") as f_clean:

        f_raw.write(f"Language: {info.language}\n\n")

        for segment in segments:
            raw_line = f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}"
            clean_line = clean_text(segment.text)

            print(raw_line)

            f_raw.write(raw_line + "\n")
            f_clean.write(clean_line + "\n")
            clean_lines.append(clean_line)

    print("\nSaved:")
    print("Raw  :", raw_file)
    print("Clean:", clean_file)

    return {
        "raw_file": raw_file,
        "clean_file": clean_file,
        "language": info.language,
        "clean_text": " ".join(clean_lines),
    }


# ----------------------------
# 4. EXTRACT VOICE REFERENCE CLIP
# ----------------------------
def extract_reference_clip(video_path, output_dir="downloads", start=1.0, duration=12.0):
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    clip_path = os.path.join(output_dir, f"voice_ref_{timestamp}.wav")

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", video_path,
            "-ss", str(start),
            "-t", str(duration),
            "-vn", "-ac", "1", "-ar", "22050",
            clip_path,
        ],
        check=True,
        capture_output=True,
    )

    return clip_path


# ----------------------------
# 5. CLONE VOICE / SYNTHESIZE SPEECH
# ----------------------------
_tts_model = None


def load_tts_model():
    """Load Chatterbox Multilingual once and reuse it across calls (model load is the slow part)."""
    global _tts_model
    if _tts_model is None:
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        from huggingface_hub import snapshot_download

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\nLoading Chatterbox Multilingual on {device}...")

        # Download into a project-local folder (local_dir => plain files, no symlinks).
        # ChatterboxMultilingualTTS.from_pretrained() uses the default HF cache, which needs
        # symlink privileges on Windows (Developer Mode / admin) and fails without them.
        # chatterbox-tts 0.1.7 (PyPI) ships the v2 multilingual checkpoint; the v3 weights
        # (better speaker similarity) need a newer build installed from the GitHub repo.
        ckpt_dir = snapshot_download(
            repo_id="ResembleAI/chatterbox",
            allow_patterns=TTS_MODEL_FILES,
            local_dir=TTS_MODEL_DIR,
            token=os.getenv("HF_TOKEN"),
        )
        _tts_model = ChatterboxMultilingualTTS.from_local(ckpt_dir, device)
    return _tts_model


def split_text_into_chunks(text, max_chars=TTS_MAX_CHUNK_CHARS):
    """Split text on sentence boundaries (incl. Hindi danda) into chunks <= max_chars.

    Sentences longer than max_chars are further split on commas, then on whitespace.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()]

    def _split_long(piece):
        if len(piece) <= max_chars:
            return [piece]
        parts = [p.strip() for p in re.split(r"(?<=[,;:])\s+", piece) if p.strip()]
        if len(parts) == 1:  # no commas to split on; fall back to word boundaries
            parts = piece.split()
        out, current = [], ""
        for part in parts:
            candidate = f"{current} {part}".strip()
            if len(candidate) > max_chars and current:
                out.append(current)
                current = part
            else:
                current = candidate
        if current:
            out.append(current)
        return out

    chunks, current = [], ""
    for sentence in sentences:
        for piece in _split_long(sentence):
            candidate = f"{current} {piece}".strip()
            if len(candidate) > max_chars and current:
                chunks.append(current)
                current = piece
            else:
                current = candidate
    if current:
        chunks.append(current)
    return chunks


def synthesize_cloned_speech(
    text,
    speaker_wav,
    language="en",
    output_dir="speech",
    exaggeration=0.5,
    cfg_weight=0.5,
    temperature=0.8,
):
    """Clone the voice in `speaker_wav` and speak `text` with it.

    Tone controls (Chatterbox-native):
      exaggeration  0.25-2.0  emotion intensity; 0.5 neutral, ~0.7 expressive/dramatic
      cfg_weight    0.0-1.0   pacing/adherence; lower (~0.3) = slower, more expressive.
                              0 disables the reference-accent transfer if clip language != text language.
      temperature   0.05-5.0  sampling randomness; higher = more varied delivery
    """
    import numpy as np
    import soundfile as sf
    import torch

    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = os.path.join(output_dir, f"cloned_{timestamp}.wav")

    if language not in TTS_SUPPORTED_LANGUAGES:
        print(f"Language '{language}' not supported by Chatterbox, falling back to '{TTS_FALLBACK_LANGUAGE}'.")
        language = TTS_FALLBACK_LANGUAGE

    model = load_tts_model()
    chunks = split_text_into_chunks(text)
    gap = np.zeros(int(model.sr * TTS_CHUNK_GAP_SECONDS), dtype=np.float32)

    pieces = []
    for i, chunk in enumerate(chunks, start=1):
        print(f"  Synthesizing chunk {i}/{len(chunks)} ({len(chunk)} chars)...")
        with torch.inference_mode():
            wav = model.generate(
                chunk,
                language_id=language,
                audio_prompt_path=speaker_wav,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature,
            )
        pieces.append(wav.squeeze().cpu().numpy().astype(np.float32))
        pieces.append(gap)

    audio = np.concatenate(pieces[:-1]) if pieces else np.zeros(0, dtype=np.float32)
    sf.write(output_path, audio, model.sr)

    return output_path


# ----------------------------
# 6. PIPELINE
# ----------------------------
def main():
    url = input("Enter Instagram video URL: ").strip()

    print("\nDownloading video...")
    video_path = download_video(url)
    print("Saved video:", video_path)

    print("\nTranscribing...")
    result = transcribe(video_path)

    print("\nExtracting voice reference clip...")
    reference_clip = extract_reference_clip(video_path)
    print("Saved reference clip:", reference_clip)

    print("\nCloning voice and synthesizing speech...")
    speech_path = synthesize_cloned_speech(
        result["clean_text"],
        reference_clip,
        language=result["language"],
    )
    print("Saved cloned speech:", speech_path)


if __name__ == "__main__":
    main()