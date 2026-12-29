import argparse
import os
import re
import subprocess
from datetime import datetime
from yt_dlp import YoutubeDL
from faster_whisper import WhisperModel

# torchcodec (used by torchaudio for audio IO since torch 2.9) needs FFmpeg's shared
# libav*.dll files on PATH. Windows ships no such DLLs by default, so we bundle our own
# (see ffmpeg-shared/bin) and prepend it here, before torch/torchaudio get imported anywhere.
_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
_FFMPEG_SHARED_BIN = os.path.join(_PROJECT_DIR, "ffmpeg-shared", "bin")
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
TTS_MODEL_DIR = os.path.join(_PROJECT_DIR, "models", "chatterbox")
# Cleaned-up reference clips (converted, trimmed, loudness-normalised) are cached here.
REFERENCE_CACHE_DIR = os.path.join(_PROJECT_DIR, "voices", "prepared")
TTS_MODEL_FILES = [
    "ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json",
]

# Chatterbox is trained on short utterances; longer inputs degrade or get cut off,
# so transcripts are split into chunks of at most this many characters.
TTS_MAX_CHUNK_CHARS = 250
# Silence inserted between stitched chunks, in seconds.
TTS_CHUNK_GAP_SECONDS = 0.25
# Output is scaled down if its peak exceeds this, to avoid clipping in 16-bit WAV.
TTS_PEAK_LIMIT = 0.95

# Chunk verification: each generated chunk is transcribed back with faster-whisper and compared
# with the text it was meant to say. Chunks that don't match (hallucinated words, stray voices,
# dropped sentences) are regenerated with a different seed, and the best attempt is kept.
VERIFY_WHISPER_MODEL = "small"     # already cached; "large-v3" is more accurate but ~5x slower
VERIFY_MIN_SCORE = 0.80            # word-level similarity below this triggers a retry
VERIFY_MAX_RETRIES = 2             # extra attempts per chunk (each costs a full generation)
# Audio before the first word / after the last word is cut down to this much padding, which
# removes the trailing babble Chatterbox sometimes adds once the text has been spoken.
VERIFY_EDGE_PADDING_SECONDS = 0.15

# Post-processing (ffmpeg) applied to finished audio: removes rumble, hiss and most breaths.
#   Measured on Chatterbox output: speech sits around -30..-10 dB RMS, breaths and room tone
#   around -45..-35 dB. The gate opens at -30 dB and cuts at most 12 dB (range=0.25), so a
#   breath drops well below the noise floor while quiet word endings are only softened.
CLEAN_AUDIO_FILTERS = ",".join([
    "highpass=f=80",                                    # mic rumble / low-end breath thump
    "afftdn=nf=-30:nt=w",                               # gentle broadband denoise
    "agate=threshold=0.03:ratio=3:attack=20:release=300:knee=6:range=0.25:detection=rms",
])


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


def _best_speech_window_first(audio, sr, window_seconds=10.0, frame_seconds=0.05):
    """Reorder audio so the densest `window_seconds` of speech come first.

    Chatterbox conditions its decoder on only the first 10 s (and its prompt on the first 6 s)
    of the reference, while the speaker embedding averages over the whole clip. Putting the
    window with the least silence/breath first gives it the cleanest possible sample.
    """
    import numpy as np

    frame = int(sr * frame_seconds)
    if len(audio) <= int(sr * window_seconds) + frame:
        return audio
    n_frames = len(audio) // frame
    rms = np.sqrt(np.mean(audio[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
    speech = rms > max(rms.max() * 0.08, 1e-4)  # frame counts as speech if it's not near-silent
    win = int(window_seconds / frame_seconds)
    density = np.convolve(speech.astype(np.float32), np.ones(win), mode="valid")
    start = int(np.argmax(density)) * frame
    end = start + int(sr * window_seconds)
    return np.concatenate([audio[start:end], audio[:start], audio[end:]])


def prepare_reference_clip(source_path, output_dir=REFERENCE_CACHE_DIR, max_seconds=30.0):
    """Turn any recording (mp4/m4a/mp3/webm/wav...) into a clean mono 24 kHz WAV for cloning.

    - decodes anything ffmpeg can read (Chatterbox itself cannot open AAC/MP4)
    - high-passes and denoises, so hiss/rumble/breath noise isn't cloned along with the voice
    - trims leading/trailing silence and loudness-normalises to -20 LUFS
    - keeps at most `max_seconds`, with the cleanest 10 s of speech moved to the front
    The result is cached; it is only rebuilt if the source file changes.
    """
    import numpy as np
    import soundfile as sf

    os.makedirs(output_dir, exist_ok=True)

    stem = os.path.splitext(os.path.basename(source_path))[0]
    source_mtime = int(os.path.getmtime(source_path))
    prepared_path = os.path.join(output_dir, f"{stem}_{source_mtime}_v2.wav")
    if os.path.exists(prepared_path):
        return prepared_path

    trim = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.2"
    audio_filters = ",".join([
        "highpass=f=80",
        "afftdn=nf=-30:nt=w",
        trim,                          # trim leading silence
        "areverse", trim, "areverse",  # trim trailing silence
        "loudnorm=I=-20:TP=-2:LRA=11",
    ])
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", source_path,
            "-vn", "-ac", "1", "-ar", "24000",
            "-af", audio_filters,
            "-t", str(max_seconds),
            prepared_path,
        ],
        check=True,
        capture_output=True,
    )

    audio, sr = sf.read(prepared_path, dtype="float32")
    sf.write(prepared_path, _best_speech_window_first(audio, sr), sr)
    return prepared_path


def clean_audio(input_path, output_path=None):
    """Post-process finished speech: high-pass, denoise and gate breaths (see CLEAN_AUDIO_FILTERS)."""
    if output_path is None:
        root, ext = os.path.splitext(input_path)
        output_path = f"{root}_clean{ext or '.wav'}"
    subprocess.run(
        ["ffmpeg", "-y", "-i", input_path, "-af", CLEAN_AUDIO_FILTERS, output_path],
        check=True,
        capture_output=True,
    )
    return output_path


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


# Sentence boundary: terminal punctuation (incl. Hindi danda), optionally followed by a closing quote.
_SENTENCE_END = r"(?<=[.!?।])\s+|(?<=[.!?।][\"'”’])\s+"


def split_text_into_chunks(text, max_chars=TTS_MAX_CHUNK_CHARS):
    """Split text into TTS-sized chunks (<= max_chars), never merging across a paragraph break.

    Splits on sentence boundaries; sentences longer than max_chars are further split on
    commas, then on whitespace. Blank lines mark paragraphs, which keep their own chunks so
    pauses land where the writer put them.
    """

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

    chunks = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = clean_text(paragraph)
        if not paragraph:
            continue
        current = ""
        for sentence in re.split(_SENTENCE_END, paragraph):
            for piece in _split_long(sentence.strip()):
                candidate = f"{current} {piece}".strip()
                if len(candidate) > max_chars and current:
                    chunks.append(current)
                    current = piece
                else:
                    current = candidate
        if current:
            chunks.append(current)
    return chunks


def synthesize_script(script_path, speaker_wav, language="en", output_dir="speech", **tts_options):
    """Narrate a text file (e.g. a generated script) in the cloned voice. See synthesize_cloned_speech."""
    with open(script_path, encoding="utf-8") as f:
        text = f.read()
    return synthesize_cloned_speech(text, speaker_wav, language=language, output_dir=output_dir, **tts_options)


_verify_model = None


def load_verify_model():
    """faster-whisper model used to check generated chunks (loaded once, small, CPU-friendly)."""
    global _verify_model
    if _verify_model is None:
        _verify_model = WhisperModel(VERIFY_WHISPER_MODEL, device="cpu", compute_type="int8")
    return _verify_model


def _words(text):
    return re.findall(r"[\w']+", text.lower())


def verify_chunk(audio, sr, expected_text, language):
    """Transcribe a generated chunk and score it against the text it should contain.

    Returns (score, speech_start_s, speech_end_s, heard_text). Score is a 0-1 word-level
    similarity; anything the model added (stray words, a second voice) or dropped lowers it.
    """
    import difflib
    import librosa

    audio_16k = librosa.resample(audio, orig_sr=sr, target_sr=16000) if sr != 16000 else audio
    segments, _ = load_verify_model().transcribe(
        audio_16k, language=language, beam_size=1, word_timestamps=True, condition_on_previous_text=False,
    )
    words = [w for s in segments for w in (s.words or [])]
    heard = " ".join(w.word.strip() for w in words)
    score = difflib.SequenceMatcher(None, _words(expected_text), _words(heard)).ratio()
    start = words[0].start if words else 0.0
    end = words[-1].end if words else len(audio) / sr
    return score, start, end, heard


def _trim_to_speech(audio, sr, start_s, end_s, padding=VERIFY_EDGE_PADDING_SECONDS):
    """Cut audio to [first word - padding, last word + padding]."""
    start = max(0, int((start_s - padding) * sr))
    end = min(len(audio), int((end_s + padding) * sr))
    return audio[start:end] if end > start else audio


def synthesize_cloned_speech(
    text,
    speaker_wav,
    language="en",
    output_dir="speech",
    exaggeration=0.5,
    cfg_weight=0.5,
    temperature=0.8,
    repetition_penalty=2.0,
    min_p=0.05,
    top_p=1.0,
    seed=None,
    output_name=None,
    progress_callback=None,
    verify=True,
    max_retries=VERIFY_MAX_RETRIES,
    clean=True,
    report=None,
):
    """Clone the voice in `speaker_wav` and speak `text` with it.

    Tone controls (Chatterbox-native):
      exaggeration        0.25-2.0  emotion intensity; 0.5 neutral, ~0.7 expressive/dramatic
      cfg_weight          0.0-1.0   pacing/adherence; lower (~0.3) = slower, more expressive.
                                    0 disables reference-accent transfer if clip language != text language.
      temperature         0.05-5.0  sampling randomness; higher = more varied delivery
      repetition_penalty  1.0-3.0   raise if words stutter/repeat
      min_p / top_p                 token sampling cut-offs (defaults are Chatterbox's)
      seed                          fix for reproducible output (chunk i is seeded with seed + i)

    Quality controls:
      verify       transcribe each chunk back with Whisper; regenerate (up to `max_retries`
                   times) if it doesn't match the text, and trim babble before/after the words
      clean        high-pass, denoise and breath-gate the finished audio (see clean_audio)
      report       optional dict; filled with per-chunk scores, retries and the text Whisper heard

    `speaker_wav` should be a clean WAV, e.g. from prepare_reference_clip().
    `progress_callback(i, n, chunk)` is called before each chunk is synthesised.
    Returns the path of the written WAV.
    """
    import numpy as np
    import soundfile as sf
    import torch

    os.makedirs(output_dir, exist_ok=True)

    if not output_name:
        output_name = "cloned_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = os.path.join(output_dir, f"{output_name}.wav")

    if language not in TTS_SUPPORTED_LANGUAGES:
        print(f"Language '{language}' not supported by Chatterbox, falling back to '{TTS_FALLBACK_LANGUAGE}'.")
        language = TTS_FALLBACK_LANGUAGE

    model = load_tts_model()
    chunks = split_text_into_chunks(text)
    gap = np.zeros(int(model.sr * TTS_CHUNK_GAP_SECONDS), dtype=np.float32)

    # Encode the reference voice once and reuse it for every chunk (generate() would
    # otherwise re-run the voice encoder + reference embedding per call).
    print("  Encoding reference voice...")
    with torch.inference_mode():
        model.prepare_conditionals(speaker_wav, exaggeration=exaggeration)

    def generate_once(chunk, attempt):
        if seed is not None:
            torch.manual_seed(int(seed) + 1000 * attempt + i)
        with torch.inference_mode():
            wav = model.generate(
                chunk,
                language_id=language,
                audio_prompt_path=None,  # use the conditionals prepared above
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                top_p=top_p,
            )
        return wav.squeeze().cpu().numpy().astype(np.float32)

    chunk_reports = []
    pieces = []
    for i, chunk in enumerate(chunks, start=1):
        print(f"  Synthesizing chunk {i}/{len(chunks)} ({len(chunk)} chars)...")
        if progress_callback:
            progress_callback(i, len(chunks), chunk)

        best = None  # (score, audio, heard)
        attempts = 0
        for attempt in range(1 + (max_retries if verify else 0)):
            attempts += 1
            audio = generate_once(chunk, attempt)
            if not verify:
                best = (None, audio, None)
                break
            score, start_s, end_s, heard = verify_chunk(audio, model.sr, chunk, language)
            if score >= 0.5:  # only trust the word timestamps when the transcript is sane
                audio = _trim_to_speech(audio, model.sr, start_s, end_s)
            if best is None or score > best[0]:
                best = (score, audio, heard)
            if score >= VERIFY_MIN_SCORE:
                break
            print(f"    verify score {score:.2f} < {VERIFY_MIN_SCORE}: heard '{heard}' -> retrying")

        chunk_reports.append({"chunk": chunk, "score": best[0], "attempts": attempts, "heard": best[2]})
        pieces.append(best[1])
        pieces.append(gap)

    if report is not None:
        report["chunks"] = chunk_reports
        report["retried"] = sum(1 for c in chunk_reports if c["attempts"] > 1)
        report["low_score"] = [c for c in chunk_reports if c["score"] is not None and c["score"] < VERIFY_MIN_SCORE]

    audio = np.concatenate(pieces[:-1]) if pieces else np.zeros(0, dtype=np.float32)

    # Chatterbox output can exceed +/-1.0 on loud lines; that clips when written as 16-bit PCM.
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak > TTS_PEAK_LIMIT:
        audio = audio * (TTS_PEAK_LIMIT / peak)

    sf.write(output_path, audio, model.sr)

    if clean:
        raw_path = os.path.join(output_dir, f"{output_name}_raw.wav")
        os.replace(output_path, raw_path)
        clean_audio(raw_path, output_path)

    return output_path


# ----------------------------
# 6. PUT THE NEW VOICE ON THE VIDEO
# ----------------------------
def replace_video_audio(video_path, audio_path, output_path=None):
    """Swap the video's soundtrack for `audio_path`. The video loops, or is cut, to match the new audio's length."""
    if output_path is None:
        output_path = os.path.splitext(audio_path)[0] + ".mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-stream_loop", "-1", "-i", video_path,
            "-i", audio_path,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
            output_path,
        ],
        check=True,
        capture_output=True,
    )
    return output_path


# ----------------------------
# 7. PIPELINE
# ----------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Clone a voice and narrate either a video's transcript or a script file."
    )
    parser.add_argument("--url", help="Video URL to download + transcribe (prompted if omitted)")
    parser.add_argument("--script", help="Text file to narrate instead of a video transcript")
    parser.add_argument("--voice", help="Clip of the voice to clone, e.g. your own (required with --script; with --url it replaces the video speaker's voice)")
    parser.add_argument("--lang", default="en", help="Language code of the script text (default: en)")
    parser.add_argument("--exaggeration", type=float, default=0.5, help="Emotion intensity, 0.25-2.0 (default 0.5)")
    parser.add_argument("--cfg-weight", type=float, default=0.5, help="Pacing, 0-1; lower = slower/expressive (default 0.5)")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling randomness (default 0.8)")
    parser.add_argument("--repetition-penalty", type=float, default=2.0, help="Raise if words repeat (default 2.0)")
    parser.add_argument("--seed", type=int, default=None, help="Fix for reproducible output")
    parser.add_argument("--no-verify", action="store_true", help="Skip Whisper verification/retries of each chunk")
    parser.add_argument("--no-clean", action="store_true", help="Skip breath/noise post-processing")
    parser.add_argument("--clean-only", metavar="WAV", help="Only post-process an existing WAV (writes <name>_clean.wav)")
    args = parser.parse_args()

    if args.clean_only:
        print("Cleaned:", clean_audio(args.clean_only))
        return

    tts_options = {
        "exaggeration": args.exaggeration,
        "cfg_weight": args.cfg_weight,
        "temperature": args.temperature,
        "repetition_penalty": args.repetition_penalty,
        "seed": args.seed,
        "verify": not args.no_verify,
        "clean": not args.no_clean,
    }

    if args.script:
        if not args.voice:
            parser.error("--voice is required with --script")
        print(f"\nNarrating {args.script} in the voice of {args.voice}...")
        reference_clip = prepare_reference_clip(args.voice)
        speech_path = synthesize_script(args.script, reference_clip, language=args.lang, **tts_options)
        print("Saved cloned speech:", speech_path)
        return

    url = args.url or input("Enter Instagram video URL: ").strip()

    print("\nDownloading video...")
    video_path = download_video(url)
    print("Saved video:", video_path)

    print("\nTranscribing...")
    result = transcribe(video_path)

    if args.voice:
        reference_clip = prepare_reference_clip(args.voice)
    else:
        print("\nNo --voice given: cloning the voice of the speaker in the video...")
        reference_clip = extract_reference_clip(video_path)
    print("Reference clip:", reference_clip)

    print("\nCloning voice and synthesizing speech...")
    speech_path = synthesize_cloned_speech(
        result["clean_text"],
        reference_clip,
        language=result["language"],
        **tts_options,
    )
    print("Saved cloned speech:", speech_path)

    print("\nPutting the new voice on the video...")
    print("Saved video:", replace_video_audio(video_path, speech_path))


if __name__ == "__main__":
    main()