"""Voice tuning playground.

Pick a reference voice, tweak the Chatterbox parameters, listen in the browser, compare with the
previous take. Every generation is saved to speech/playground/ with a .json of its settings so a
good result can always be reproduced.

Run:   python playground.py        (opens http://127.0.0.1:7860, or the next free port)
"""
import glob
import json
import os
import shutil
import time
from datetime import datetime

import gradio as gr
import soundfile as sf

import app

VOICE_DIRS = ["original-voices", "voices", "downloads"]
AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".mp4", ".webm", ".ogg", ".flac", ".aac")
SCRIPTS_DIR = "scripts"
OUTPUT_DIR = os.path.join("speech", "playground")
LANGUAGES = sorted(app.TTS_SUPPORTED_LANGUAGES)

DEFAULT_TEXT = (
    "Hello! This is a quick test of my cloned voice. "
    "If this sounds like me, then we are definitely on the right track."
)

# Named presets you save from the UI live here, together with the last-used settings
# (which are restored on the next start, so a restart never loses your knobs).
PRESETS_FILE = "voice_presets.json"

DEFAULTS = {
    "voice": None, "language": "en",
    "exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8,
    "repetition_penalty": 2.0, "min_p": 0.05, "top_p": 1.0, "seed": -1,
}
# Order in which settings are applied to / read from the UI controls.
SETTING_KEYS = list(DEFAULTS)

BUILTIN_PRESETS = {
    "Neutral": {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8},
    "Expressive": {"exaggeration": 0.7, "cfg_weight": 0.3, "temperature": 0.8},
    "Calm narration": {"exaggeration": 0.4, "cfg_weight": 0.6, "temperature": 0.6},
    "Dramatic": {"exaggeration": 1.0, "cfg_weight": 0.25, "temperature": 0.9},
}


def _read_presets_file():
    try:
        with open(PRESETS_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        data = {}
    data.setdefault("presets", {})
    data.setdefault("last_used", {})
    return data


def _write_presets_file(data):
    with open(PRESETS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def all_presets():
    """Built-in presets first, then the user's saved ones (a saved name overrides a built-in)."""
    return {**BUILTIN_PRESETS, **_read_presets_file()["presets"]}


def preset_choices():
    return list(all_presets())


def settings_to_controls(settings):
    """Map a settings dict onto the UI controls, in SETTING_KEYS order. Missing keys are left as they are."""
    updates = []
    for key in SETTING_KEYS:
        if key == "seed" and key in settings:
            # A take generated with a random seed stores null; -1 means "random" in the UI.
            updates.append(gr.update(value=-1 if settings[key] in (None, "random") else int(settings[key])))
        elif key not in settings or settings[key] is None:
            updates.append(gr.update())
        elif key == "voice":
            # Only switch the voice if that file still exists.
            updates.append(gr.update(value=settings[key]) if os.path.exists(settings[key]) else gr.update())
        else:
            updates.append(gr.update(value=settings[key]))
    return updates


def apply_preset(name):
    presets = all_presets()
    if name not in presets:
        return settings_to_controls({}) + [f"Preset '{name}' not found."]
    return settings_to_controls(presets[name]) + [f"Loaded preset **{name}**."]


def save_preset(name, *values):
    name = (name or "").strip()
    if not name:
        raise gr.Error("Give the preset a name first.")
    settings = dict(zip(SETTING_KEYS, values))
    data = _read_presets_file()
    data["presets"][name] = settings
    _write_presets_file(data)
    return gr.Dropdown(choices=preset_choices(), value=name), f"Saved preset **{name}** to `{PRESETS_FILE}`."


def delete_preset(name):
    data = _read_presets_file()
    if name in BUILTIN_PRESETS and name not in data["presets"]:
        raise gr.Error(f"'{name}' is a built-in preset and can't be deleted.")
    if name not in data["presets"]:
        raise gr.Error(f"No saved preset called '{name}'.")
    del data["presets"][name]
    _write_presets_file(data)
    choices = preset_choices()
    return gr.Dropdown(choices=choices, value=choices[0]), f"Deleted preset **{name}**."


def remember_last_used(settings):
    data = _read_presets_file()
    data["last_used"] = settings
    _write_presets_file(data)


def startup_settings():
    return {**DEFAULTS, **_read_presets_file()["last_used"]}


def list_takes():
    """(label, json path) for every previous take, newest first, so its settings can be reloaded."""
    takes = []
    for path in sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.json")), key=os.path.getmtime, reverse=True):
        try:
            with open(path, encoding="utf-8") as f:
                s = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        when = datetime.fromtimestamp(os.path.getmtime(path)).strftime("%d %b %H:%M")
        seed_label = s.get("seed") if s.get("seed") is not None else "random"
        label = (
            f"{when} · {os.path.basename(s.get('voice', '?'))} · ex {s.get('exaggeration')} · "
            f"cfg {s.get('cfg_weight')} · temp {s.get('temperature')} · seed {seed_label}"
        )
        takes.append((label, path))
    return takes


def refresh_takes():
    return gr.Dropdown(choices=list_takes(), value=None)


def apply_take(path):
    if not path:
        return settings_to_controls({}) + ["Pick a previous take first."]
    with open(path, encoding="utf-8") as f:
        settings = json.load(f)
    return settings_to_controls(settings) + [f"Loaded settings from `{os.path.basename(path)}`."]

def fetch_transcript(url, progress=gr.Progress()):
    """Download the video at `url` and transcribe it into the text box."""
    url = (url or "").strip()
    if not url:
        raise gr.Error("Paste a video URL first.")
    progress(0, desc="Downloading video...")
    try:
        video_path = app.download_video(url)
    except Exception as e:  # yt-dlp raises many types: private post, bad URL, rate limit...
        raise gr.Error(f"Download failed: {e}")
    progress(0.3, desc="Transcribing (the first run also downloads the Whisper model)...")
    result = app.transcribe(video_path)
    lang = result["language"]
    status = f"Transcribed `{os.path.basename(video_path)}` (language **{lang}**). Edit the text if you like, then generate."
    if lang not in LANGUAGES:
        status += f"  \n**'{lang}' isn't supported for speech**: pick a language before generating."
    return (
        result["clean_text"], gr.update(value=lang) if lang in LANGUAGES else gr.update(),
        video_path, video_path, status,
    )


def make_video(video_path, speech_path):
    if not video_path:
        raise gr.Error("Download a video first (step 1 at the top).")
    if not speech_path:
        raise gr.Error("Generate a take first.")
    output_path = app.replace_video_audio(video_path, speech_path)
    return output_path, f"Saved `{output_path}`."


HISTORY_HEADERS = [
    "file", "voice", "exag", "cfg", "temp", "rep_pen", "min_p", "top_p", "seed", "audio s", "gen s",
]


def list_voices():
    files = []
    for folder in VOICE_DIRS:
        if os.path.isdir(folder):
            files += [
                os.path.join(folder, f)
                for f in sorted(os.listdir(folder))
                if f.lower().endswith(AUDIO_EXTS)
            ]
    return files


def list_scripts():
    return sorted(glob.glob(os.path.join(SCRIPTS_DIR, "*.txt")))


def load_script(path):
    if not path:
        return gr.update()
    with open(path, encoding="utf-8") as f:
        return f.read()


def refresh_voices():
    voices = list_voices()
    return gr.Dropdown(choices=voices, value=voices[0] if voices else None)


def generate(
    voice_file, recorded_clip, text, language,
    exaggeration, cfg_weight, temperature, repetition_penalty, min_p, top_p, seed,
    verify, clean,
    history, previous_path,
    progress=gr.Progress(),
):
    if not text or not text.strip():
        raise gr.Error("Enter some text to speak.")

    source = recorded_clip or voice_file
    if not source:
        raise gr.Error("Pick a reference voice or record one.")

    if recorded_clip:
        # Keep new recordings alongside the others so they show up in the dropdown next time.
        os.makedirs("original-voices", exist_ok=True)
        source = os.path.join("original-voices", f"recorded_{datetime.now():%Y%m%d_%H%M%S}.wav")
        shutil.copy(recorded_clip, source)

    progress(0, desc="Preparing reference clip...")
    reference = app.prepare_reference_clip(source)

    seed = int(seed) if seed is not None and int(seed) >= 0 else None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_name = f"{stamp}_ex{exaggeration:.2f}_cfg{cfg_weight:.2f}_t{temperature:.2f}"

    def on_chunk(i, n, chunk):
        progress((i - 1, n), desc=f"Chunk {i}/{n}: {chunk[:40]}...")

    started = time.time()
    report = {}
    output_path = app.synthesize_cloned_speech(
        text, reference,
        language=language,
        output_dir=OUTPUT_DIR,
        exaggeration=exaggeration,
        cfg_weight=cfg_weight,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        min_p=min_p,
        top_p=top_p,
        seed=seed,
        output_name=output_name,
        progress_callback=on_chunk,
        verify=verify,
        clean=clean,
        report=report,
    )
    elapsed = time.time() - started

    data, sr = sf.read(output_path)
    duration = len(data) / sr

    settings = {
        "voice": source, "prepared_reference": reference, "text": text, "language": language,
        "exaggeration": exaggeration, "cfg_weight": cfg_weight, "temperature": temperature,
        "repetition_penalty": repetition_penalty, "min_p": min_p, "top_p": top_p,
        "seed": seed, "verify": verify, "clean": clean,
        "duration_s": round(duration, 2), "generation_s": round(elapsed, 1),
        "verification": report.get("chunks"),
    }
    with open(os.path.splitext(output_path)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    remember_last_used({k: settings[k] for k in SETTING_KEYS if k != "seed"} | {"seed": seed if seed is not None else -1})

    seed_label = seed if seed is not None else "random"
    row = [
        os.path.basename(output_path), os.path.basename(source),
        exaggeration, cfg_weight, temperature, repetition_penalty, min_p, top_p,
        seed_label, f"{duration:.1f}", f"{elapsed:.0f}",
    ]
    history = [row] + (history or [])

    info = (
        f"**{os.path.basename(output_path)}** — {duration:.1f} s of audio in {elapsed:.0f} s  \n"
        f"voice `{os.path.basename(source)}` · exaggeration {exaggeration} · cfg {cfg_weight} · "
        f"temperature {temperature} · seed {seed_label}"
    )
    if report.get("chunks"):
        n = len(report["chunks"])
        info += f"  \nVerification: {n} chunk(s), {report['retried']} retried"
        if report["low_score"]:
            info += ", **still below threshold after retries:**"
            for c in report["low_score"]:
                info += f"\n- score {c['score']:.2f} · expected: _{c['chunk'][:70]}_ · heard: _{(c['heard'] or '')[:70]}_"
        else:
            info += ", all matched the text."
    # outputs: latest audio, previous audio, info, history table, history state, previous-path state,
    # and the refreshed "previous takes" dropdown
    return output_path, previous_path, info, history, history, output_path, refresh_takes()


with gr.Blocks(title="Voice Tuning Playground") as demo:
    gr.Markdown(
        "# Voice Tuning Playground\n"
        "**1.** Paste a video URL to get its transcript (or type any text). "
        "**2.** Pick or upload your own voice. **3.** Tune the knobs and generate until it sounds right. "
        "**4.** Create the video with your voice.  \n"
        "Every take is saved to `speech/playground/` with a `.json` of its settings."
    )
    video_state = gr.State(None)
    gr.Markdown("### 1. Transcript from a video (optional)")
    with gr.Row():
        with gr.Column(scale=2):
            url = gr.Textbox(label="Video URL (Instagram, YouTube, ...)", placeholder="https://www.instagram.com/reel/...")
            fetch_button = gr.Button("Download + transcribe", variant="secondary")
            fetch_status = gr.Markdown()
        source_video = gr.Video(label="Downloaded video", interactive=False, height=260, scale=1)
    gr.Markdown("### 2. Voice and text")
    history_state = gr.State([])
    previous_state = gr.State(None)
    initial = startup_settings()

    with gr.Row():
        with gr.Column(scale=1):
            voices = list_voices()
            initial_voice = initial["voice"] if initial["voice"] in voices else (voices[0] if voices else None)
            voice = gr.Dropdown(
                choices=voices, value=initial_voice,
                label="Reference voice", info="From original-voices/, voices/, downloads/",
            )
            refresh = gr.Button("Refresh voice list", size="sm")
            recorded = gr.Audio(
                sources=["microphone", "upload"], type="filepath",
                label="...or record / upload your own voice (overrides the dropdown while set)",
            )
            language = gr.Dropdown(choices=LANGUAGES, value=initial["language"], label="Language of the text")
        with gr.Column(scale=2):
            script = gr.Dropdown(choices=list_scripts(), label="Load a script (optional)")
            text = gr.Textbox(
                value=DEFAULT_TEXT, lines=7, label="Text to speak",
                info="Keep it short while tuning: CPU synthesis takes roughly a minute per 100 characters.",
            )

    gr.Markdown("### 3. Tune the voice: presets")
    with gr.Row():
        preset = gr.Dropdown(
            choices=preset_choices(), value=None, label="Saved presets",
            info="Built-ins plus everything you save below", scale=2,
        )
        load_preset_button = gr.Button("Load", size="sm")
        delete_preset_button = gr.Button("Delete", size="sm", variant="stop")
    with gr.Row():
        preset_name = gr.Textbox(
            label="Save current settings as", placeholder="e.g. My voice - YouTube narration", scale=2,
        )
        save_preset_button = gr.Button("Save preset", size="sm", variant="secondary")
    with gr.Row():
        take = gr.Dropdown(
            choices=list_takes(), value=None, label="...or reload the settings of a previous take",
            info="Every take you generated, newest first", scale=2,
        )
        load_take_button = gr.Button("Load take settings", size="sm")
    preset_status = gr.Markdown()

    gr.Markdown("### Tone")
    with gr.Row():
        exaggeration = gr.Slider(
            0.25, 2.0, value=initial["exaggeration"], step=0.05, label="Exaggeration",
            info="Emotion intensity. 0.5 neutral, 0.7+ dramatic, above ~1.2 gets unstable",
        )
        cfg_weight = gr.Slider(
            0.0, 1.0, value=initial["cfg_weight"], step=0.05, label="CFG weight",
            info="Pacing / adherence. Lower = slower and more expressive. 0 ignores the reference accent",
        )
        temperature = gr.Slider(
            0.05, 2.0, value=initial["temperature"], step=0.05, label="Temperature",
            info="Randomness of the delivery. Lower = more consistent takes",
        )
    with gr.Accordion("Advanced sampling", open=False):
        with gr.Row():
            repetition_penalty = gr.Slider(
                1.0, 3.0, value=initial["repetition_penalty"], step=0.1, label="Repetition penalty",
                info="Raise if words stutter or repeat",
            )
            min_p = gr.Slider(0.0, 0.5, value=initial["min_p"], step=0.01, label="min_p")
            top_p = gr.Slider(0.1, 1.0, value=initial["top_p"], step=0.05, label="top_p")
            seed = gr.Number(
                value=initial["seed"], precision=0, label="Seed",
                info="-1 = random. Fix a seed to compare settings fairly on the same text",
            )

    # The controls a preset / previous take writes to, in SETTING_KEYS order.
    setting_controls = [voice, language, exaggeration, cfg_weight, temperature, repetition_penalty, min_p, top_p, seed]

    gr.Markdown("### Quality")
    with gr.Row():
        verify = gr.Checkbox(
            value=True, label="Verify each chunk with Whisper and retry mismatches",
            info="Catches stray words / extra voices and trims babble. Retries cost extra generation time.",
        )
        clean = gr.Checkbox(
            value=True, label="Clean output (denoise + breath gate)",
            info="The unprocessed version is kept next to it as *_raw.wav",
        )

    generate_button = gr.Button("Generate", variant="primary")
    info = gr.Markdown()
    with gr.Row():
        audio_latest = gr.Audio(label="Latest take", type="filepath", autoplay=True)
        audio_previous = gr.Audio(label="Previous take (A/B)", type="filepath")
    history = gr.Dataframe(
        headers=HISTORY_HEADERS, interactive=False, wrap=True,
        label="This session's takes (newest first)",
    )

    gr.Markdown(
        "### 4. Create the video\n"
        "Puts the latest take on the downloaded video. The video loops, or is cut, to fit the new audio."
    )
    make_video_button = gr.Button("Create video with the latest take", variant="primary")
    video_status = gr.Markdown()
    final_video = gr.Video(label="Your video", interactive=False, height=360)

    fetch_button.click(fetch_transcript, url, [text, language, source_video, video_state, fetch_status])
    make_video_button.click(make_video, [video_state, previous_state], [final_video, video_status])

    refresh.click(refresh_voices, None, voice)
    script.change(load_script, script, text)
    load_preset_button.click(apply_preset, preset, setting_controls + [preset_status])
    preset.select(apply_preset, preset, setting_controls + [preset_status])
    save_preset_button.click(save_preset, [preset_name] + setting_controls, [preset, preset_status])
    delete_preset_button.click(delete_preset, preset, [preset, preset_status])
    load_take_button.click(apply_take, take, setting_controls + [preset_status])
    take.select(apply_take, take, setting_controls + [preset_status])
    generate_button.click(
        generate,
        inputs=[
            voice, recorded, text, language,
            exaggeration, cfg_weight, temperature, repetition_penalty, min_p, top_p, seed,
            verify, clean,
            history_state, previous_state,
        ],
        outputs=[audio_latest, audio_previous, info, history, history_state, previous_state, take],
    )


if __name__ == "__main__":
    print("Loading the TTS model (about a minute on CPU)...")
    app.load_tts_model()
    # server_port=None lets Gradio take the first free port from 7860 upwards, so a
    # still-running instance doesn't block a new one. The chosen URL is printed on start.
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=None,
        inbrowser=os.environ.get("PLAYGROUND_NO_BROWSER") != "1",
    )
