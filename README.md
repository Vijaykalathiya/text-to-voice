# Text to Voice

Clone a voice from a short audio clip and use it to read any text, all on your own computer. No cloud and no API keys.

<p align="center">
  <a href="docs/demo.mp4"><img src="docs/demo.jpg" alt="Demo video: click to play" width="720"></a>
  <br><em>▶ Click the image to watch the demo</em>
</p>

- **Re-voice a video:** paste an Instagram (or YouTube, etc.) URL. It downloads the video and writes out the transcript. The transcript is then read in **your own voice**, and you get a new video with your voice on it.
- **Narrate a script:** give it a text file and a 10-second clip of a voice. You get back a WAV file of that voice reading the text.
- **Playground UI:** a browser page that walks through every step, with sliders to tune the voice until it sounds right.

It uses [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox) for speech and [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for transcription. Both are MIT-licensed. It supports 23 languages.

---

## Quick start (Windows, PowerShell)
If you already have Python 3.14, Git and FFmpeg set up (see sections 1 and 2 for details):
```powershell
git clone https://github.com/Vijaykalathiya/text-to-voice.git
cd text-to-voice
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps chatterbox-tts==0.1.7
python playground.py
```
Then open http://127.0.0.1:7860. Press `Ctrl+C` in the terminal to stop it.

## 1. Requirements

| | |
|---|---|
| OS | Windows 10/11 (tested). Linux and macOS should work with system FFmpeg, but are untested. |
| Python | 3.14 (tested) |
| Disk | About 5 GB (about 3 GB of models, downloaded automatically on first run) |
| GPU | Optional. CPU works, but expect about 1 minute of processing per few seconds of speech. |
| FFmpeg | Required (see step 2.3) |

Install these first if you don't have them:
- **Python 3.14:** download it from [python.org](https://www.python.org/downloads/). On Windows, tick **"Add python.exe to PATH"** in the installer. Check it with `python --version`.
- **Git:** download it from [git-scm.com](https://git-scm.com/downloads). Check it with `git --version`.

## 2. Install

### 2.1 Get the code
```bash
git clone https://github.com/Vijaykalathiya/text-to-voice.git
cd text-to-voice
python -m venv .venv
```
Activate the virtual environment. Do this in **every new terminal** before you run the app:
| Shell | Command |
|---|---|
| PowerShell | `.\.venv\Scripts\Activate.ps1` |
| cmd | `.venv\Scripts\activate.bat` |
| Linux/macOS | `source .venv/bin/activate` |

Your prompt starts with `(.venv)` when it's active. If PowerShell says *"running scripts is disabled"*, run this once and try again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 2.2 Install Python packages (two commands, in this order)
```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps chatterbox-tts==0.1.7
```
The second command uses `--no-deps` on purpose. One of Chatterbox's declared dependencies cannot be built on Windows with Python 3.14, and everything it really needs is already in `requirements.txt`.

**Have an NVIDIA GPU?** Install the CUDA build of torch *before* step 2.2:
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```

### 2.3 Install FFmpeg (shared build)
On **Windows**:
1. Download a *shared* FFmpeg 7.x build, for example `ffmpeg-release-full-shared.7z` from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/).
2. Extract it and copy its `bin` folder into the project as `ffmpeg-shared\bin`. You should end up with `ffmpeg-shared\bin\ffmpeg.exe` and the `av*.dll` files next to it.

The app adds that folder to `PATH` by itself.

On **Linux/macOS**: `sudo apt install ffmpeg` or `brew install ffmpeg`.

### 2.4 Check it works
```bash
python app.py --help
```

## 3. Use it

### Option A: Playground (easiest)
```bash
python playground.py
```
Open http://127.0.0.1:7860 and go top to bottom:
1. **Transcript:** paste a video URL and click **Download + transcribe**. The transcript fills the text box. You can also skip this and type any text.
2. **Your voice:** upload or record a 6–10 s clip of your voice, or pick one from the `voices/` folder (`.wav .mp3 .m4a .mp4 .webm .ogg .flac .aac`).
3. **Tune:** pick a preset or move the sliders, click **Generate**, listen, and repeat until it sounds right. The previous take stays next to the new one, so you can compare them.
4. **Video:** click **Create video with the latest take**. You get the downloaded video with your voice as its soundtrack. The video loops, or is cut, to match the new speech length.

Every take is saved to `speech/playground/`, together with a `.json` of its settings.

### Option B: Narrate a script from the command line
```bash
python app.py --script scripts/sample.txt --voice voices/me.wav --lang en
```
The output goes to `speech/`.

### Option C: Re-voice a video from the command line
```bash
python app.py --url "https://www.instagram.com/reel/..." --voice voices/me.wav
```
This downloads the video to `downloads/` and writes the transcript to `transcripts/`. It then saves the speech in your voice to `speech/`, plus a new `.mp4` with that speech as the soundtrack. Leave out `--voice` and it clones the voice of the person in the video instead.

### Useful options
| Flag | What it does | Default |
|---|---|---|
| `--exaggeration` | Emotion intensity (0.25–2.0) | 0.5 |
| `--cfg-weight` | Pacing. Lower is slower and more expressive. | 0.5 |
| `--temperature` | Randomness | 0.8 |
| `--repetition-penalty` | Raise this if words repeat | 2.0 |
| `--seed` | Fixes the result so you get the same take again | random |
| `--no-verify` | Faster. Skips the Whisper check that re-generates garbled chunks. | off |
| `--no-clean` | Skips breath and noise removal | off |
| `--clean-only FILE.wav` | Only cleans up an existing WAV | |

Run `python app.py --help` for the full list.

## 4. Tips for a good clone
- Use **6–10 seconds of clean speech**: one speaker, no music, little room echo. Only roughly the first 10 seconds of a clip are used, so a longer clip doesn't help.
- Speak in the same style you want the output in (calm, excited, and so on).
- If the output sounds flat, raise `--exaggeration`. If it rushes, lower `--cfg-weight`.

## 5. Responsible use
- **Only clone voices you have permission to use**, such as your own or someone who has agreed. Do not use this to impersonate, deceive or defraud.
- Only download videos you have the right to use, and respect each platform's terms of service.
- Chatterbox adds an inaudible [Perth](https://github.com/resemble-ai/Perth) watermark to the audio it generates.

## 6. Troubleshooting
| Problem | Fix |
|---|---|
| `Could not load libtorchcodec` / DLL errors | FFmpeg *shared* DLLs are missing from `ffmpeg-shared\bin` (step 2.3) |
| `ffmpeg` not found | Same as above. On Linux/macOS, install FFmpeg. |
| `python` not found / wrong version | Reinstall Python with "Add to PATH" ticked, or use `py -3.14` instead of `python` |
| Port 7860 already in use | Another copy of the playground is running. Close it, or stop the process using that port. |
| First run seems stuck | It's downloading about 3 GB of models. Let it finish. |
| Words repeat or get cut off | Raise `--repetition-penalty` and keep verification on |

Found a bug? Open an issue with the command you ran and the full error output.

## License
[MIT](LICENSE). Third-party components keep their own licenses: Chatterbox (MIT), faster-whisper (MIT), yt-dlp (Unlicense), PyTorch (BSD-3), FFmpeg (LGPL/GPL, depending on the build you download; not bundled in this repo).
