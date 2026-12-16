# InstCancel

[中文使用说明](README.md) · [Releases](https://github.com/Axolyz/instcancel/releases) · [PyPI](https://pypi.org/project/instcancel/) · [MIT](LICENSE)

Extract a vocal track using the matching instrumental. Give InstCancel a song and its official instrumental or off-vocal version to get a stereo WAV on the original timeline. InstCancel aligns the instrumental to a fraction of a sample, estimates how its level and tone changed in the mix, and subtracts it. It runs locally on the CPU without model downloads.

Use the result as a starting point for vocal isolation, transcription or further separation. Harmonies, reverb and instruments missing from the reference can remain in the output. Sounds shared by both recordings may be removed.

## Start with a matching pair

Use the **same recording, arrangement and edit**. A radio edit and an album instrumental need editing first. Prefer lossless sources. Both inputs must be at least two seconds long.

### Windows x64

Download [instcancel-windows-x86_64.exe](https://github.com/Axolyz/instcancel/releases/download/v0.1.2/instcancel-windows-x86_64.exe). Python and Gum are included. A Gum installation on PATH takes priority. Use --gum-version to check. Install FFmpeg separately, then reopen PowerShell in the folder containing the EXE.

```powershell
winget install --id Gyan.FFmpeg -e
```

```powershell
ffmpeg -version
ffprobe -version
.\instcancel-windows-x86_64.exe "Full Mix.flac" "Instrumental.flac" -o lead.wav --review
Start-Process .\lead.review\index.html
```

Run the EXE without arguments in a terminal to use Gum. The executable is unsigned. Compare `Get-FileHash .\instcancel-windows-x86_64.exe` with the release's SHA256SUMS before running.

### Python on all platforms

Install Python 3.11+ and put FFmpeg and ffprobe on your PATH. With [uv](https://docs.astral.sh/uv/), install the wheel in an isolated environment.

```sh
uv tool install instcancel
instcancel --version
instcancel mix.flac instrumental.flac --analyze --json
instcancel mix.flac instrumental.flac -o residual.wav --review
```

Alternatively, run `python -m pip install .` from the repository root in a virtual environment. On macOS, `brew install ffmpeg gum` supplies the audio tools and the optional [Gum](https://github.com/charmbracelet/gum) picker. Start the picker with `instcancel` in a terminal. Command help is bilingual. The picker, review page and error messages are in Chinese.

Output is a stereo float32 WAV at the mix's sample rate and decoded frame count. The mix timeline stays fixed. Peaks over 0.97 trigger whole-track attenuation reported as `peak_gain`. Existing files are never overwritten. Allow memory for full-track decoding. Linux and macOS outputs require hard links. Windows uses a same-volume rename.

## Listen before tuning

Open `residual.review/index.html` locally. Switch between the mix, aligned reference, A and B at the same position, or play A followed by B. Listen for consonants, breaths and stereo backing vocals as well as leftover instruments. Clips share one gain per group. Keep the folder together.

**B** uses your settings. **A** uses standard settings with the same alignment. When B is already standard, A uses only the local estimator. Review renders an extra comparison. Lower residual correlation can also reflect lost vocal content. Reports contain local paths and audio excerpts. Inspect them before sharing.

| If you hear | Try one change at a time |
| --- | --- |
| A kick or a rapidly changing backing level | `--multiscale` combines three time windows |
| Different attenuation in the bass and treble | `--multiband` tracks relative gains in up to seven bands |
| Pumping under a centered lead with stereo compression | `--side-guide 1` uses the Side channel for supporting evidence |
| Stable leakage across neighboring windows | `--refinement 0.5` applies a bounded correction |
| Lost syllables or backing vocals | Stay in standard mode and compare `--profile-strength 0` |
| Remaining backing louder than you can accept | `--mode aggressive` adds suppression that may damage the voice |

All these changes are opt-in. CLI flags override [TOML](experiment.toml). A saved fit stores alignment, reference calibration, frequency response and editable gain curves. Replay checks hashes of both decoded inputs and recomputes local coefficients. Keep the original files.

```sh
instcancel mix.flac instrumental.flac --config experiment.toml --save-fit trial.fit.json --review -o trial.wav
instcancel mix.flac instrumental.flac --load-fit trial.fit.json --mode aggressive -o suppressed.wav
```

## How it works

1. Active seconds vote for offset and polarity. Broadband phase agreement refines the delay within ±4 samples. Stable high-similarity passages can share a single estimate. Otherwise the delay follows reliable windows. No time stretching or structural edits are attempted.
2. Up to 48 similar passages provide a Mid/Side frequency response. A fixed level correction requires at least three windows with similarity ≥0.97. At least three and 75% of these windows must agree within 0.5 dB of the median. The correction must differ from unity by at least 1 dB and fall within the linear range 0.25–4. Unreliable calibration leaves the reference unchanged.
3. A robust local complex fit follows changes over time. A trusted response, broadband gain and any requested band or Side observations contribute to one transfer estimate. Without a reliable profile, the local fit remains available. Each bin is rendered once as `mix − transfer × calibrated_reference`. Optional suppression follows subtraction.

See [alignment and rendering](src/instcancel/engine.py), [coefficient estimation](src/instcancel/transfer.py) and [diagnostics](src/instcancel/review.py).

## Troubleshooting and automation

**Why was a pair rejected?** Check the edit points first. The default coarse shift limit is ±50 ms. For a known short shift, set `--max-offset-ms` from 0 to 1000. Zero locks the integer shift. Fine adjustment remains active. Correct large offsets or splices upstream. Repeated beats and sparse signals can give misleading matches.

**Why is there still music in the chorus?** A constant level difference and a compressor reacting to the lead need different corrections. Check `reference_gain` in the render JSON for the former. Compare multiband and Side guidance for the latter. Clipping and independent mastering can make perfect cancellation impossible.

**Can I measure vocal quality?** With a known, time- and level-matched target, add `--lead-reference lead.wav --review`. Otherwise use the report to locate problems and listen. Alignment coverage alone cannot establish separation quality.

**How do I process several songs?** Run `instcancel --batch pairs.json --json` with paths relative to the manifest. Each job returns its own status. Output paths are optional with `--analyze`.

```json
[
  {"mix":"mix.flac","instrumental":"instrumental.flac","output":"out/lead.wav"}
]
```

Exit codes are 0 for success, 1 for file or processing errors, 2 for invalid arguments or manifests, 3 for mismatches and 130 for cancellation. A mismatch takes priority over file errors in batch mode.

## Development

```sh
uv sync --locked --python 3.12
uv run ruff check src tests
uv run ruff format --check src tests
uv run python -m unittest discover -s tests -v
uv build
```

Two optional regression tests skip when local music is absent. The [test notes](README.md#本机回归样本) list source pages and filenames. No songs are distributed. For a bug report include the version, command, redacted JSON and affected timestamps. Share only material you have permission to distribute.
