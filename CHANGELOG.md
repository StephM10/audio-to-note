# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-07

### Added
- **Self-evolving hotwords / glossary**:
  - Automatic diff-based learning from manual transcript edits (e.g., fixing `cohesion` to `cohesin` proposes `cohesion -> cohesin`, works offline with zero LLM required).
  - One-click AI term extraction (`✨ Suggest Terms` in Web GUI and `a2n suggest-hotwords <target>` in CLI) that skips terms already in your glossary.
  - Interactive confirmation card in Web GUI to review, edit, check/uncheck, and append deduplicated entries into `config/hotwords.local.txt`.
- **WSL2 ↔ Windows local LLM bridge**:
  - Shorthand Base URL normalization (`127.0.0.1:8080` or `http://127.0.0.1:8080` automatically normalizes to `http://127.0.0.1:8080/v1`).
  - Automatic WSL2 → Windows host IP fallback on connection errors plus fast connect timeouts (2.5–3s).
  - Optional Windows-host quick presets in Web GUI and WSL2 host reporting in `a2n doctor` (Quick Preset no longer forces a default).
- **Settings Prompt Templates manager**:
  - Lists all summary & polish prompts (`meeting_minutes`, `research_discussion`, `lecture_notes`, `transcript_polish`, and custom templates) in Settings with inline editing, creation (`+ New`), and one-click reset-to-default / delete (`DELETE /api/prompts/{id}`).
- **Reasoning/thinking model support & user-configurable `max_tokens`**:
  - Exposed `Max Output Tokens` in both the main LLM panel and Settings modal (`llm.max_tokens`), as well as `--max-tokens` in `a2n suggest-hotwords`.
  - Strips `<think>...</think>` blocks during JSON parsing and surfaces a clear message if a thinking model exhausts `max_tokens` inside `reasoning_content`.

### Fixed
- Batch speaker rename (`SPEAKER_00 -> Alice`) now updates the default `Edit Segments` view immediately, supports pressing `Enter` to apply, and stays compatible with per-segment manual edits.

## [0.1.0] - 2026-11-25

### Added
- Modular 5-stage pipeline (`audio-to-note`): Audio Prep -> ASR -> Speaker Diarization -> Optional LLM Polish -> LLM Summarization.
- Pluggable ASR providers: `openai_compat`, `crispasr` (VibeVoice Q4), `audio_cpp` (VibeVoice Q8), `vibeasr_cpp` (BitNet CPU), `faster_whisper` (optional), and custom `command`.
- Pluggable speaker diarization: `none` (ASR labels), `sherpa_onnx` (local ONNX, no HF token required), `pyannote` (local high-accuracy), and custom `command`.
- Universal OpenAI-compatible LLM provider (works with vLLM, llama-server, Ollama, LM Studio, OpenAI, DeepSeek, Gemini, OpenRouter) plus optional local `llama-cli`.
- Automatic map-reduce summarization for long recordings exceeding context budget.
- Editable hotwords/glossary (`#` comments ignored, supports `wrong -> right` rules and notes) shared across ASR and LLM stages.
- Built-in editable prompt presets (`meeting_minutes`, `research_discussion`, `lecture_notes`, `transcript_polish`).
- Click + Rich CLI (`run`, `transcribe`, `summarize`, `serve`, `doctor`, `init`).
- FastAPI + zero-build local Web GUI with drag-and-drop upload, local file browser, live SSE progress/streaming, inline speaker renaming, per-segment speaker/text & Markdown transcript editing, and one-click re-summarization.
- GitHub Actions CI (`ruff` + `pytest`) and tag-triggered Release workflow.
