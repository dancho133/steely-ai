# STEELY AI

<p align="center"><img src="static/steely-mark-v1.png" width="96" alt="STEELY AI logo"></p>
<p align="center"><strong>Audio → Transcript → Protocol → Answers with sources</strong><br>Local meeting intelligence · FastAPI · Faster-Whisper · Ollama</p>

> **Experimental prototype / preservation snapshot, September 2026.** The repository preserves work in progress. Long-recording protocol generation and multilingual accuracy are not accepted as verified. Availability of local models is not proof of output quality. This repository is not a hosted inference service.

## Restore the complete working snapshot

The private release `preservation-2026-09-11` contains the original project including Git history, uncommitted changes, recordings and generated exports. Download the ZIP together with `SHA256SUMS.txt` and `snapshot-manifest.json`; verify SHA-256 before extracting. Model weights, shared Python installations, and Antigravity history are not included in this project ZIP. Install/preload dependencies and models separately before attempting offline operation.

Known limitations from the last observed development run: ASR took 297.58 seconds for a 395.62-second recording; protocol generation returned truncated JSON. The later chunking change has not passed a complete audio-to-protocol acceptance run. Chunk summary merging also requires review for coverage and conflicting decisions. Earlier optimistic reports in Git history are historical, not current acceptance evidence.

STEELY AI turns a local meeting recording or pasted transcript into a meeting protocol, action items, cited answers, and downloadable reports. It is built for the AI STEPPE TECH HACK Meeting Intelligence track and is intended to keep the processing path on the demo laptop.

## What is implemented

- Audio transcription through Faster-Whisper and text-transcript input.
- Structured protocol: executive summary, decisions, topics, open questions, action items, and risks.
- Local RAG chat over the current meeting.
- Exports from one protocol snapshot: PDF, XLSX, Markdown, CSV, JSON, and ICS.
- Calendar export creates `VTODO` items only when an action item has an exact ISO deadline (`YYYY-MM-DD`). Relative dates such as “tomorrow” are deliberately omitted.

Results depend on the local models, audio quality, and the actual meeting content. The app must show model failures or missing evidence plainly; it must not present heuristics or preparation material as an LLM result.

## Local launch

The project expects Windows, Python, locally cached Faster-Whisper model files, and a local Ollama service if LLM protocol generation and semantic search are enabled. The launch flow does not download models or packages.

1. Start the local Ollama service and make sure the selected model is already available.
2. From this directory, run:

   ```bat
   start_local.cmd
   ```

   It sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `OLLAMA_NO_CLOUD=1`, checks local Python packages and directories, then starts the app at [http://127.0.0.1:8000](http://127.0.0.1:8000).

3. To inspect readiness without starting the server:

   ```bat
   python check_local.py
   ```

The readiness check only probes `127.0.0.1:11434`; it never accesses a remote service. A reachable Ollama port confirms only that the local service is running. It does not prove that a particular model is installed or that output quality is acceptable.

## Export behavior

| Format | Contents |
| --- | --- |
| PDF | Printable draft protocol, Unicode-capable font where available, escaped transcript content |
| XLSX | `Обзор`, `Задачи`, and `Транскрипт` sheets, header filters and frozen headers |
| Markdown | Readable protocol and transcript timestamps |
| CSV | UTF-8 BOM action-item table with spreadsheet-formula escaping |
| JSON | Protocol, transcription metadata, and source segments |
| ICS | RFC 5545 `VTODO` records with exact ISO due dates only |

## Verification

Run the focused export checks:

```bat
python -m pytest -o pythonpath=. tests/test_exporter.py tests/test_offline_isolation.py -v
```

These checks validate file creation, Unicode PDF output, formula-safe CSV values, real XLSX structure, Markdown output, safe calendar rules, and that the exporter itself makes no outbound requests. They do not establish transcription accuracy, five-language quality, GPU speed, full browser offline behavior, or LLM truthfulness. Validate those separately with real representative audio before a demo.

## Demo materials

The one-slide structure and two-minute script are in [docs/pitch.md](docs/pitch.md). Replace every bracketed measurement and team placeholder with data measured during the final rehearsal.

## Project layout

```text
core/          Processing, structuring, RAG, and export modules
api/           FastAPI routes
static/        Browser interface
tests/         Automated checks
docs/pitch.md  One-slide content and two-minute demo script
```
