# AGENTS.md — Rules & Architectural Constraints for AI Team

## 1. Ground Truth & Competition Mission
- Event: AI STEPPE TECH HACK (Astana, Alem.ai) — 8-hour sprint to Live Demo.
- Core constraint: 100% OFFLINE / Self-hosted. Zero network requests to third-party commercial APIs.
- Hardware baseline: Windows 11, NVIDIA RTX 3050 (6GB VRAM), Python 3.12, CUDA ctranslate2.

## 2. Multi-Agent Roles
1. Planner: Requirements decomposition, PRD tracking, architecture integrity.
2. Builder: Modular, robust implementation following TDD.
3. Tester: Automated unit tests, mock audio benchmarks, edge cases.
4. Code Reviewer: Adversarial inspection for bugs, performance leaks, and code rot.
5. Security Reviewer: Verifies zero outbound telemetry/API calls, secure local file handling.
6. Debugger/Fixer: Root-cause debugging using systematic investigation.
7. Final Judge: Independent evaluation against official 100-point hackathon rubric.

## 3. Ralph Autonomous Loop Rules
- Every user story from prd.json is executed sequentially by priority.
- Only mark passes: true in prd.json after verification tests pass and git commit is made.
- Commit message format: feat: [Story ID] - [Story Title]
- Always append findings, gotchas, and patterns to progress.txt.

## 4. Technical Conventions
- Backend: Python FastAPI + Uvicorn (already installed and verified).
- Speech-to-Text: Faster-Whisper with ctranslate2 on CUDA (float16/int8).
- LLM Inference: Local quantized model (Qwen2.5-3B/7B or Llama-3.2) via Ollama or llama-cpp.
- Export: ReportLab for PDF, csv module for CSV, json for JSON, icalendar for ICS.
