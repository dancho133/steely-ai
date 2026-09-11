"""HTTP API for the local STEELY AI meeting workflow."""
from __future__ import annotations

import shutil
import threading
import time
import uuid
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from core.config import EXPORTS_DIR, SAMPLES_DIR, UPLOAD_DIR, settings
from core.diarizer import SpeakerDiarizer
from core.exporter import MeetingExporter
from core.rag_chat import MeetingRAGChat
from core.structurer import ActionItem, InvalidProtocolResponse, LocalLLMUnavailable, MeetingProtocol, ProtocolStructurer
from core.transcriber import AudioTranscriber

router = APIRouter()
_transcriber: Optional[AudioTranscriber] = None
_state_lock = threading.Lock()
_jobs: Dict[str, Dict[str, Any]] = {}
_active_job_id: Optional[str] = None

diarizer = SpeakerDiarizer()
structurer = ProtocolStructurer(api_base=settings.LLM_API_BASE, model=settings.LLM_MODEL)
exporter = MeetingExporter(exports_dir=EXPORTS_DIR)
rag_chat = MeetingRAGChat(api_base=settings.LLM_API_BASE, model=settings.LLM_MODEL, embedding_model=settings.EMBEDDING_MODEL)
current_session: Dict[str, Any] = {'id': None, 'audio_path': None, 'transcript_data': None, 'protocol': None}


class TranscriptRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500_000)
    language: str = 'auto'
    output_language: str = 'auto'
    meeting_date: Optional[str] = None


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10_000)
    session_id: Optional[str] = None
    answer_language: Optional[str] = None
    language: Optional[str] = None


class RenameSpeakerRequest(BaseModel):
    old_name: str
    new_name: str
    session_id: Optional[str] = None


class UpdateActionItemRequest(BaseModel):
    items: List[ActionItem]
    session_id: Optional[str] = None


def get_transcriber() -> AudioTranscriber:
    global _transcriber
    if _transcriber is None:
        _transcriber = AudioTranscriber()
    return _transcriber


def _validate_language(language: str) -> str:
    if language not in settings.SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=422, detail=f'Unsupported language. Use one of: {sorted(settings.SUPPORTED_LANGUAGES)}')
    return language


def _segment_text(text: str) -> List[Dict[str, Any]]:
    # Text input has no ASR segments. Sentence-sized blocks give the local
    # model usable, verifiable source ids without inventing timestamps.
    chunks = [sentence.strip() for line in text.splitlines() for sentence in re.split(r'(?<=[.!?])\s+', line) if sentence.strip()]
    if not chunks:
        chunks = [text.strip()]
    return [{'id': index, 'start': 0.0, 'end': 0.0, 'speaker': 'Speaker 1', 'text': chunk} for index, chunk in enumerate(chunks)]


def _public_job(job: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in job.items() if key not in {'audio_path', 'transcript_text', 'started_perf'}}


def _finish_job(job_id: str, transcription: Dict[str, Any], audio_path: Optional[str], output_language: str, meeting_date: Optional[str], num_speakers: int = 0) -> None:
    global _active_job_id
    with _state_lock:
        started = _jobs.get(job_id, {}).get('started_perf', time.perf_counter())
    try:
        with _state_lock:
            _jobs[job_id]['stage'] = 'structuring'
        segments = transcription.get('segments', [])
        if audio_path and segments:
            print(f'[_finish_job] Starting diarization on {len(segments)} segments...')
            segments = diarizer.diarize(audio_path, segments, num_speakers=num_speakers)
            transcription['segments'] = segments
            print(f'[_finish_job] Diarization finished.')
        # Free GPU VRAM from Whisper before heavy Ollama inference
        AudioTranscriber.unload_all()
        has_speech = bool(transcription.get('has_speech', bool(segments)))
        warning_msg = None
        if not has_speech or transcription.get('silence_detected'):
            warning_msg = 'Аудиожазбада анық сөз/сөйлеу анықталмады. Запись содержит тишину или фоновый шум.'
            protocol = structurer.create_empty_protocol(output_language)
        else:
            print(f'[_finish_job] Starting LLM structuring for language={output_language}...')
            t_llm = time.perf_counter()
            protocol = structurer.process(transcription.get('text', ''), segments, output_language, meeting_date)
            print(f'[_finish_job] LLM structuring finished in {time.perf_counter() - t_llm:.2f}s.')
        with _state_lock:
            _jobs[job_id]['stage'] = 'indexing'
        print('[_finish_job] Starting RAG indexing...')
        rag_chat.index_transcript(segments, summary=protocol.executive_summary, full_text=transcription.get('text', ''))
        print('[_finish_job] RAG indexing completed.')
        with _state_lock:
            current_session.update({'id': job_id, 'audio_path': audio_path, 'transcript_data': transcription, 'protocol': protocol})
            _jobs[job_id].update({'stage': 'done', 'session_id': job_id, 'has_speech': has_speech, 'meta': {**{key: transcription.get(key) for key in ('duration', 'processing_time', 'speedup_ratio', 'language', 'device_used', 'compute_type')}, 'total_processing_time': round(time.perf_counter() - started, 2)}, 'transcript': transcription.get('text', ''), 'segments': segments, 'protocol': protocol.model_dump(), 'warning': warning_msg})
    except LocalLLMUnavailable as exc:
        with _state_lock:
            _jobs[job_id].update({'stage': 'error', 'error': {'code': 'local_llm_unavailable', 'message': str(exc)}, 'transcript': transcription.get('text', ''), 'segments': transcription.get('segments', [])})
    except InvalidProtocolResponse as exc:
        with _state_lock:
            _jobs[job_id].update({'stage': 'error', 'error': {'code': 'invalid_llm_response', 'message': str(exc)}, 'transcript': transcription.get('text', ''), 'segments': transcription.get('segments', [])})
    except Exception as exc:
        with _state_lock:
            _jobs[job_id].update({'stage': 'error', 'error': {'code': 'processing_failed', 'message': str(exc)}})
    finally:
        with _state_lock:
            _active_job_id = None


def _audio_worker(job_id: str, audio_path: str, language: str, output_language: str, meeting_date: Optional[str], num_speakers: int) -> None:
    try:
        with _state_lock:
            _jobs[job_id]['stage'] = 'transcribing'
        print(f'[_audio_worker] Starting transcribe for job {job_id}...')
        t0 = time.perf_counter()
        transcription = get_transcriber().transcribe(audio_path, language=None if language == 'auto' else language)
        print(f'[_audio_worker] Transcribe completed in {time.perf_counter() - t0:.2f}s. Calling _finish_job...')
        _finish_job(job_id, transcription, audio_path, output_language, meeting_date, num_speakers)
        print(f'[_audio_worker] _finish_job completed!')
    except Exception as exc:
        print(f'[_audio_worker] Exception during processing: {exc}')
        global _active_job_id
        with _state_lock:
            _jobs[job_id].update({'stage': 'error', 'error': {'code': 'transcription_failed', 'message': str(exc)}})
            _active_job_id = None


def _start_job(kind: str, **extra: Any) -> str:
    global _active_job_id
    with _state_lock:
        if _active_job_id is not None:
            raise HTTPException(status_code=409, detail='Another meeting is still processing.')
        job_id = str(uuid.uuid4())
        _active_job_id = job_id
        _jobs[job_id] = {'job_id': job_id, 'kind': kind, 'stage': 'validating', 'error': None, 'created_at': time.time(), 'started_perf': time.perf_counter(), **extra}
        return job_id


@router.get('/status')
def get_status() -> Dict[str, Any]:
    try:
        import ctranslate2
        cuda_count = ctranslate2.get_cuda_device_count()
    except Exception:
        cuda_count = 0
    transcriber = _transcriber
    llm_ready = structurer.check_llm_available()
    embed_ready = rag_chat.check_embedding_available()
    return {
        'project': settings.PROJECT_NAME,
        'version': settings.VERSION,
        'whisper_model': settings.WHISPER_MODEL,
        'device_used': transcriber.device_used if transcriber else 'not_loaded',
        'compute_type': transcriber.compute_type_used if transcriber else 'not_loaded',
        'cuda_available': cuda_count > 0,
        'cuda_device_count': cuda_count,
        'llm_available': llm_ready,
        'llm': {'model': settings.LLM_MODEL, 'available': llm_ready},
        'embeddings': {'model': settings.EMBEDDING_MODEL, 'available': embed_ready},
        'active_job_id': _active_job_id,
        'has_active_session': current_session['id'] is not None,
        'build': {'commit': _build_commit(), 'pid': __import__('os').getpid()},
    }


def _build_commit() -> str:
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=Path(__file__).resolve().parent.parent, text=True, timeout=2).strip()
    except Exception:
        return 'unknown'


@router.post('/transcribe', status_code=202)
async def process_audio(file: Optional[UploadFile] = File(None), use_sample: Optional[str] = Form(None), num_speakers: int = Form(0), language: str = Form('auto'), output_language: str = Form('auto'), meeting_date: Optional[str] = Form(None)) -> Dict[str, Any]:
    _validate_language(language)
    _validate_language(output_language)
    job_id = _start_job('audio')
    try:
        if use_sample:
            allowed = {'demo_meeting.mp3', 'demo_meeting_2min.mp3'}
            if use_sample not in allowed:
                raise HTTPException(status_code=404, detail='Unknown demo sample.')
            audio = SAMPLES_DIR / use_sample
            if not audio.exists():
                raise HTTPException(status_code=404, detail='Demo sample is not installed.')
            audio_path = str(audio)
        elif file:
            extension = Path(file.filename or '').suffix.lower()
            if extension not in settings.SUPPORTED_AUDIO_EXTENSIONS:
                raise HTTPException(status_code=415, detail='Supported audio formats: MP3, WAV, M4A.')
            destination = UPLOAD_DIR / f'{job_id}{extension}'
            written = 0
            with destination.open('wb') as output:
                while chunk := await file.read(1024 * 1024):
                    written += len(chunk)
                    if written > settings.MAX_UPLOAD_BYTES:
                        output.close()
                        destination.unlink(missing_ok=True)
                        raise HTTPException(status_code=413, detail='Audio file exceeds 100 MiB.')
                    output.write(chunk)
            audio_path = str(destination)
        else:
            raise HTTPException(status_code=400, detail='Provide an audio file or an approved demo sample.')
        thread = threading.Thread(target=_audio_worker, args=(job_id, audio_path, language, output_language, meeting_date, num_speakers), daemon=True)
        thread.start()
        return {'job_id': job_id, 'stage': 'validating'}
    except Exception:
        with _state_lock:
            global _active_job_id
            _active_job_id = None
            _jobs.pop(job_id, None)
        raise


@router.post('/transcript', status_code=202)
def process_transcript(request: TranscriptRequest) -> Dict[str, Any]:
    _validate_language(request.language)
    _validate_language(request.output_language)
    job_id = _start_job('text')
    text = request.text.strip()
    segments = _segment_text(text)
    transcription = {'text': text, 'segments': segments, 'has_speech': bool(text), 'duration': 0.0, 'processing_time': 0.0, 'speedup_ratio': 1.0, 'language': request.language, 'device_used': 'not_applicable', 'compute_type': 'not_applicable'}
    threading.Thread(target=_finish_job, args=(job_id, transcription, None, request.output_language, request.meeting_date), daemon=True).start()
    return {'job_id': job_id, 'stage': 'validating'}


@router.get('/jobs/{job_id}')
def get_job(job_id: str) -> Dict[str, Any]:
    with _state_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail='Unknown job.')
        return _public_job(job)


def _require_session(session_id: Optional[str]) -> None:
    if not current_session['id'] or (session_id is not None and session_id != current_session['id']):
        raise HTTPException(status_code=409, detail='The requested meeting session is not current.')


@router.post('/rename-speaker')
def rename_speaker(request: RenameSpeakerRequest) -> Dict[str, Any]:
    _require_session(request.session_id)
    if not current_session['transcript_data'] or not current_session['protocol']:
        raise HTTPException(status_code=400, detail='No completed meeting is available.')
    for segment in current_session['transcript_data']['segments']:
        if segment.get('speaker') == request.old_name.strip():
            segment['speaker'] = request.new_name.strip()
    for item in current_session['protocol'].action_items:
        if item.assignee == request.old_name.strip():
            item.assignee = request.new_name.strip()
    rag_chat.index_transcript(current_session['transcript_data']['segments'], summary=current_session['protocol'].executive_summary, full_text=current_session['transcript_data'].get('text', ''))
    return {'success': True, 'segments': current_session['transcript_data']['segments'], 'protocol': current_session['protocol'].model_dump()}


@router.patch('/action-items')
def update_action_items(request: UpdateActionItemRequest) -> Dict[str, Any]:
    _require_session(request.session_id)
    if not current_session['protocol']:
        raise HTTPException(status_code=400, detail='No completed meeting is available.')
    current_session['protocol'].action_items = request.items
    return {'success': True, 'protocol': current_session['protocol'].model_dump()}


@router.post('/chat')
def chat_with_meeting(request: ChatRequest) -> Dict[str, Any]:
    _require_session(request.session_id)
    if not current_session['transcript_data']:
        raise HTTPException(status_code=400, detail='No meeting transcript available.')
    requested_language = request.answer_language or request.language
    if requested_language is not None:
        _validate_language(requested_language)
        if requested_language == 'auto':
            requested_language = None
    return rag_chat.answer_query(request.query, requested_language)


@router.get('/export/{export_format}')
def export_results(export_format: str, session_id: Optional[str] = None):
    _require_session(session_id)
    protocol: Optional[MeetingProtocol] = current_session['protocol']
    if protocol is None:
        raise HTTPException(status_code=400, detail='No completed meeting protocol available.')
    prefix = f"meeting_{current_session['id']}"
    formats = {'pdf': ('export_pdf', 'application/pdf', f'{prefix}.pdf'), 'csv': ('export_csv', 'text/csv', f'{prefix}_tasks.csv'), 'json': ('export_json', 'application/json', f'{prefix}.json'), 'ics': ('export_ics', 'text/calendar', f'{prefix}_calendar.ics'), 'xlsx': ('export_xlsx', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', f'{prefix}.xlsx'), 'md': ('export_markdown', 'text/markdown', f'{prefix}.md')}
    if export_format.lower() not in formats:
        raise HTTPException(status_code=400, detail=f"Supported formats: {', '.join(formats)}")
    method_name, media_type, filename = formats[export_format.lower()]
    method = getattr(exporter, method_name, None)
    if method is None:
        raise HTTPException(status_code=501, detail=f'{export_format.upper()} export is not installed yet.')
    requires_transcript = {'export_json', 'export_xlsx', 'export_markdown'}
    path = method(protocol, current_session['transcript_data'], filename_prefix=prefix) if method_name in requires_transcript else method(protocol, filename_prefix=prefix)
    return FileResponse(path, media_type=media_type, filename=filename)
