import os
import shutil
import uuid
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from core.config import settings, UPLOAD_DIR, EXPORTS_DIR, SAMPLES_DIR
from core.transcriber import AudioTranscriber
from core.diarizer import SpeakerDiarizer
from core.structurer import ProtocolStructurer, MeetingProtocol, ActionItem
from core.exporter import MeetingExporter
from core.rag_chat import MeetingRAGChat

router = APIRouter()

_transcriber = None

def get_transcriber() -> AudioTranscriber:
    global _transcriber
    if _transcriber is None:
        _transcriber = AudioTranscriber()
    return _transcriber

diarizer = SpeakerDiarizer()
structurer = ProtocolStructurer(api_base=settings.LLM_API_BASE, model=settings.LLM_MODEL)
exporter = MeetingExporter(exports_dir=EXPORTS_DIR)
rag_chat = MeetingRAGChat(api_base=settings.LLM_API_BASE, model=settings.LLM_MODEL)

# Current meeting state
current_session: Dict[str, Any] = {
    'id': None,
    'audio_path': None,
    'transcript_data': None,
    'protocol': None
}

class ChatRequest(BaseModel):
    query: str

class RenameSpeakerRequest(BaseModel):
    old_name: str
    new_name: str

class UpdateActionItemRequest(BaseModel):
    items: List[ActionItem]

@router.get('/status')
def get_status():
    import ctranslate2
    dev = _transcriber.device_used if _transcriber else 'ready'
    ct = _transcriber.compute_type_used if _transcriber else 'ready'
    cuda_count = 0
    try:
        cuda_count = ctranslate2.get_cuda_device_count()
    except Exception:
        pass
    return {
        'project': settings.PROJECT_NAME,
        'version': settings.VERSION,
        'whisper_model': settings.WHISPER_MODEL,
        'device_used': dev,
        'compute_type': ct,
        'cuda_available': cuda_count > 0,
        'cuda_device_count': cuda_count,
        'llm_available': structurer.check_llm_available(),
        'has_active_session': current_session['id'] is not None
    }

@router.post('/transcribe')
async def process_audio(
    file: Optional[UploadFile] = File(None),
    use_sample: Optional[str] = Form(None),
    num_speakers: int = Form(0)
):
    session_id = str(uuid.uuid4())[:8]
    
    if use_sample:
        sample_path = SAMPLES_DIR / use_sample
        if not sample_path.exists():
            sample_path = SAMPLES_DIR / 'demo_meeting_2min.mp3'
        if not sample_path.exists():
            sample_path = SAMPLES_DIR / 'demo_meeting.mp3'
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail='Sample file not found')
        audio_path = str(sample_path)
    elif file:
        file_ext = Path(file.filename).suffix or '.wav'
        saved_file = UPLOAD_DIR / f'{session_id}{file_ext}'
        with open(saved_file, 'wb') as f:
            shutil.copyfileobj(file.file, f)
        audio_path = str(saved_file)
    else:
        raise HTTPException(status_code=400, detail='No audio file or sample provided')

    # Step 1: Transcribe (Lazy loads model on first use)
    engine = get_transcriber()
    transcription = engine.transcribe(audio_path)
    has_speech = transcription.get('has_speech', False) and len(transcription.get('segments', [])) > 0

    if not has_speech:
        segments = []
        transcription['segments'] = []
        transcription['text'] = ''
        rag_chat.index_transcript([])
        protocol = structurer.create_empty_protocol()
    else:
        # Step 2: Diarize with automatic speaker detection
        segments = diarizer.diarize(audio_path, transcription['segments'], num_speakers=num_speakers)
        transcription['segments'] = segments

        # Step 3: Generate Structured Protocol
        protocol = structurer.process(transcription['text'], segments)

        # Step 4: Index for RAG Chat with segments, executive summary and full transcript
        rag_chat.index_transcript(
            segments,
            summary=protocol.executive_summary if protocol else '',
            full_text=transcription['text']
        )

    # Save session
    current_session['id'] = session_id
    current_session['audio_path'] = audio_path
    current_session['transcript_data'] = transcription
    current_session['protocol'] = protocol

    warning_msg = None if has_speech else 'Аудиожазбада анық сөз/сөйлеу анықталмады. Дыбыс тым тыныш немесе сөз жоқ.'

    return {
        'session_id': session_id,
        'has_speech': has_speech,
        'warning': warning_msg,
        'meta': {
            'duration': transcription['duration'],
            'processing_time': transcription['processing_time'],
            'speedup_ratio': transcription['speedup_ratio'],
            'language': transcription.get('language') or 'N/A',
            'device_used': transcription['device_used']
        },
        'transcript': transcription['text'],
        'segments': segments,
        'protocol': protocol.model_dump()
    }

@router.post('/rename-speaker')
def rename_speaker(req: RenameSpeakerRequest):
    if not current_session['transcript_data'] or not current_session['protocol']:
        raise HTTPException(status_code=400, detail='No active meeting session')

    old = req.old_name.strip()
    new = req.new_name.strip()

    # Update segments
    for s in current_session['transcript_data']['segments']:
        if s.get('speaker') == old:
            s['speaker'] = new

    # Reindex RAG
    rag_chat.index_transcript(
        current_session['transcript_data']['segments'],
        summary=current_session['protocol'].executive_summary if current_session['protocol'] else '',
        full_text=current_session['transcript_data'].get('text', '')
    )

    # Update action items
    for item in current_session['protocol'].action_items:
        if item.assignee == old:
            item.assignee = new

    return {
        'success': True,
        'segments': current_session['transcript_data']['segments'],
        'protocol': current_session['protocol'].model_dump()
    }

@router.post('/chat')
def chat_with_meeting(req: ChatRequest):
    if not current_session['transcript_data']:
        raise HTTPException(status_code=400, detail='No meeting transcript available to chat with')
    return rag_chat.answer_query(req.query)

@router.get('/export/{export_format}')
def export_results(export_format: str):
    if not current_session['protocol']:
        raise HTTPException(status_code=400, detail='No meeting protocol available to export')

    protocol: MeetingProtocol = current_session['protocol']
    raw_meta = current_session['transcript_data']
    session_id = current_session.get('id') or 'report'
    prefix = f'meeting_{session_id}'

    fmt = export_format.lower()
    if fmt == 'pdf':
        path = exporter.export_pdf(protocol, filename_prefix=prefix)
        return FileResponse(path, media_type='application/pdf', filename=f'{prefix}.pdf')
    elif fmt == 'csv':
        path = exporter.export_csv(protocol, filename_prefix=prefix)
        return FileResponse(path, media_type='text/csv', filename=f'{prefix}_tasks.csv')
    elif fmt == 'json':
        path = exporter.export_json(protocol, raw_meta, filename_prefix=prefix)
        return FileResponse(path, media_type='application/json', filename=f'{prefix}.json')
    elif fmt == 'ics':
        path = exporter.export_ics(protocol, filename_prefix=prefix)
        return FileResponse(path, media_type='text/calendar', filename=f'{prefix}_calendar.ics')
    else:
        raise HTTPException(status_code=400, detail='Supported formats: pdf, csv, json, ics')