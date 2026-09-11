import os
import io
import pytest
import soundfile as sf
import numpy as np
from pathlib import Path
from fastapi.testclient import TestClient

from main import app
from core.transcriber import AudioTranscriber
from core.structurer import ProtocolStructurer, MeetingProtocol
from api.routes import current_session

client = TestClient(app)

def create_synthetic_silent_wav(tmp_path: Path, duration_s: float = 3.0, sr: int = 16000) -> Path:
    wav_path = tmp_path / 'test_silence.wav'
    samples = np.zeros(int(duration_s * sr), dtype=np.float32)
    sf.write(str(wav_path), samples, sr)
    return wav_path

def test_analyze_audio_energy_real_file():
    user_file = Path('uploads/9ee62b6c.wav')
    if user_file.exists():
        energy = AudioTranscriber.analyze_audio_energy(str(user_file))
        assert energy['is_silent'] is True
        assert energy['rms'] < 0.0003
        assert energy['duration'] > 30.0

def test_analyze_audio_energy_synthetic(tmp_path):
    wav_path = create_synthetic_silent_wav(tmp_path)
    energy = AudioTranscriber.analyze_audio_energy(str(wav_path))
    assert energy['is_silent'] is True
    assert energy['rms'] == 0.0
    assert energy['duration'] == 3.0

def test_transcribe_silent_audio_fast_return(tmp_path):
    wav_path = create_synthetic_silent_wav(tmp_path)
    transcriber = AudioTranscriber()
    result = transcriber.transcribe(str(wav_path))
    
    assert result['has_speech'] is False
    assert result['silence_detected'] is True
    assert result['text'] == ''
    assert len(result['segments']) == 0
    assert result['processing_time'] < 2.0  # Fast short-circuit without running heavy Whisper model

def test_api_transcribe_silent_audio(tmp_path):
    wav_path = create_synthetic_silent_wav(tmp_path)
    
    with open(wav_path, 'rb') as f:
        resp = client.post(
            '/api/transcribe',
            files={'file': ('silence.wav', f, 'audio/wav')},
            data={'num_speakers': 2}
        )
        
    assert resp.status_code == 200
    data = resp.json()
    assert data['has_speech'] is False
    assert 'Аудиожазбада анық сөз/сөйлеу анықталмады' in data['warning']
    assert len(data['segments']) == 0
    assert data['transcript'] == ''
    
    # Verify ZERO hallucinations in protocol
    protocol = data['protocol']
    assert len(protocol['decisions']) == 0
    assert len(protocol['action_items']) == 0
    assert len(protocol['topics']) == 0
    assert len(protocol['open_questions']) == 0
    assert len(protocol['risks_and_blockers']) == 0
    assert 'анық сөз/сөйлеу анықталмады' in protocol['executive_summary']

    # Test that exporting from silent session works cleanly
    pdf_resp = client.get('/api/export/pdf')
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers['content-type'] == 'application/pdf'

    csv_resp = client.get('/api/export/csv')
    assert csv_resp.status_code == 200

    json_resp = client.get('/api/export/json')
    assert json_resp.status_code == 200

    ics_resp = client.get('/api/export/ics')
    assert ics_resp.status_code == 200
