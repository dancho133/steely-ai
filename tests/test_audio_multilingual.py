"""Verification of audio pipeline across formats (MP3, WAV, M4A) and multilingual coverage."""
from pathlib import Path
from core.transcriber import AudioTranscriber
from core.structurer import ProtocolStructurer
from core.rag_chat import MeetingRAGChat

def test_audio_pipeline_formats():
    transcriber = AudioTranscriber()
    formats = {
        'wav': 'samples/demo_speech.wav',
        'm4a': 'samples/demo_speech.m4a',
        'mp3': 'samples/demo_speech.mp3',
    }
    
    for fmt, rel_path in formats.items():
        audio_path = Path(rel_path)
        assert audio_path.exists(), f"Sample {rel_path} does not exist"
        res = transcriber.transcribe(str(audio_path))
        assert res['has_speech'] is True
        assert res['duration'] > 0
        assert len(res['segments']) > 0
        assert len(res['text']) > 0
        assert res['device_used'] in ('cuda', 'cpu')

def test_multilingual_language_detection():
    cases = [
        ('kk', 'Біздің маркетингке арналған жалпы бюджетіміз 5 миллион теңгені құрайды.'),
        ('ru', 'Команда согласовала бюджет в размере пяти миллионов тенге.'),
        ('en', 'The project kickoff meeting is scheduled for next Monday at nine.'),
        ('uk', 'Ми погодили план впровадження нової системи для компанії.'),
        ('tr', 'Gelecek haftaki toplantı için bütçe raporunu hazırlayın.'),
    ]
    for lang, text in cases:
        detected = MeetingRAGChat.detect_language(text)
        assert detected == lang, f"Expected {lang}, detected {detected} for text"

def test_multilingual_structuring():
    structurer = ProtocolStructurer()
    cases = [
        ('kk', [{'id': 0, 'start': 0.0, 'end': 5.0, 'speaker': 'Спикер 1', 'text': 'Қайырлы күн! Бүгін біз жоба бюджетін бекіттік. 5 миллион теңге бөлінді.'}]),
        ('en', [{'id': 0, 'start': 0.0, 'end': 5.0, 'speaker': 'Alice', 'text': 'Good morning. We agreed to launch the beta release on 2026-10-01.'}]),
    ]
    for lang, segments in cases:
        transcript = segments[0]['text']
        protocol = structurer.process(transcript, segments, language=lang)
        assert protocol is not None
        assert protocol.status == 'draft'
        assert protocol.executive_summary
        assert len(protocol.decisions) > 0 or len(protocol.topics) > 0
