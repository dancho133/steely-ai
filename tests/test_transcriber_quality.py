from types import SimpleNamespace

from core.transcriber import AudioTranscriber


def _bare_transcriber():
    transcriber = AudioTranscriber.__new__(AudioTranscriber)
    transcriber.beam_size = 5
    transcriber.device_used = 'cpu'
    transcriber.compute_type_used = 'int8'
    return transcriber


def test_auto_mode_uses_multilingual_transcribe_without_prompt():
    captured = {}

    class Model:
        def transcribe(self, *args, **kwargs):
            captured.update(kwargs)
            return iter(()), SimpleNamespace(duration=0, language='kk', language_probability=0.9)

    transcriber = _bare_transcriber()
    transcriber.model = Model()
    transcriber._run_transcribe('meeting.wav', 'auto', True)

    assert captured['task'] == 'transcribe'
    assert captured['beam_size'] == 5
    assert captured['language'] is None
    assert captured['multilingual'] is True
    assert captured['initial_prompt'] is None


def test_explicit_language_stays_explicit():
    captured = {}

    class Model:
        def transcribe(self, *args, **kwargs):
            captured.update(kwargs)
            return iter(()), SimpleNamespace(duration=0, language='kk', language_probability=0.9)

    transcriber = _bare_transcriber()
    transcriber.model = Model()
    transcriber._run_transcribe('meeting.wav', 'kk', False)

    assert captured['language'] == 'kk'
    assert captured['multilingual'] is False


def test_low_confidence_protocol_words_are_preserved(monkeypatch, tmp_path):
    audio_path = tmp_path / 'meeting.wav'
    audio_path.write_bytes(b'placeholder')
    transcriber = _bare_transcriber()
    transcriber.convert_audio_to_wav = lambda _: str(audio_path)
    transcriber.analyze_audio_energy = lambda _: {
        'is_silent': False, 'duration': 2.0, 'rms': 0.1, 'peak': 0.4,
    }
    segment = SimpleNamespace(
        start=0.0,
        end=2.0,
        text='Подготовьте протокол и хаттама.',
        no_speech_prob=0.8,
        avg_logprob=-1.5,
        compression_ratio=2.8,
    )
    info = SimpleNamespace(duration=2.0, language='ru', language_probability=0.8)
    transcriber._run_transcribe = lambda *args: ([segment], info)

    result = transcriber.transcribe(str(audio_path))

    assert result['text'] == 'Подготовьте протокол и хаттама.'
    assert result['has_speech'] is True
    assert result['segments'][0]['quality'] == 'low_confidence'
    assert result['quality_warnings']['low_confidence_segment_count'] == 1
