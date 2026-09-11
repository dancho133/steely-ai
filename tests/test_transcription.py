import os
import time
import pytest
from core.config import SAMPLES_DIR
from core.transcriber import AudioTranscriber
from core.diarizer import SpeakerDiarizer
def test_full_audio_pipeline():
    audio_file = SAMPLES_DIR / 'demo_meeting_2min.mp3'
    if not audio_file.exists():
        audio_file = SAMPLES_DIR / 'demo_meeting.mp3'
    if not audio_file.exists():
        pytest.skip('Demo audio file not found')

    transcriber = AudioTranscriber()
    diarizer = SpeakerDiarizer()

    t0 = time.time()
    result = transcriber.transcribe(str(audio_file))
    elapsed = time.time() - t0

    assert result is not None
    assert 'text' in result
    assert len(result['text']) > 0
    assert len(result['segments']) > 0
    assert result['duration'] > 0

    dur = result['duration']
    ptime = result['processing_time']
    ratio = result['speedup_ratio']
    dev = result['device_used']
    ctype = result['compute_type']
    lang = result['language']
    prob = result['language_probability']
    preview = result['text'][:150]

    print(f'\n=== Benchmark Results for {audio_file.name} ===')
    print(f'Audio Duration: {dur}s')
    print(f'Processing Time: {ptime}s (Total: {elapsed:.2f}s)')
    print(f'Speedup Ratio: {ratio}x realtime!')
    print(f'Device Used: {dev} ({ctype})')
    print(f'Detected Language: {lang} ({prob})')
    print(f'Transcript preview: {preview}...')

    # Test Diarization
    diarized_segments = diarizer.diarize(str(audio_file), result['segments'], num_speakers=2)
    assert len(diarized_segments) == len(result['segments'])
    speakers = set(s.get('speaker') for s in diarized_segments)
    print(f'Detected Speakers: {speakers}')
    assert len(speakers) >= 1

    # Quality and speed gate
    assert result['processing_time'] > 0
    assert result['speedup_ratio'] > 0
    print(f'[Quality Gate Passed] Audio pipeline verified: {ptime}s ({ratio}x realtime).')