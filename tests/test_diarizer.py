import numpy as np
import pytest
from core.diarizer import SpeakerDiarizer

def test_diarizer_single_speaker_detection():
    diarizer = SpeakerDiarizer()

    # Simulate single speaker features (uniform acoustic envelope)
    base = np.random.RandomState(42).randn(64)
    base /= np.linalg.norm(base)
    single_feats = np.array([base + np.random.RandomState(i).randn(64) * 0.015 for i in range(10)])
    single_feats /= np.linalg.norm(single_feats, axis=1, keepdims=True)

    # 1. Auto mode (0)
    k_auto, labels_auto = diarizer.determine_speaker_clusters(single_feats, requested_speakers=0)
    assert k_auto == 1
    assert all(lbl == 0 for lbl in labels_auto)

    # 2. Forced 2 speakers on single speaker voice -> must collapse to 1 speaker
    k_forced2, labels_forced2 = diarizer.determine_speaker_clusters(single_feats, requested_speakers=2)
    assert k_forced2 == 1
    assert all(lbl == 0 for lbl in labels_forced2)

    # 3. Explicit 1 speaker
    k_one, labels_one = diarizer.determine_speaker_clusters(single_feats, requested_speakers=1)
    assert k_one == 1
    assert all(lbl == 0 for lbl in labels_one)

def test_diarizer_multi_speaker_detection():
    diarizer = SpeakerDiarizer()

    # Simulate 2 distinct speakers (distant acoustic envelopes)
    rng = np.random.RandomState(100)
    v1 = rng.randn(64)
    v1 /= np.linalg.norm(v1)
    v2 = -v1 + rng.randn(64) * 0.2
    v2 /= np.linalg.norm(v2)

    s1_chunks = [v1 + rng.randn(64) * 0.02 for _ in range(6)]
    s2_chunks = [v2 + rng.randn(64) * 0.02 for _ in range(6)]
    multi_feats = np.array(s1_chunks + s2_chunks)
    multi_feats /= np.linalg.norm(multi_feats, axis=1, keepdims=True)

    # Auto mode on 2 speakers
    k_auto, labels_auto = diarizer.determine_speaker_clusters(multi_feats, requested_speakers=0)
    assert k_auto == 2
    assert len(set(labels_auto)) == 2

    # Requested 2 speakers
    k_req, labels_req = diarizer.determine_speaker_clusters(multi_feats, requested_speakers=2)
    assert k_req == 2
    assert len(set(labels_req)) == 2

def test_diarizer_edge_cases():
    diarizer = SpeakerDiarizer()

    # Empty segments
    assert diarizer.diarize('nonexistent.mp3', []) == []

    # 1 segment
    dummy_seg = [{'start': 0.0, 'end': 2.0, 'text': 'Тест'}]
    res = diarizer.diarize('nonexistent.mp3', dummy_seg)
    assert res == dummy_seg

    # Short audio feature extraction
    zero_chunk = np.zeros(100)
    feat = diarizer.extract_features(zero_chunk, 16000)
    assert len(feat) == 64
