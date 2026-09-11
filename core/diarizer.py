import os
import numpy as np
from typing import List, Dict, Any
from pathlib import Path
import soundfile as sf
from scipy.signal import spectrogram
from sklearn.cluster import AgglomerativeClustering

class SpeakerDiarizer:
    def __init__(self, default_speakers: int = 2):
        self.default_speakers = default_speakers

    def extract_features(self, audio_data: np.ndarray, sr: int) -> np.ndarray:
        if len(audio_data) < 256:
            return np.ones(64) / 8.0
        f, t, Sxx = spectrogram(audio_data, fs=sr, nperseg=min(512, len(audio_data)), noverlap=min(256, len(audio_data) // 2))
        speech_mask = (f >= 80) & (f <= 4000)
        if not np.any(speech_mask):
            speech_mask = np.ones(len(f), dtype=bool)
        log_S = np.log(Sxx[speech_mask, :] + 1e-6)
        m = np.mean(log_S, axis=1)
        s = np.std(log_S, axis=1)
        idx = np.linspace(0, len(m) - 1, 32, dtype=int)
        v = np.concatenate([m[idx], s[idx]])
        norm = np.linalg.norm(v)
        if norm < 1e-6:
            return np.ones(64) / 8.0
        return v / norm

    def diarize(self, audio_path: str, segments: List[Dict[str, Any]], num_speakers: int = 2) -> List[Dict[str, Any]]:
        if not segments:
            return segments

        if not os.path.exists(audio_path):
            return segments

        try:
            data, sr = sf.read(audio_path)
            if data.ndim > 1:
                data = np.mean(data, axis=1)
        except Exception:
            return segments

        features = []
        valid_indices = []
        for i, s in enumerate(segments):
            start_idx = int(s['start'] * sr)
            end_idx = int(s['end'] * sr)
            if end_idx > start_idx:
                chunk = data[start_idx:end_idx]
                feat = self.extract_features(chunk, sr)
                features.append(feat)
                valid_indices.append(i)

        if len(features) < 2:
            for s in segments:
                s['speaker'] = 'Спикер 1'
            return segments

        features_arr = np.array(features)
        n_clusters = min(num_speakers, len(features_arr))
        
        try:
            clustering = AgglomerativeClustering(n_clusters=n_clusters, metric='euclidean', linkage='ward')
            labels = clustering.fit_predict(features_arr)
        except Exception:
            labels = [0] * len(features_arr)

        speaker_names = {idx: f'Спикер {idx + 1}' for idx in range(n_clusters)}

        for valid_pos, seg_idx in enumerate(valid_indices):
            cluster_id = labels[valid_pos]
            segments[seg_idx]['speaker'] = speaker_names.get(cluster_id, 'Спикер 1')

        return segments
