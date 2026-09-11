import os
import numpy as np
from typing import List, Dict, Any, Tuple
from pathlib import Path
import soundfile as sf
from scipy.signal import spectrogram
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

class SpeakerDiarizer:
    def __init__(self, default_speakers: int = 0):
        # 0 means automatic speaker count detection
        self.default_speakers = default_speakers

    def extract_features(self, audio_data: np.ndarray, sr: int) -> np.ndarray:
        """Extracts zero-centered spectral shape / formant timbre vector."""
        if len(audio_data) < 256:
            return np.ones(64) / 8.0

        nperseg = min(512, len(audio_data))
        noverlap = min(256, nperseg // 2)
        f, t, Sxx = spectrogram(audio_data, fs=sr, nperseg=nperseg, noverlap=noverlap)
        
        speech_mask = (f >= 80) & (f <= 4000)
        if not np.any(speech_mask):
            speech_mask = np.ones(len(f), dtype=bool)

        log_S = np.log(Sxx[speech_mask, :] + 1e-6)
        m = np.mean(log_S, axis=1)
        s = np.std(log_S, axis=1)

        # Zero-center mean and std to capture vocal tract acoustic shape rather than volume level
        m_shape = m - np.mean(m)
        s_shape = s - np.mean(s) if np.std(s) > 1e-6 else s

        idx = np.linspace(0, len(m) - 1, 32, dtype=int)
        v = np.concatenate([m_shape[idx], s_shape[idx]])
        norm = np.linalg.norm(v)
        if norm < 1e-6:
            return np.ones(64) / 8.0
        return v / norm

    def determine_speaker_clusters(self, features_arr: np.ndarray, requested_speakers: int = 0) -> Tuple[int, np.ndarray]:
        """Automatically determines whether audio has 1, 2, or more speakers using silhouette scoring."""
        n_samples = len(features_arr)
        if n_samples < 2 or requested_speakers == 1:
            return 1, np.zeros(n_samples, dtype=int)

        # Pairwise distance analysis
        dists = pdist(features_arr, metric='euclidean')
        mean_dist = float(np.mean(dists)) if len(dists) > 0 else 0.0
        max_dist = float(np.max(dists)) if len(dists) > 0 else 0.0

        # Try 2 clusters
        try:
            cl2 = AgglomerativeClustering(n_clusters=2, metric='euclidean', linkage='ward')
            labels2 = cl2.fit_predict(features_arr)
            if len(np.unique(labels2)) < 2:
                return 1, np.zeros(n_samples, dtype=int)
            sil2 = float(silhouette_score(features_arr, labels2))
        except Exception:
            return 1, np.zeros(n_samples, dtype=int)

        # Single speaker defense:
        # If silhouette score is low (< 0.22) or acoustic distance between chunks is very small,
        # it is a single speaker monologue / solo speech.
        if sil2 < 0.22 or (mean_dist < 0.08 and max_dist < 0.15):
            # If auto (0) or if silhouette is very low (< 0.18), collapse to 1 speaker
            if requested_speakers == 0 or sil2 < 0.18:
                return 1, np.zeros(n_samples, dtype=int)

        # If user explicitly specified number of speakers >= 2
        if requested_speakers > 1:
            n_target = min(requested_speakers, n_samples)
            if n_target == 2:
                return 2, labels2
            try:
                cl_target = AgglomerativeClustering(n_clusters=n_target, metric='euclidean', linkage='ward')
                labels_target = cl_target.fit_predict(features_arr)
                return n_target, labels_target
            except Exception:
                return 2, labels2

        # Auto-detect mode (requested_speakers == 0): evaluate optimal k in [2, 3, 4]
        best_k = 2
        best_sil = sil2
        best_labels = labels2

        max_k = min(5, n_samples)
        for k in range(3, max_k):
            try:
                clk = AgglomerativeClustering(n_clusters=k, metric='euclidean', linkage='ward')
                lblsk = clk.fit_predict(features_arr)
                if len(np.unique(lblsk)) < k:
                    continue
                silk = float(silhouette_score(features_arr, lblsk))
                if silk > best_sil + 0.06:
                    best_k = k
                    best_sil = silk
                    best_labels = lblsk
            except Exception:
                continue

        return best_k, best_labels

    def diarize(self, audio_path: str, segments: List[Dict[str, Any]], num_speakers: int = 0) -> List[Dict[str, Any]]:
        """Diarizes audio segments with automatic speaker count detection."""
        if not segments:
            return segments

        if not os.path.exists(audio_path):
            return segments

        data = None
        sr = 16000
        try:
            data, sr = sf.read(audio_path)
            if data.ndim > 1:
                data = np.mean(data, axis=1)
        except Exception:
            try:
                import subprocess, tempfile
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                    tmp_wav = tmp.name
                res = subprocess.run(
                    ['ffmpeg', '-y', '-i', str(audio_path), '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', tmp_wav],
                    capture_output=True, text=True
                )
                if res.returncode == 0 and os.path.exists(tmp_wav):
                    data, sr = sf.read(tmp_wav)
                    if data.ndim > 1:
                        data = np.mean(data, axis=1)
                    try:
                        os.remove(tmp_wav)
                    except Exception:
                        pass
            except Exception:
                pass

        if data is None or len(data) == 0:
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
        n_clusters, labels = self.determine_speaker_clusters(features_arr, requested_speakers=num_speakers)

        speaker_names = {idx: f'Спикер {idx + 1}' for idx in range(n_clusters)}

        for valid_pos, seg_idx in enumerate(valid_indices):
            cluster_id = int(labels[valid_pos])
            segments[seg_idx]['speaker'] = speaker_names.get(cluster_id, 'Спикер 1')

        return segments
