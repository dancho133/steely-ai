import os
import re
import time
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional
import soundfile as sf
import numpy as np
from faster_whisper import WhisperModel
from core.config import settings, register_cuda_dlls

register_cuda_dlls()

class AudioTranscriber:
    _shared_instances: Dict[str, Any] = {}

    def __init__(self, model_size: Optional[str] = None, device: Optional[str] = None):
        self.model_size = model_size or settings.WHISPER_MODEL
        self.preferred_device = device or settings.PREFERRED_DEVICE
        self.model = None
        self.device_used = 'unknown'
        self.compute_type_used = 'unknown'
        self._load_model()
        
    def _load_model(self):
        cache_key = f"{self.model_size}_{self.preferred_device}"
        if cache_key in AudioTranscriber._shared_instances:
            cached = AudioTranscriber._shared_instances[cache_key]
            self.model = cached['model']
            self.device_used = cached['device']
            self.compute_type_used = cached['compute_type']
            return

        if self.preferred_device == 'cuda':
            try:
                print(f'[Transcriber] Attempting to load {self.model_size} on CUDA ({settings.CUDA_COMPUTE_TYPE})...')
                self.model = WhisperModel(
                    self.model_size,
                    device='cuda',
                    compute_type=settings.CUDA_COMPUTE_TYPE,
                    download_root=None,
                    local_files_only=True
                )
                self.device_used = 'cuda'
                self.compute_type_used = settings.CUDA_COMPUTE_TYPE
                AudioTranscriber._shared_instances[cache_key] = {
                    'model': self.model,
                    'device': self.device_used,
                    'compute_type': self.compute_type_used
                }
                print('[Transcriber] CUDA model loaded successfully!')
                return
            except Exception as e:
                print(f'[Transcriber] CUDA loading failed: {e}. Falling back to CPU...')
                
        print(f'[Transcriber] Loading {self.model_size} on CPU ({settings.CPU_COMPUTE_TYPE})...')
        self.model = WhisperModel(
            self.model_size,
            device='cpu',
            compute_type=settings.CPU_COMPUTE_TYPE,
            download_root=None,
            local_files_only=True
        )
        self.device_used = 'cpu'
        self.compute_type_used = settings.CPU_COMPUTE_TYPE
        AudioTranscriber._shared_instances[cache_key] = {
            'model': self.model,
            'device': self.device_used,
            'compute_type': self.compute_type_used
        }
        print('[Transcriber] CPU model loaded successfully.')

    @staticmethod
    def analyze_audio_energy(audio_path: str) -> Dict[str, Any]:
        """Calculates RMS energy, peak amplitude, and speech frame ratio to detect silence or near-silence."""
        try:
            data, sr = sf.read(audio_path)
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            duration = float(len(data) / sr) if sr > 0 else 0.0
            if len(data) == 0:
                return {'rms': 0.0, 'peak': 0.0, 'duration': 0.0, 'speech_ratio': 0.0, 'is_silent': True}
            
            rms = float(np.sqrt(np.mean(data**2)))
            peak = float(np.max(np.abs(data)))
            
            # Frame-level active speech check (50ms chunks)
            frame_len = int(sr * 0.05)
            if frame_len > 0 and len(data) >= frame_len:
                num_frames = len(data) // frame_len
                frames = data[:num_frames * frame_len].reshape(num_frames, frame_len)
                frame_rms = np.sqrt(np.mean(frames**2, axis=1))
                speech_frames = int(np.sum(frame_rms > 0.005))
                speech_ratio = float(speech_frames / num_frames)
            else:
                speech_ratio = 1.0 if rms > 0.005 else 0.0

            # Silence criteria:
            # 1. Very low overall RMS & peak (pure silence or faint ambient mic floor)
            # 2. Or less than 2% of the audio contains energy exceeding the speech floor
            is_silent = (rms < 0.0015 and peak < 0.025) or (speech_ratio < 0.02 and rms < 0.003)
            return {
                'rms': rms,
                'peak': peak,
                'duration': round(duration, 2),
                'speech_ratio': round(speech_ratio, 3),
                'is_silent': is_silent
            }
        except Exception:
            return {'rms': 1.0, 'peak': 1.0, 'duration': 0.0, 'speech_ratio': 1.0, 'is_silent': False}

    def convert_audio_to_wav(self, input_path: str) -> str:
        in_p = Path(input_path)
        out_p = in_p.with_suffix('.converted.wav')
        
        if in_p.suffix.lower() == '.wav' and not out_p.exists():
            return str(in_p)
            
        cmd = [
            'ffmpeg', '-y', '-i', str(in_p),
            '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le',
            str(out_p)
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and out_p.exists():
            return str(out_p)
        return str(in_p)

    def _run_transcribe(self, clean_audio: str, language: Optional[str], vad_filter: bool):
        try:
            segments_gen, info = self.model.transcribe(
                clean_audio,
                beam_size=settings.BEAM_SIZE,
                language=language,
                initial_prompt=settings.MULTILINGUAL_PROMPT,
                condition_on_previous_text=False,
                vad_filter=vad_filter,
                vad_parameters=dict(
                    threshold=0.5,
                    min_speech_duration_ms=250,
                    min_silence_duration_ms=1000,
                    speech_pad_ms=200
                ),
                no_speech_threshold=0.6,
                log_prob_threshold=-1.0,
                compression_ratio_threshold=2.4
            )
            # Collect to trigger execution and catch runtime DLL errors
            collected = list(segments_gen)
            return collected, info
        except RuntimeError as e:
            if ('cuda' in str(e).lower() or 'cublas' in str(e).lower()) and self.device_used != 'cpu':
                print(f'[Transcriber] CUDA runtime error ({e}). Automatically switching to CPU fallback...')
                self.preferred_device = 'cpu'
                self.model = None
                self._load_model()
                return self._run_transcribe(clean_audio, language, vad_filter)
            raise

    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
        vad_filter: bool = True
    ) -> Dict[str, Any]:
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f'Audio file not found: {audio_path}')

        t0 = time.time()

        # Step A: Check raw audio signal energy for silence/near-silence
        energy = self.analyze_audio_energy(audio_path)
        if energy['is_silent']:
            proc_time = round(time.time() - t0, 2)
            return {
                'text': '',
                'language': 'N/A',
                'language_probability': 0.0,
                'duration': energy['duration'],
                'processing_time': proc_time,
                'speedup_ratio': 1.0,
                'device_used': self.device_used,
                'compute_type': self.compute_type_used,
                'segments': [],
                'has_speech': False,
                'silence_detected': True,
                'audio_energy': {
                    'rms': round(energy['rms'], 6),
                    'peak': round(energy['peak'], 6)
                }
            }

        clean_audio = self.convert_audio_to_wav(audio_path)
        collected_segs, info = self._run_transcribe(clean_audio, language, vad_filter)
        
        prompt_keywords = {
            'күн', 'тәртібі', 'күнтәртібі', 'хаттама', 'хабтама', 'қабылданған', 'шешімдер',
            'басымдық', 'тапсырмалар', 'кестесі', 'дедлайн', 'жауапты', 'адам', 'бюджет',
            'проект', 'релиз', 'sprint', 'review', 'action', 'items', 'протокол'
        }

        hallucination_phrases = {
            'субтитры', 'редактор субтитров', 'переводчик', 'amara.org',
            'thank you for watching', 'thanks for watching', 'subscribe',
            'продолжение следует', 'mbc', 'yts.am', 'подпишитесь',
            'хаттама', 'хабтама', 'күн тәртібі', 'протокол'
        }

        segments_data = []
        full_text_list = []
        for s in collected_segs:
            no_speech = getattr(s, 'no_speech_prob', 0.0)
            avg_logprob = getattr(s, 'avg_logprob', 0.0)
            compression = getattr(s, 'compression_ratio', 1.0)

            # Strict segment gating against noise and hallucinations
            if no_speech > 0.55 or avg_logprob < -1.1 or compression > 2.4:
                continue

            text_cleaned = s.text.strip()
            if not text_cleaned:
                continue

            # Skip text with only symbols, punctuation, or music notes
            stripped_text = re.sub(r'[\W\d_]', '', text_cleaned)
            if not stripped_text:
                continue

            lower_t = text_cleaned.lower().strip('.!? ')
            if any(h in lower_t for h in hallucination_phrases):
                continue

            # Check if segment words are purely regurgitated from initial prompt
            seg_words = [w for w in re.findall(r'\b\w+\b', lower_t, re.UNICODE) if len(w) > 1]
            if not seg_words:
                continue
            if all(w in prompt_keywords for w in seg_words):
                # Pure prompt hallucination with no actual dialogue content
                continue

            full_text_list.append(text_cleaned)
            segments_data.append({
                'id': len(segments_data),
                'start': round(s.start, 2),
                'end': round(s.end, 2),
                'text': text_cleaned,
                'speaker': 'Speaker 1',
                'no_speech_prob': round(no_speech, 3)
            })
            
        proc_time = round(time.time() - t0, 2)
        duration = round(info.duration, 2)
        speedup = round(duration / proc_time, 1) if proc_time > 0 else 1.0
        
        if clean_audio != audio_path and os.path.exists(clean_audio):
            try:
                os.remove(clean_audio)
            except Exception:
                pass

        full_text = ' '.join(full_text_list).strip()
        meaningful_words = [
            w for w in re.findall(r'\b\w+\b', full_text.lower(), re.UNICODE)
            if len(w) > 1 and w not in prompt_keywords
        ]
        has_speech = len(segments_data) > 0 and len(meaningful_words) >= 2
                
        return {
            'text': full_text if has_speech else '',
            'language': info.language if has_speech else 'N/A',
            'language_probability': round(info.language_probability, 2) if has_speech else 0.0,
            'duration': duration,
            'processing_time': proc_time,
            'speedup_ratio': speedup,
            'device_used': self.device_used,
            'compute_type': self.compute_type_used,
            'segments': segments_data if has_speech else [],
            'has_speech': has_speech,
            'silence_detected': not has_speech,
            'audio_energy': {
                'rms': round(energy['rms'], 6),
                'peak': round(energy['peak'], 6)
            }
        }
