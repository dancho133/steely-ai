import os
import time
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional
from faster_whisper import WhisperModel
from core.config import settings, register_cuda_dlls

register_cuda_dlls()

class AudioTranscriber:
    def __init__(self, model_size: Optional[str] = None, device: Optional[str] = None):
        self.model_size = model_size or settings.WHISPER_MODEL
        self.preferred_device = device or settings.PREFERRED_DEVICE
        self.model = None
        self.device_used = 'unknown'
        self.compute_type_used = 'unknown'
        self._load_model()
        
    def _load_model(self):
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
        print('[Transcriber] CPU model loaded successfully.')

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
                vad_filter=vad_filter,
                vad_parameters=dict(min_silence_duration_ms=500)
            )
            # Collect to trigger execution and catch runtime DLL errors
            collected = list(segments_gen)
            return collected, info
        except RuntimeError as e:
            if ('cuda' in str(e).lower() or 'cublas' in str(e).lower()) and self.device_used != 'cpu':
                print(f'[Transcriber] CUDA runtime error ({e}). Automatically switching to CPU fallback...')
                self.preferred_device = 'cpu'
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

        clean_audio = self.convert_audio_to_wav(audio_path)
        
        t0 = time.time()
        collected_segs, info = self._run_transcribe(clean_audio, language, vad_filter)
        
        segments_data = []
        full_text_list = []
        for i, s in enumerate(collected_segs):
            text_cleaned = s.text.strip()
            if not text_cleaned:
                continue
            full_text_list.append(text_cleaned)
            segments_data.append({
                'id': i,
                'start': round(s.start, 2),
                'end': round(s.end, 2),
                'text': text_cleaned,
                'speaker': 'Speaker 1'
            })
            
        proc_time = round(time.time() - t0, 2)
        duration = round(info.duration, 2)
        speedup = round(duration / proc_time, 1) if proc_time > 0 else 1.0
        
        if clean_audio != audio_path and os.path.exists(clean_audio):
            try:
                os.remove(clean_audio)
            except Exception:
                pass
                
        return {
            'text': ' '.join(full_text_list),
            'language': info.language,
            'language_probability': round(info.language_probability, 2),
            'duration': duration,
            'processing_time': proc_time,
            'speedup_ratio': speedup,
            'device_used': self.device_used,
            'compute_type': self.compute_type_used,
            'segments': segments_data
        }
