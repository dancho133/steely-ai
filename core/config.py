import os
import sys
from pathlib import Path
from pydantic_settings import BaseSettings

# Set strict offline environment flags (Hackathon P0 rule)
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['OLLAMA_NO_CLOUD'] = '1'

# Locate and register CUDA DLL directories for CTranslate2 on Windows
def register_cuda_dlls():
    cuda_dirs = []
    # Check Python site-packages nvidia directories
    site_packages = [p for p in sys.path if 'site-packages' in p]
    for sp in site_packages:
        cublas_bin = os.path.join(sp, 'nvidia', 'cublas', 'bin')
        cudnn_bin = os.path.join(sp, 'nvidia', 'cudnn', 'bin')
        cuda_bin = os.path.join(sp, 'nvidia', 'cuda_runtime', 'bin')
        for d in [cublas_bin, cudnn_bin, cuda_bin]:
            if os.path.isdir(d):
                cuda_dirs.append(d)
                
    # Also check System CUDA_PATH if present
    cuda_path = os.environ.get('CUDA_PATH')
    if cuda_path and os.path.isdir(os.path.join(cuda_path, 'bin')):
        cuda_dirs.append(os.path.join(cuda_path, 'bin'))
        
    for d in cuda_dirs:
        try:
            if hasattr(os, 'add_dll_directory'):
                os.add_dll_directory(d)
            if d not in os.environ['PATH']:
                os.environ['PATH'] = d + os.pathsep + os.environ['PATH']
        except Exception:
            pass

register_cuda_dlls()

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / 'uploads'
EXPORTS_DIR = BASE_DIR / 'exports'
SAMPLES_DIR = BASE_DIR / 'samples'

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

class Settings:
    PROJECT_NAME: str = 'AI Meeting Intelligence (Offline Executive Secretary)'
    VERSION: str = '1.0.0'
    HOST: str = '127.0.0.1'
    PORT: int = 8000
    
    # Whisper settings
    WHISPER_MODEL: str = 'large-v3'
    PREFERRED_DEVICE: str = 'cuda'
    CUDA_COMPUTE_TYPE: str = 'int8_float16'
    CPU_COMPUTE_TYPE: str = 'int8'
    BEAM_SIZE: int = 1  # Fast greedy decoding for real-time performance
    
    # Language and Multilingual biasing (RU, KZ, EN)
    MULTILINGUAL_PROMPT: str = (
        'Күн тәртібі, хаттама, қабылданған шешімдер, басымдық, тапсырмалар кестесі, '
        'дедлайн, жауапты адам, бюджет, проект, релиз, sprint review, action items.'
    )
    
    # Offline LLM settings (Ollama / Local)
    LLM_API_BASE: str = os.getenv('LLM_API_BASE', 'http://127.0.0.1:11434/v1')
    LLM_MODEL: str = os.getenv('LLM_MODEL', 'qwen2.5:3b')
    EMBEDDING_MODEL: str = os.getenv('EMBEDDING_MODEL', 'embeddinggemma:latest')
    OLLAMA_TIMEOUT_SECONDS: float = float(os.getenv('OLLAMA_TIMEOUT_SECONDS', '30'))
    MAX_UPLOAD_BYTES: int = 100 * 1024 * 1024
    SUPPORTED_AUDIO_EXTENSIONS = {'.mp3', '.wav', '.m4a'}
    SUPPORTED_LANGUAGES = {'auto', 'kk', 'ru', 'en', 'uk', 'tr'}

settings = Settings()
