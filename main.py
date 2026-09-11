import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path
from core.config import settings
from api.routes import router

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description='Autonomous Offline Meeting Secretary for AI STEPPE TECH HACK'
)

app.include_router(router, prefix='/api')

static_dir = Path(__file__).resolve().parent / 'static'
if static_dir.exists():
    app.mount('/static', StaticFiles(directory=str(static_dir)), name='static')

@app.get('/')
def serve_index():
    index_file = static_dir / 'index.html'
    if index_file.exists():
        return FileResponse(index_file)
    return {'status': 'ok', 'message': 'API is running. UI index.html not yet mounted.'}

if __name__ == '__main__':
    print(f'Starting {settings.PROJECT_NAME} on http://{settings.HOST}:{settings.PORT}...')
    uvicorn.run('main:app', host=settings.HOST, port=settings.PORT, reload=False)