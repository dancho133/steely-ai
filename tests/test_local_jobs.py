import time

from fastapi.testclient import TestClient

from api import routes
from core.structurer import LocalLLMUnavailable, MeetingProtocol, ProtocolStructurer
from main import app


def test_structurer_requires_local_model(monkeypatch):
    structurer = ProtocolStructurer()
    monkeypatch.setattr(structurer, 'check_llm_available', lambda: False)
    segments = [{'id': 0, 'start': 0, 'end': 1, 'speaker': 'A', 'text': 'Алина подготовит отчёт.'}]
    try:
        structurer.process('Алина подготовит отчёт.', segments)
    except LocalLLMUnavailable:
        pass
    else:
        raise AssertionError('A missing local model must never produce an heuristic protocol.')


def test_structurer_rejects_ungrounded_llm_output(monkeypatch):
    structurer = ProtocolStructurer()
    monkeypatch.setattr(structurer, 'check_llm_available', lambda: True)
    monkeypatch.setattr(structurer, '_request_json', lambda *args, **kwargs: {'message': {'content': '{"executive_summary":"x","decisions":[{"text":"made up","source_segment_ids":[99]}]}'}})
    segments = [{'id': 0, 'start': 0, 'end': 1, 'speaker': 'A', 'text': 'Алина подготовит отчёт.'}]
    try:
        structurer.process('Алина подготовит отчёт.', segments)
    except Exception as exc:
        assert 'valid transcript sources' in str(exc)
    else:
        raise AssertionError('Invalid source ids must be rejected.')


def test_text_transcript_job_polls_to_done(monkeypatch):
    protocol = MeetingProtocol(executive_summary='Алина получила задачу.', action_items=[{'task': 'Подготовить отчёт', 'assignee': 'Алина', 'source_segment_ids': [0]}])
    monkeypatch.setattr(routes.structurer, 'process', lambda text, segments, language, meeting_date: protocol)
    monkeypatch.setattr(routes.rag_chat, 'index_transcript', lambda *args, **kwargs: None)
    client = TestClient(app)
    response = client.post('/api/transcript', json={'text': 'Алина подготовит отчёт.', 'language': 'ru', 'output_language': 'ru'})
    assert response.status_code == 202
    job_id = response.json()['job_id']
    for _ in range(50):
        result = client.get(f'/api/jobs/{job_id}').json()
        if result['stage'] in {'done', 'error'}:
            break
        time.sleep(0.01)
    assert result['stage'] == 'done', result
    assert result['protocol']['action_items'][0]['source_segment_ids'] == [0]
    assert result['meta']['total_processing_time'] >= 0
    xlsx = client.get(f'/api/export/xlsx?session_id={job_id}')
    markdown = client.get(f'/api/export/md?session_id={job_id}')
    assert xlsx.status_code == 200
    assert xlsx.headers['content-type'].startswith('application/vnd.openxmlformats-officedocument')
    assert markdown.status_code == 200
    assert markdown.headers['content-type'].startswith('text/markdown')
