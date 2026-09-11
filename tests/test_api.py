import pytest
from fastapi.testclient import TestClient
from main import app
from api.routes import current_session
from core.structurer import MeetingProtocol, ActionItem, TopicThesis

client = TestClient(app)

def test_api_status():
    res = client.get('/api/status')
    assert res.status_code == 200
    data = res.json()
    assert 'version' in data
    assert 'project' in data

def test_api_index_page():
    res = client.get('/')
    assert res.status_code == 200
    assert 'AI Meeting Intelligence' in res.text

def test_api_chat_and_export():
    # Populate a test session
    current_session['id'] = 'test-session-123'
    current_session['transcript_data'] = {
        'duration': 60.0,
        'language': 'kk',
        'speedup_ratio': 10.0,
        'segments': [
            {'id': 0, 'start': 0.0, 'end': 10.0, 'speaker': 'Спикер 1', 'text': 'Жобаның бюджеті 5 миллион теңге болып бекітілді.'}
        ]
    }
    current_session['protocol'] = MeetingProtocol(
        title='Тест хаттамасы',
        executive_summary='Кездесу барысында бюджет мақұлданды.',
        decisions=['Бюджет 5 млн теңге'],
        topics=[TopicThesis(topic='Бюджет', thesis='5 млн теңге')],
        open_questions=[],
        action_items=[ActionItem(assignee='Спикер 1', task='Шотты төлеу', deadline='Бүгін', priority='Жоғары')],
        risks_and_blockers=[]
    )

    from api.routes import rag_chat
    rag_chat.index_transcript(current_session['transcript_data']['segments'])

    # Test chat
    chat_res = client.post('/api/chat', json={'query': 'Бюджет қанша?'})
    assert chat_res.status_code == 200
    chat_data = chat_res.json()
    assert 'answer' in chat_data

    # Test exports
    pdf_res = client.get('/api/export/pdf')
    assert pdf_res.status_code == 200
    assert pdf_res.headers['content-type'] == 'application/pdf'

    csv_res = client.get('/api/export/csv')
    assert csv_res.status_code == 200
    assert 'text/csv' in csv_res.headers['content-type']

    json_res = client.get('/api/export/json')
    assert json_res.status_code == 200
    assert 'application/json' in json_res.headers['content-type']

    ics_res = client.get('/api/export/ics')
    assert ics_res.status_code == 200
    assert 'text/calendar' in ics_res.headers['content-type']

    print('\n[API Gate Passed] All FastAPI routes and exports verified.')