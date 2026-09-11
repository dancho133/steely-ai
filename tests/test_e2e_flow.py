import pytest
from fastapi.testclient import TestClient
from main import app

def test_complete_e2e_workflow():
    client = TestClient(app)

    # 1. Check system status
    status_resp = client.get('/api/status')
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data['cuda_available'] is True

    # 2. Transcribe demo meeting
    transcribe_resp = client.post(
        '/api/transcribe',
        data={'use_sample': 'demo_meeting_2min.mp3', 'num_speakers': 2}
    )
    assert transcribe_resp.status_code in (200, 202), transcribe_resp.text
    data = transcribe_resp.json()
    if transcribe_resp.status_code == 202:
        import time
        job_id = data['job_id']
        for _ in range(240):
            res = client.get(f'/api/jobs/{job_id}')
            data = res.json()
            if data.get('stage') in ('done', 'error'):
                break
            time.sleep(0.5)
        assert data.get('stage') == 'done', data
    assert 'session_id' in data
    assert 'meta' in data
    assert data['meta']['duration'] > 0
    assert len(data['segments']) > 0
    assert 'protocol' in data
    protocol = data['protocol']
    assert len(protocol['executive_summary']) > 0
    assert len(protocol['action_items']) > 0

    # 3. Rename speaker
    rename_resp = client.post(
        '/api/rename-speaker',
        json={'old_name': 'Спикер 1', 'new_name': 'Алихан Серік'}
    )
    assert rename_resp.status_code == 200
    rename_data = rename_resp.json()
    assert rename_data['success'] is True
    # Verify speaker name in updated segments or tasks
    speakers = set(s.get('speaker') for s in rename_data['segments'])
    assert 'Алихан Серік' in speakers

    # 4. Interactive RAG chat
    chat_resp = client.post(
        '/api/chat',
        json={'query': 'Қандай мәселелер мен дедлайндар талқыланды?'}
    )
    assert chat_resp.status_code == 200
    chat_data = chat_resp.json()
    assert 'answer' in chat_data
    assert len(chat_data['answer']) > 0
    assert 'sources' in chat_data

    # 5. Export PDF
    pdf_resp = client.get('/api/export/pdf')
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers['content-type'] == 'application/pdf'
    assert len(pdf_resp.content) > 1000

    # 6. Export CSV
    csv_resp = client.get('/api/export/csv')
    assert csv_resp.status_code == 200
    assert 'text/csv' in csv_resp.headers['content-type']
    assert len(csv_resp.content) > 50

    # 7. Export JSON
    json_resp = client.get('/api/export/json')
    assert json_resp.status_code == 200
    assert json_resp.headers['content-type'] == 'application/json'
    assert b'executive_summary' in json_resp.content

    # 8. Export ICS
    ics_resp = client.get('/api/export/ics')
    assert ics_resp.status_code == 200
    assert 'text/calendar' in ics_resp.headers['content-type']
    assert b'BEGIN:VCALENDAR' in ics_resp.content
    assert (b'BEGIN:VTODO' in ics_resp.content or b'BEGIN:VEVENT' in ics_resp.content)

    print('\n[E2E Gate Passed] All 8 API user flows executed with 100% success!')
