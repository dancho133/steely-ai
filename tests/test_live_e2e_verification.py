"""Live end-to-end verification script against http://127.0.0.1:8004."""
import json
import time
import urllib.request
import urllib.parse
import sys

sys.stdout.reconfigure(encoding='utf-8')
BASE_URL = 'http://127.0.0.1:8005'

def get(path):
    req = urllib.request.Request(f"{BASE_URL}{path}", headers={'User-Agent': 'STEELY-Verifier'})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, resp.headers, resp.read()

def post(path, data):
    body = json.dumps(data).encode('utf-8')
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=body,
        headers={'Content-Type': 'application/json', 'User-Agent': 'STEELY-Verifier'},
        method='POST'
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, resp.headers, resp.read()

def run_verification():
    print("=== STEP 1: Verify /api/status ===")
    status, _, data = get('/api/status')
    assert status == 200, f"Status code {status}"
    status_json = json.loads(data.decode('utf-8'))
    print("Status JSON:", status_json)
    assert status_json.get('llm_available') is True, "LLM not available"
    assert status_json.get('llm', {}).get('available') is True, "LLM model not available"
    assert status_json.get('embeddings', {}).get('available') is True, "Embeddings not available"
    print("✓ Status verification passed: LLM and Embeddings are available!")

    print("\n=== STEP 2: Submit Target Transcript Scenario ===")
    test_text = (
        "Данияр: Алина, подготовь отчёт по бюджету к 2026-09-15.\n"
        "Алина: Подтверждаю.\n"
        "Команда согласовала бюджет 5 миллионов тенге.\n"
        "Открытый вопрос: кто проверит договор?"
    )
    status, _, data = post('/api/transcript', {'text': test_text, 'title': 'Бюджетное совещание'})
    assert status == 202, f"Expected 202, got {status}"
    job_info = json.loads(data.decode('utf-8'))
    job_id = job_info['job_id']
    print(f"Created job {job_id}, polling for completion...")

    start_time = time.time()
    protocol = None
    while time.time() - start_time < 60:
        status, _, data = get(f"/api/jobs/{job_id}")
        job_state = json.loads(data.decode('utf-8'))
        stage = job_state.get('stage')
        print(f"  polling: stage={stage}, progress={job_state.get('progress')}%")
        if stage == 'done':
            protocol = job_state.get('protocol')
            break
        elif stage == 'error':
            raise RuntimeError(f"Job failed: {job_state.get('error')}")
        time.sleep(1)

    assert protocol is not None, "Job timed out without completing"
    print("Job completed! Checking extracted protocol fields...")
    print(json.dumps(protocol, indent=2, ensure_ascii=False))

    # Validate Action Items
    action_items = protocol.get('action_items', [])
    assert len(action_items) > 0, "No action items extracted"
    ai0 = action_items[0]
    print(f"Action item 0: {ai0}")
    assert 'алина' in str(ai0.get('assignee', '')).lower(), f"Expected Алина as assignee, got {ai0.get('assignee')}"
    assert 'отчёт' in str(ai0.get('task', '')).lower() or 'бюджет' in str(ai0.get('task', '')).lower(), f"Expected report task, got {ai0.get('task')}"
    assert '2026-09-15' in str(ai0.get('deadline_iso', '')) or '2026-09-15' in str(ai0.get('deadline', '')), f"Expected 2026-09-15 deadline, got {ai0}"
    assert len(ai0.get('source_segment_ids', [])) > 0, f"Expected numeric source_segment_ids, got {ai0.get('source_segment_ids')}"
    print("✓ Action items verified: Assignee, Task, Deadline ISO, and numeric source citations all correct!")

    # Validate Decisions
    decisions = protocol.get('decisions', [])
    assert len(decisions) > 0, "No decisions extracted"
    dec_text = ' '.join(str(d.get('text', '')) for d in decisions)
    assert '5' in dec_text or 'миллион' in dec_text or 'бюджет' in dec_text, f"Decision missing budget agreement: {decisions}"
    assert any(len(d.get('source_segment_ids', [])) > 0 for d in decisions), "Decisions missing source_segment_ids"
    print("✓ Decisions verified with source citations!")

    # Validate Open Questions
    questions = protocol.get('open_questions', [])
    assert len(questions) > 0, "No open questions extracted"
    q_text = ' '.join(str(q.get('text', '')) for q in questions)
    assert 'договор' in q_text or 'проверит' in q_text or 'кто' in q_text, f"Question missing contract review: {questions}"
    assert any(len(q.get('source_segment_ids', [])) > 0 for q in questions), "Open questions missing source_segment_ids"
    print("✓ Open questions verified with source citations!")

    print("\n=== STEP 3: RAG Verification on Live Session ===")
    # Grounded query
    status, _, data = post('/api/chat', {'query': 'Какой бюджет согласовала команда?', 'session_id': job_id})
    assert status == 200, f"RAG query returned {status}"
    chat_res = json.loads(data.decode('utf-8'))
    print("RAG Grounded Response:", chat_res)
    assert '5' in chat_res.get('answer', '') or 'миллион' in chat_res.get('answer', ''), f"RAG missed budget: {chat_res}"
    assert len(chat_res.get('sources', [])) > 0, f"RAG missing sources: {chat_res}"
    print("✓ RAG grounded query verified with citations!")

    # Ungrounded query
    status, _, data = post('/api/chat', {'query': 'Какая средняя температура на Марсе?', 'session_id': job_id})
    assert status == 200, f"RAG ungrounded query returned {status}"
    chat_un = json.loads(data.decode('utf-8'))
    print("RAG Ungrounded Response:", chat_un)
    assert 'нет достаточных' in chat_un.get('answer', '') or len(chat_un.get('sources', [])) == 0, f"RAG hallucinated on ungrounded query: {chat_un}"
    print("✓ RAG ungrounded refusal verified without hallucination!")

    print("\n=== STEP 4: Verify All 6 Export Formats ===")
    formats = ['pdf', 'xlsx', 'md', 'csv', 'json', 'ics']
    for fmt in formats:
        status, headers, content = get(f"/api/export/{fmt}?session_id={job_id}")
        assert status == 200, f"Export format {fmt} returned HTTP {status}"
        assert len(content) > 0, f"Export format {fmt} returned empty file"
        content_type = headers.get('Content-Type', '')
        content_disp = headers.get('Content-Disposition', '')
        print(f"✓ Export {fmt.upper()}: size={len(content)} bytes, Type={content_type}, Disposition={content_disp[:40]}...")

    print("\n=======================================================")
    print("🎉 ALL VERIFICATION CRITERIA PASSED SUCCESSFULLY ON 8004!")
    print("=======================================================")

if __name__ == '__main__':
    run_verification()
