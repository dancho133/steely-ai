import os
from pathlib import Path
from core.structurer import MeetingProtocol, ActionItem, TopicThesis
from core.exporter import MeetingExporter

def test_all_exports(tmp_path):
    exporter = MeetingExporter(exports_dir=tmp_path)
    protocol = MeetingProtocol(
        title='Тест кездесуі',
        executive_summary='Бұл сынақ кездесуінің түйіндемесі. Жоба мақсаттары талқыланды. Нақты шешімдер қабылданды.',
        decisions=['Архитектура бекітілді', 'Деректер сақталды'],
        topics=[TopicThesis(topic='Архитектура', thesis='Faster-Whisper CUDA қолдану')],
        open_questions=['Сервер қуаттылығы'],
        action_items=[
            ActionItem(assignee='Данияр', task='API әзірлеу', deadline='Ертең', priority='Жоғары'),
            ActionItem(assignee='Алина', task='Тестілеу', deadline='Жұма', priority='Орташа')
        ],
        risks_and_blockers=['VRAM шектеуі']
    )
    raw_meta = {'duration': 120.0, 'language': 'kk', 'speedup_ratio': 15.0, 'segments': []}

    # Test PDF
    pdf_path = exporter.export_pdf(protocol, 'test_run')
    assert os.path.exists(pdf_path)
    assert os.path.getsize(pdf_path) > 1000

    import pypdf
    reader = pypdf.PdfReader(pdf_path)
    extracted = reader.pages[0].extract_text()
    assert 'Тест кездесуі' in extracted
    assert 'Жауапты адам' in extracted
    assert 'Данияр' in extracted
    assert '■' not in extracted  # Ensure no square font fallback artifacts

    # Test CSV
    csv_path = exporter.export_csv(protocol, 'test_run')
    assert os.path.exists(csv_path)
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        content = f.read()
        assert 'Данияр' in content
        assert 'API әзірлеу' in content

    # Test JSON
    json_path = exporter.export_json(protocol, raw_meta, 'test_run')
    assert os.path.exists(json_path)
    assert os.path.getsize(json_path) > 100

    # Test ICS
    ics_path = exporter.export_ics(protocol, 'test_run')
    assert os.path.exists(ics_path)
    with open(ics_path, 'r', encoding='utf-8') as f:
        ics_text = f.read()
        assert 'BEGIN:VCALENDAR' in ics_text
        assert 'BEGIN:VEVENT' in ics_text

    print('\n[Test Passed] All exports (PDF, CSV, JSON, ICS) generated successfully.')