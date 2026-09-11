import os
import zipfile
from pathlib import Path
from core.structurer import GroundedItem, MeetingProtocol, ActionItem, TopicThesis
from core.exporter import MeetingExporter

def test_all_exports(tmp_path):
    exporter = MeetingExporter(exports_dir=tmp_path)
    protocol = MeetingProtocol(
        title='Тест кездесуі',
        executive_summary='Бұл сынақ кездесуінің түйіндемесі. Жоба мақсаттары талқыланды. Нақты шешімдер қабылданды.',
        decisions=[GroundedItem(text='Архитектура бекітілді'), GroundedItem(text='Деректер сақталды')],
        topics=[TopicThesis(topic='Архитектура', thesis='Faster-Whisper CUDA қолдану')],
        open_questions=[GroundedItem(text='Сервер қуаттылығы')],
        action_items=[
            ActionItem(assignee='Данияр', task='API әзірлеу', deadline='2026-10-03', priority='Жоғары'),
            ActionItem(assignee='Алина', task='Тестілеу', deadline='Жұма', priority='Орташа')
        ],
        risks_and_blockers=[GroundedItem(text='VRAM шектеуі')]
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

    # Test XLSX and Markdown
    xlsx_path = exporter.export_xlsx(protocol, raw_meta, 'test_run')
    assert os.path.exists(xlsx_path)
    with zipfile.ZipFile(xlsx_path) as archive:
        workbook_xml = archive.read('xl/workbook.xml').decode('utf-8')
        assert 'Обзор' in workbook_xml
        assert 'Задачи' in workbook_xml
        assert 'Транскрипт' in workbook_xml

    markdown_path = exporter.export_markdown(protocol, raw_meta, 'test_run')
    assert os.path.exists(markdown_path)
    assert 'Черновик' in open(markdown_path, encoding='utf-8').read()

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
        assert 'BEGIN:VTODO' in ics_text
        assert 'DUE;VALUE=DATE:20261003' in ics_text
        assert 'BEGIN:VEVENT' not in ics_text


def test_export_safety_and_ambiguous_calendar_dates(tmp_path):
    exporter = MeetingExporter(exports_dir=tmp_path)
    protocol = MeetingProtocol(
        title='<script>Не разметка</script>',
        executive_summary='Проверяем & символы <и> разметку.',
        decisions=[GroundedItem(text='Подтверждено')], topics=[], open_questions=[], risks_and_blockers=[],
        action_items=[
            ActionItem(assignee='=HYPERLINK("https://bad")', task='+SUM(1,1)', deadline='завтра', priority='@high'),
            ActionItem(assignee='Алина', task='Подготовить отчёт; версия 1', deadline='2026-11-05', priority='Жоғары'),
        ],
    )
    raw_meta = {'segments': []}
    csv_path = exporter.export_csv(protocol, 'safety')
    csv_text = open(csv_path, encoding='utf-8-sig').read()
    assert "'=HYPERLINK" in csv_text
    assert "'+SUM(1,1)" in csv_text

    pdf_path = exporter.export_pdf(protocol, 'safety')
    assert os.path.getsize(pdf_path) > 1000

    ics_path = exporter.export_ics(protocol, 'safety')
    ics_text = open(ics_path, encoding='utf-8').read()
    assert ics_text.count('BEGIN:VTODO') == 1
    assert 'DUE;VALUE=DATE:20261105' in ics_text
    assert 'Подготовить отчёт\\; версия 1' in ics_text

    xlsx_path = exporter.export_xlsx(protocol, raw_meta, 'safety')
    with zipfile.ZipFile(xlsx_path) as archive:
        sheet_xml = archive.read('xl/worksheets/sheet2.xml').decode('utf-8')
        assert '<f>' not in sheet_xml

    print('\n[Test Passed] All exports (PDF, CSV, JSON, ICS) generated successfully.')
