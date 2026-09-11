import pytest
from core.structurer import ProtocolStructurer, MeetingProtocol, ActionItem

def test_heuristic_structurer():
    structurer = ProtocolStructurer()
    sample_segments = [
        {'id': 0, 'start': 0.0, 'end': 15.0, 'speaker': 'Данияр', 'text': 'Барлығыңызға сәлем, бүгінгі күн тәртібінде жаңа сервистің архитектурасын бекіту.'},
        {'id': 1, 'start': 15.0, 'end': 35.0, 'speaker': 'Алина', 'text': 'Біз Faster-Whisper және жергілікті оффлайн модельдерді қолдануға келістік.'},
        {'id': 2, 'start': 35.0, 'end': 55.0, 'speaker': 'Данияр', 'text': 'Өте жақсы, шешім қабылданды. Алинаға тапсырма: ертеңге дейін API эндпоинттерін дайындау, бұл шұғыл басымдық.'},
        {'id': 3, 'start': 55.0, 'end': 75.0, 'speaker': 'Алина', 'text': 'Жақсы, ал сервердің қуаттылығы қалай болады? Бұл сұрақ ашық қалды.'}
    ]
    transcript_text = ' '.join(s['text'] for s in sample_segments)

    protocol = structurer.structure_heuristic(transcript_text, sample_segments)

    assert isinstance(protocol, MeetingProtocol)
    assert len(protocol.executive_summary) > 20
    assert len(protocol.decisions) >= 1
    assert len(protocol.action_items) >= 1
    assert len(protocol.open_questions) >= 1
    assert len(protocol.topics) >= 1

    # Check Action Item fields
    task = protocol.action_items[0]
    assert isinstance(task, ActionItem)
    assert task.assignee != ''
    assert task.task != ''
    assert task.priority in ['Жоғары', 'Орташа', 'Төмен']
    print('\n[Test Passed] Protocol Structurer produced valid schema:', protocol.model_dump())

def test_empty_transcript_no_hallucination():
    structurer = ProtocolStructurer()

    # Empty transcript and segments
    p1 = structurer.process('', [])
    assert isinstance(p1, MeetingProtocol)
    assert len(p1.decisions) == 0
    assert len(p1.action_items) == 0
    assert len(p1.topics) == 0
    assert len(p1.open_questions) == 0
    assert len(p1.risks_and_blockers) == 0
    assert 'анық сөз/сөйлеу анықталмады' in p1.executive_summary

    # Whitespace and punctuation only
    p2 = structurer.structure_heuristic('   ', [{'id': 0, 'text': '...', 'speaker': 'Speaker 1'}])
    assert len(p2.decisions) == 0
    assert len(p2.action_items) == 0
    assert len(p2.topics) == 0
    assert 'анық сөз/сөйлеу анықталмады' in p2.executive_summary