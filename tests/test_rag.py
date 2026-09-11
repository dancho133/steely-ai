"""Focused tests for grounded local meeting retrieval."""
import json

from core.rag_chat import MeetingRAGChat


def _chat_without_embeddings() -> MeetingRAGChat:
    chat = MeetingRAGChat()
    chat._embed = lambda values, *, role: None  # type: ignore[method-assign]
    return chat


def _segments():
    return [
        {
            'id': 0,
            'start': 10.0,
            'end': 25.0,
            'speaker': 'Спикер 1',
            'text': 'Біздің маркетингке арналған жалпы бюджетіміз 5 миллион теңгені құрайды.',
        },
        {
            'id': 1,
            'start': 30.0,
            'end': 45.0,
            'speaker': 'Спикер 2',
            'text': 'Серверлерді жалға алу шығындары бөлек есептеледі.',
        },
    ]


def test_no_evidence_refuses_without_first_segment_citation(monkeypatch):
    chat = _chat_without_embeddings()
    chat.index_transcript(_segments())
    monkeypatch.setattr(chat, 'search', lambda query, top_k=5: [])

    response = chat.answer_query('Какая температура на Марсе?', answer_language='ru')

    assert response['answer'] == 'В записи нет достаточных данных.'
    assert response['sources'] == []
    assert response['warning'] == 'No transcript evidence met the retrieval threshold.'


def test_chunks_are_bounded_and_overlap_one_source_unit():
    chat = _chat_without_embeddings()
    segments = [
        {'id': index, 'start': index, 'end': index + 1, 'speaker': 'S', 'text': ' '.join([f'w{index}'] * 40)}
        for index in range(5)
    ]
    chat.index_transcript(segments)

    assert len(chat.chunks) >= 2
    assert all(len(chunk['text'].split()) <= 120 for chunk in chat.chunks)
    for left, right in zip(chat.chunks, chat.chunks[1:]):
        assert set(left['source_segment_ids']) & set(right['source_segment_ids'])


def test_invalid_citation_is_retried_and_only_valid_source_is_returned(monkeypatch):
    chat = _chat_without_embeddings()
    chat.index_transcript(_segments())
    selected = chat.search('бюджет')
    calls = []
    responses = iter([
        {'message': {'content': json.dumps({'answer': 'Бюджет 5 млн', 'source_segment_ids': [999]})}},
        {'message': {'content': json.dumps({'answer': 'Бюджет 5 млн', 'source_segment_ids': [0]})}},
    ])

    def fake_request(url, payload, timeout=20.0):
        calls.append(payload)
        return next(responses)

    monkeypatch.setattr(chat, '_request_json', fake_request)
    answer = chat._ask_llm('Какой бюджет?', selected, 'ru')

    assert answer == {'answer': 'Бюджет 5 млн', 'source_segment_ids': [0]}
    assert len(calls) == 2


def test_embeddinggemma_query_and_document_prefixes_are_distinct_and_not_duplicated():
    chat = MeetingRAGChat(embedding_model='embeddinggemma:latest')

    document = chat._embedding_inputs(['встреча'], role='document')[0]
    query = chat._embedding_inputs(['бюджет'], role='query')[0]

    assert document == 'title: meeting transcript | text: встреча'
    assert query == 'task: search result | query: бюджет'
    assert chat._embedding_inputs([query], role='query') == [query]


def test_language_keyword_alias_is_honored_for_no_evidence():
    chat = _chat_without_embeddings()
    chat.index_transcript(_segments())

    response = chat.answer_query('Mars weather?', language='tr')

    assert response['answer'] == 'Kayıtta yeterli veri bulunmamaktadır.'
