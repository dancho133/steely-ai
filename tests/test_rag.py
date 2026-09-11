from core.rag_chat import MeetingRAGChat

def test_rag_semantic_search():
    chat = MeetingRAGChat()
    segments = [
        {'id': 0, 'start': 10.0, 'end': 25.0, 'speaker': 'Спикер 1', 'text': 'Біздің маркетингке арналған жалпы бюджетіміз 5 миллион теңгені құрайды.'},
        {'id': 1, 'start': 30.0, 'end': 45.0, 'speaker': 'Спикер 2', 'text': 'Серверлерді жалға алу шығындары бөлек есептеледі.'},
        {'id': 2, 'start': 50.0, 'end': 65.0, 'speaker': 'Спикер 1', 'text': 'Релиз мерзімі келесі аптаның жұма күніне бекітілсін.'}
    ]
    chat.index_transcript(segments)

    # Search for budget
    res = chat.answer_query('Бюджет қанша болды?')
    assert res is not None
    assert len(res['sources']) > 0
    assert '5 миллион' in res['sources'][0]['text']
    assert res['sources'][0]['speaker'] == 'Спикер 1'
    assert '00:10' in res['sources'][0]['time']
    print('\n[Test Passed] RAG Chat successfully cited exact speaker and time:', res)