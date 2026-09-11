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

    # General conversational query in Russian (Image 2 failure reproduction)
    res_ru = chat.answer_query('что она говорит')
    assert res_ru is not None
    assert 'Кездесу транскриптінде бұл сұраққа қатысты нақты ақпарат табылмады.' not in res_ru['answer']
    assert len(res_ru['sources']) > 0
    assert 'Спикер' in res_ru['answer'] or 'хронометраж' in res_ru['answer'] or 'моменты' in res_ru['answer']

    # Overview query in Russian
    res_summary = chat.answer_query('о чем речь в аудио?')
    assert res_summary is not None
    assert len(res_summary['sources']) > 0
    assert len(res_summary['answer']) > 20

    print('\n[Test Passed] RAG Chat successfully handles both specific and conversational queries:', res_ru)