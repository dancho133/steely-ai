import socket
import pytest
from core.structurer import ProtocolStructurer
from core.exporter import MeetingExporter
from core.rag_chat import MeetingRAGChat

def test_zero_outbound_network_calls(tmp_path, monkeypatch):
    real_connect = socket.socket.connect

    def guarded_connect(self, address):
        host, port = address[0], address[1]
        # Allow only localhost / loopback
        if host in ['127.0.0.1', 'localhost', '::1']:
            return real_connect(self, address)
        raise RuntimeError(f'SECURITY VIOLATION: Outbound external network request blocked to {host}:{port}!')

    monkeypatch.setattr(socket.socket, 'connect', guarded_connect)

    # Execute Structurer (LLM), RAG (Embeddings), and Exporter under socket guard
    structurer = ProtocolStructurer()
    segments = [
        {'id': 0, 'start': 0.0, 'end': 10.0, 'speaker': 'Спикер 1', 'text': 'Жобаның бюджеті 5 миллион теңге болып бекітілді.'}
    ]
    protocol = structurer.process('Жобаның бюджеті 5 миллион теңге болып бекітілді.', segments, language='kk')
    assert protocol is not None

    chat = MeetingRAGChat()
    chat.index_transcript(segments)
    ans = chat.answer_query('Бюджет қанша?')
    assert ans is not None
    assert len(ans['sources']) > 0

    exporter = MeetingExporter(exports_dir=tmp_path)
    pdf = exporter.export_pdf(protocol, 'offline_test')
    assert pdf is not None

    print('\n[Security Gate Passed] 100% Offline Isolation verified: 0 external network calls.')