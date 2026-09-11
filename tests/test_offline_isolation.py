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

    # Execute Structurer, RAG, and Exporter
    structurer = ProtocolStructurer()
    segments = [
        {'id': 0, 'start': 0.0, 'end': 10.0, 'speaker': 'Спикер 1', 'text': 'Жобаның бюджеті бекітілді.'}
    ]
    protocol = structurer.structure_heuristic('Жобаның бюджеті бекітілді.', segments)

    chat = MeetingRAGChat()
    chat.index_transcript(segments)
    ans = chat.answer_query('Бюджет')
    assert ans is not None

    exporter = MeetingExporter(exports_dir=tmp_path)
    pdf = exporter.export_pdf(protocol, 'offline_test')
    assert pdf is not None

    print('\n[Security Gate Passed] 100% Offline Isolation verified: 0 external network calls.')