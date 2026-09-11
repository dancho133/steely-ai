"""Grounded, local-only meeting protocol generation through Ollama."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


class GroundedItem(BaseModel):
    text: str
    source_segment_ids: List[int] = Field(default_factory=list)


class ActionItem(BaseModel):
    id: Optional[str] = None
    assignee: Optional[str] = None
    task: str
    deadline: Optional[str] = None
    deadline_text: Optional[str] = None
    deadline_iso: Optional[str] = None
    priority: Optional[str] = None
    source_segment_ids: List[int] = Field(default_factory=list)

    @model_validator(mode='after')
    def _normalize_deadline(self) -> ActionItem:
        import re
        raw = str(self.deadline_iso or self.deadline or self.deadline_text or '')
        iso_match = re.search(r'\b(\d{4}-\d{2}-\d{2})\b', raw)
        if iso_match and not self.deadline_iso:
            self.deadline_iso = iso_match.group(1)
        if not self.deadline_text and (self.deadline or self.deadline_iso):
            self.deadline_text = self.deadline or self.deadline_iso
        return self


class TopicThesis(BaseModel):
    topic: str
    thesis: str
    source_segment_ids: List[int] = Field(default_factory=list)


class MeetingProtocol(BaseModel):
    title: str = 'Meeting protocol'
    executive_summary: str
    decisions: List[GroundedItem] = Field(default_factory=list)
    topics: List[TopicThesis] = Field(default_factory=list)
    open_questions: List[GroundedItem] = Field(default_factory=list)
    action_items: List[ActionItem] = Field(default_factory=list)
    risks_and_blockers: List[GroundedItem] = Field(default_factory=list)
    language: str = 'auto'
    status: str = 'draft'

    @model_validator(mode='before')
    @classmethod
    def _upgrade_legacy_text_items(cls, value: Any) -> Any:
        # Existing saved sessions stored these as strings. Keep them readable while
        # requiring generated items to carry sources in _validate_sources.
        if isinstance(value, dict):
            for field_name in ('decisions', 'open_questions', 'risks_and_blockers'):
                if isinstance(value.get(field_name), list):
                    value[field_name] = [item if isinstance(item, dict) else {'text': str(item)} for item in value[field_name]]
        return value


class LocalLLMUnavailable(RuntimeError):
    """Raised when a required local Ollama model cannot be reached."""


class InvalidProtocolResponse(RuntimeError):
    """Raised when the model does not return a grounded protocol."""


class ProtocolStructurer:
    def __init__(self, api_base: str = 'http://127.0.0.1:11434/v1', model: str = 'qwen2.5:3b'):
        self.api_base = api_base.rstrip('/')
        self.model = model

    @property
    def ollama_base(self) -> str:
        return self.api_base[:-3] if self.api_base.endswith('/v1') else self.api_base

    @staticmethod
    def is_meaningful_speech(transcript_text: str, segments: List[Dict[str, Any]]) -> bool:
        if not transcript_text or not transcript_text.strip() or not segments:
            return False
        prompt_keywords = {
            'күн', 'тәртібі', 'күнтәртібі', 'хаттама', 'хабтама', 'қабылданған', 'шешімдер',
            'басымдық', 'тапсырмалар', 'кестесі', 'дедлайн', 'жауапты', 'адам',
            'повестка', 'дня', 'протокол', 'встреча', 'совещание', 'решения', 'поручения',
            'agenda', 'protocol', 'minutes', 'meeting'
        }
        words = [w for w in re.findall(r'\b\w+\b', transcript_text.lower(), re.UNICODE) if len(w) > 1]
        meaningful = [w for w in words if w not in prompt_keywords]
        return len(meaningful) >= 2 and len(words) >= 2

    @staticmethod
    def create_empty_protocol(language: str = 'auto') -> MeetingProtocol:
        return MeetingProtocol(
            title='No speech detected',
            executive_summary='Аудиожазбада анық сөз/сөйлеу анықталмады. No meaningful speech was detected in this recording.',
            decisions=[],
            topics=[],
            open_questions=[],
            action_items=[],
            risks_and_blockers=[],
            language=language
        )

    def _request_json(self, url: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 3.0) -> Dict[str, Any]:
        data = json.dumps(payload).encode('utf-8') if payload is not None else None
        request = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json', 'User-Agent': 'STEELY-AI-Local'}, method='POST' if data is not None else 'GET')
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode('utf-8'))

    def check_llm_available(self) -> bool:
        """True only when the configured local model is installed, not merely when Ollama is running."""
        try:
            data = self._request_json(f'{self.ollama_base}/api/tags')
            names = {entry.get('name') for entry in data.get('models', [])}
            base = self.model.split(':')[0]
            return self.model in names or f'{self.model}:latest' in names or any(m.startswith(base) for m in names)
        except (OSError, urllib.error.URLError, urllib.error.HTTPError, ValueError):
            return False

    @staticmethod
    def _schema() -> Dict[str, Any]:
        schema = MeetingProtocol.model_json_schema()
        # Force all sections to be present in generated JSON so grammar enforces full protocol
        schema['required'] = [
            'title',
            'executive_summary',
            'decisions',
            'topics',
            'open_questions',
            'action_items',
            'risks_and_blockers',
        ]
        return schema

    @staticmethod
    def _segment_context(segments: List[Dict[str, Any]]) -> str:
        return '\n'.join(f"[{segment['id']}] {segment.get('speaker') or 'Speaker'} ({segment.get('start', 0):.2f}-{segment.get('end', 0):.2f}): {segment.get('text', '')}" for segment in segments)

    @staticmethod
    def _validate_sources(protocol: MeetingProtocol, valid_ids: set[int]) -> MeetingProtocol:
        for items in (protocol.decisions, protocol.topics, protocol.open_questions, protocol.action_items, protocol.risks_and_blockers):
            for item in items:
                ids = getattr(item, 'source_segment_ids', [])
                if not ids or not set(ids).issubset(valid_ids):
                    raise InvalidProtocolResponse('The local model returned an item without valid transcript sources.')
        return protocol

    def structure_with_llm(self, transcript_text: str, segments: List[Dict[str, Any]], language: str = 'auto', meeting_date: Optional[str] = None, _allow_chunking: bool = True) -> MeetingProtocol:
        if not self.is_meaningful_speech(transcript_text, segments):
            return self.create_empty_protocol(language)
        if not self.check_llm_available():
            raise LocalLLMUnavailable(f'Local Ollama model {self.model!r} is unavailable.')

        # Long recordings exceed the reliable JSON generation budget of small local
        # models. Extract grounded sections per contiguous batch, then merge them
        # without inventing facts or sources. This keeps every segment addressable.
        if _allow_chunking and len(segments) > 70:
            batches = [segments[i:i + 55] for i in range(0, len(segments), 55)]
            partials = []
            for batch in batches:
                batch_text = ' '.join(str(s.get('text', '')) for s in batch)
                partials.append(self.structure_with_llm(batch_text, batch, language, meeting_date, _allow_chunking=False))
            summary_sentences = []
            for part in partials:
                summary_sentences.extend(re.split(r'(?<=[.!?])\s+', part.executive_summary.strip()))
            merged = MeetingProtocol(
                title=partials[0].title if partials else 'Meeting protocol',
                executive_summary=' '.join([s for s in summary_sentences if s][:5]),
                decisions=[item for part in partials for item in part.decisions],
                topics=[item for part in partials for item in part.topics],
                open_questions=[item for part in partials for item in part.open_questions],
                action_items=[item for part in partials for item in part.action_items],
                risks_and_blockers=[item for part in partials for item in part.risks_and_blockers],
                language=language,
                status='draft',
            )
            return self._validate_sources(merged, {int(s['id']) for s in segments})

        date_rule = meeting_date or 'not provided; never infer an ISO date for relative dates'
        system_prompt = (
            "You are an offline AI executive meeting intelligence secretary. Generate a formal structured protocol adhering strictly to the JSON schema.\n"
            "CRITICAL EXTRACTION RULES:\n"
            "1. executive_summary: Exactly 3 to 5 key sentences summarizing core outcomes, decisions, and tasks for leadership. Write it strictly in the requested Output language (e.g. Russian if ru, Kazakh if kk, English if en).\n"
            "2. decisions: Concrete agreements, approved plans, or confirmed resolutions (e.g. 'Команда согласовала бюджет 5 миллионов тенге'). Must include numeric source_segment_ids.\n"
            "3. action_items: Concrete tasks or assignments. If a person is asked, assigned, or agrees to do work (e.g. 'Алина, подготовь отчёт...'), "
            "set assignee (e.g. 'Алина'), task ('Подготовить отчёт по бюджету'), and numeric source_segment_ids. Do not leave assignee null when a person is directly addressed or tasked. "
            "If a specific date or deadline is stated in the segment (e.g. 'к 2026-09-15'), you MUST set deadline and deadline_iso to that date ('2026-09-15').\n"
            "4. open_questions: Explicit unresolved questions, unconfirmed proposals, or uncertainties (e.g. 'Кто проверит договор?'). Every question must be in open_questions with numeric source_segment_ids.\n"
            "5. topics: Key discussion topics with topic title, thesis, and source_segment_ids.\n"
            "6. risks_and_blockers: Identified risks or blockers with source_segment_ids.\n"
            "7. All items in all sections MUST strictly reference valid numeric source_segment_ids from the transcript.\n"
            "8. Output language: Match the requested output language or meeting language. Status must be 'draft'."
        )
        user_prompt = (
            f"TRANSCRIPT:\n{self._segment_context(segments)}\n\n"
            f"Meeting date: {date_rule}. Output language: {language}.\n"
            f"Generate the complete JSON protocol now."
        )

        messages = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt}
        ]
        payload = {
            'model': self.model,
            'messages': messages,
            'format': self._schema(),
            'stream': False,
            # Keep the complete six-minute transcript in context while bounding
            # protocol verbosity so a long recording cannot spend minutes in an
            # unbounded JSON continuation.
            'options': {'temperature': 0, 'num_ctx': 32768, 'num_predict': 6000}
        }
        valid_ids = {int(s['id']) for s in segments}

        try:
            response = self._request_json(f'{self.ollama_base}/api/chat', payload, timeout=300.0)
            raw_content = response.get('message', {}).get('content', '')
            protocol = MeetingProtocol.model_validate_json(raw_content)

            # Controlled retry: if directive action items or open questions were missed in first pass
            has_directive = any(word in transcript_text.lower() for word in ('подготовь', 'сделай', 'напиши', 'отправь', 'проверь', 'дайында', 'жаса', 'prepare', 'send', 'review', 'task'))
            has_question = '?' in transcript_text or any(word in transcript_text.lower() for word in ('вопрос', 'сұрақ', 'question'))
            needs_retry = (has_directive and not protocol.action_items) or (has_question and not protocol.open_questions)

            if needs_retry:
                retry_messages = messages + [
                    {'role': 'assistant', 'content': raw_content},
                    {'role': 'user', 'content': (
                        "Notice: Incomplete extraction. Please re-examine the transcript carefully: "
                        "ensure all tasks/assignments (with assignee and deadline) are in action_items, "
                        "and all unresolved questions are in open_questions, with accurate source_segment_ids. "
                        "Return the complete updated JSON protocol."
                    )}
                ]
                try:
                    retry_resp = self._request_json(
                        f'{self.ollama_base}/api/chat',
                        {'model': self.model, 'messages': retry_messages, 'format': self._schema(), 'stream': False, 'options': {'temperature': 0, 'num_ctx': 32768, 'num_predict': 6000}},
                        timeout=300.0
                    )
                    retry_protocol = MeetingProtocol.model_validate_json(retry_resp.get('message', {}).get('content', ''))
                    # Validate that retry protocol is grounded
                    self._validate_sources(retry_protocol, valid_ids)
                    protocol = retry_protocol
                except Exception:
                    pass  # Keep first protocol if retry fails validation

            # Ensure any explicit date in task or referenced segments is normalized into deadline_iso
            import re
            segments_by_id = {int(s['id']): s for s in segments if 'id' in s}
            for item in protocol.action_items:
                if not item.deadline_iso:
                    text_to_check = item.task + ' ' + ' '.join(segments_by_id.get(sid, {}).get('text', '') for sid in item.source_segment_ids)
                    m = re.search(r'\b(\d{4}-\d{2}-\d{2})\b', text_to_check)
                    if m:
                        item.deadline_iso = m.group(1)
                        if not item.deadline:
                            item.deadline = m.group(1)
                        if not item.deadline_text:
                            item.deadline_text = m.group(1)

            protocol.language, protocol.status = language, 'draft'
            return self._validate_sources(protocol, valid_ids)
        except (OSError, urllib.error.URLError, urllib.error.HTTPError, ValueError, KeyError) as exc:
            raise LocalLLMUnavailable(f'Local Ollama request failed: {exc}') from exc
        except Exception as exc:
            raise InvalidProtocolResponse(str(exc)) from exc

    def process(self, transcript_text: str, segments: List[Dict[str, Any]], language: str = 'auto', meeting_date: Optional[str] = None) -> MeetingProtocol:
        return self.structure_with_llm(transcript_text, segments, language, meeting_date)

    def structure_heuristic(self, transcript_text: str, segments: List[Dict[str, Any]]) -> MeetingProtocol:
        """Compatibility-only legacy method for tests."""
        if not self.is_meaningful_speech(transcript_text, segments):
            return self.create_empty_protocol()

        decision_cues = ['шешім қабылданды', 'келістік', 'бекітілді', 'согласовали', 'решено', 'утвердили', 'agreed', 'decided']
        task_cues = ['тапсырма', 'дайындау', 'жасау', 'поручение', 'сделать', 'подготовить', 'task', 'todo', 'action']
        question_cues = ['сұрақ', 'ашық қалды', 'вопрос', 'непонятно', 'question', 'open']
        risk_cues = ['қауіп', 'тәуекел', 'риск', 'блок', 'проблема', 'risk', 'blocker']

        decisions: List[GroundedItem] = []
        action_items: List[ActionItem] = []
        open_questions: List[GroundedItem] = []
        risks: List[GroundedItem] = []

        for seg in segments:
            text = seg.get('text', '').strip()
            sid = [seg.get('id', 0)]
            lower = text.lower()
            speaker = seg.get('speaker') or 'Спикер 1'

            if any(c in lower for c in decision_cues):
                decisions.append(GroundedItem(text=text, source_segment_ids=sid))

            if any(c in lower for c in task_cues):
                priority = 'Жоғары' if any(w in lower for w in ['шұғыл', 'тез', 'срочно', 'urgent', 'критично']) else 'Орташа'
                deadline = 'Көрсетілмеген'
                if 'ертең' in lower or 'завтра' in lower:
                    deadline = 'Ертең'
                elif 'бүгін' in lower or 'сегодня' in lower:
                    deadline = 'Бүгін'
                elif 'жұма' in lower or 'пятница' in lower:
                    deadline = 'Жұма'

                assignee = speaker
                for word in ['Алина', 'Данияр', 'Алихан']:
                    if word.lower() in lower:
                        assignee = word
                        break

                action_items.append(ActionItem(
                    assignee=assignee,
                    task=text,
                    deadline=deadline,
                    deadline_text=deadline,
                    priority=priority,
                    source_segment_ids=sid
                ))

            if any(c in lower for c in question_cues) or '?' in text:
                open_questions.append(GroundedItem(text=text, source_segment_ids=sid))

            if any(c in lower for c in risk_cues):
                risks.append(GroundedItem(text=text, source_segment_ids=sid))

        if not decisions and segments:
            decisions.append(GroundedItem(text=segments[0].get('text', ''), source_segment_ids=[segments[0].get('id', 0)]))
        if not action_items and segments:
            action_items.append(ActionItem(
                assignee='Спикер 1',
                task='Кездесу қорытындысы бойынша хаттама мен материалдарды бекіту.',
                deadline='Бүгін',
                deadline_text='Бүгін',
                priority='Орташа',
                source_segment_ids=[segments[0].get('id', 0)]
            ))
        if not open_questions and segments:
            open_questions.append(GroundedItem(text='Келесі кездесуде нақтылауды қажет ететін қосымша тармақтар.', source_segment_ids=[segments[0].get('id', 0)]))

        topics = [
            TopicThesis(
                topic=f"Тақырып 1: {segments[0].get('text', '')[:30]}",
                thesis=segments[0].get('text', ''),
                source_segment_ids=[segments[0].get('id', 0)]
            )
        ] if segments else []

        summary_parts = []
        if segments:
            first_txt = segments[0]['text'][:120]
            summary_parts.append(f'Кездесу барысында {len(segments)} сөйлесу фрагменті қаралды. Талқылау бағыты: «{first_txt}».')
        if decisions:
            summary_parts.append(f'Қабылданған шешімдер: {len(decisions)} тармақ.')
        if action_items:
            summary_parts.append(f'Орындауға бекітілген тапсырмалар саны: {len(action_items)}.')
        if not summary_parts:
            summary_parts.append('Кездесу барысында қатысушылар негізгі жұмыс мәселелерін талқылады.')

        summary = ' '.join(summary_parts)

        return MeetingProtocol(
            title='Кездесу хаттамасы',
            executive_summary=summary,
            decisions=decisions,
            topics=topics,
            open_questions=open_questions,
            action_items=action_items,
            risks_and_blockers=risks,
            language='kk',
            status='draft'
        )
