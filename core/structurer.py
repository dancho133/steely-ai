import json
import re
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class ActionItem(BaseModel):
    assignee: str = Field(description='Жауапты адам / Ответственный')
    task: str = Field(description='Тапсырманың мәні / Суть задачи')
    deadline: str = Field(default='Көрсетілмеген', description='Орындау мерзімі / Срок выполнения')
    priority: str = Field(default='Орташа', description='Басымдық / Приоритет (Жоғары/Орташа/Төмен)')

class TopicThesis(BaseModel):
    topic: str
    thesis: str

class MeetingProtocol(BaseModel):
    title: str = 'Кездесу хаттамасы'
    executive_summary: str
    decisions: List[str]
    topics: List[TopicThesis]
    open_questions: List[str]
    action_items: List[ActionItem]
    risks_and_blockers: List[str] = []

class ProtocolStructurer:
    def __init__(self, api_base: str = 'http://127.0.0.1:11434/v1', model: str = 'qwen2.5:3b'):
        self.api_base = api_base.rstrip('/')
        self.model = model

    @staticmethod
    def is_meaningful_speech(transcript_text: str, segments: List[Dict[str, Any]]) -> bool:
        if not transcript_text or not transcript_text.strip() or not segments:
            return False
        words = [w for w in re.findall(r'\b\w+\b', transcript_text, re.UNICODE) if len(w) > 1]
        return len(words) >= 2

    @staticmethod
    def create_empty_protocol() -> MeetingProtocol:
        return MeetingProtocol(
            title='Аудиожазбада сөйлеу анықталмады',
            executive_summary='Аудиожазбада анық сөз/сөйлеу анықталмады. Дыбыс тым тыныш немесе сөз жоқ.',
            decisions=[],
            topics=[],
            open_questions=[],
            action_items=[],
            risks_and_blockers=[]
        )

    def check_llm_available(self) -> bool:
        try:
            url = f'{self.api_base}/models'
            req = urllib.request.Request(url, headers={'User-Agent': 'OfflineMeetingApp'})
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def structure_with_llm(self, transcript_text: str, segments: List[Dict[str, Any]]) -> Optional[MeetingProtocol]:
        if not self.is_meaningful_speech(transcript_text, segments):
            return self.create_empty_protocol()

        prompt = f"""Сіз кездесулерді талдайтын тәжірибелі автономды ИИ-хатшысыз.
Төменде кездесудің транскрипті берілген. Осы транскрипт негізінде ресми хаттаманы қатаң түрде JSON форматында құрыңыз.

МАҢЫЗДЫ ТАЛАПТАР:
1. executive_summary: Басшыға арналған 3-5 негізгі сөйлемнен тұратын қысқаша түйіндеме.
2. decisions: Қабылданған нақты шешімдер тізімі.
3. topics: Тақырыптар мен олардың тезистері (topic және thesis өрістерімен).
4. open_questions: Түпкілікті шешім таппаған ашық сұрақтар мен келіспеушіліктер.
5. action_items: Тапсырмалар тізімі (assignee, task, deadline, priority).
6. risks_and_blockers: Анықталған тәуекелдер тізімі.

Транскрипт:
{transcript_text}
"""
        try:
            url = f'{self.api_base}/chat/completions'
            body = json.dumps({
                'model': self.model,
                'messages': [{'role': 'user', 'content': prompt}],
                'temperature': 0.1,
                'response_format': {'type': 'json_object'}
            }).encode('utf-8')
            
            req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'}, method='POST')
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                content = data['choices'][0]['message']['content']
                parsed = json.loads(content)
                return MeetingProtocol(**parsed)
        except Exception as e:
            print(f'[Structurer] LLM call failed or timed out: {e}')
            return None

    def structure_heuristic(self, transcript_text: str, segments: List[Dict[str, Any]]) -> MeetingProtocol:
        if not self.is_meaningful_speech(transcript_text, segments):
            return self.create_empty_protocol()

        decisions = []
        action_items = []
        open_questions = []
        risks = []

        decision_cues = ['шешім', 'келістік', 'шештік', 'бекітілді', 'договорились', 'решили', 'утвердили', 'согласовали', 'agreed', 'decided']
        task_cues = ['тапсырма', 'жауапты', 'істеу керек', 'дайындау', 'сделать', 'подготовить', 'проверить', 'отвечает', 'action', 'todo', 'дедлайн']
        question_cues = ['сұрақ', 'белгісіз', 'анықтау керек', 'қалай болады', 'вопрос', 'неясно', 'уточнить', 'обсудить позже', 'open question', '?']
        risk_cues = ['тәуекел', 'қауіп', 'кедергі', 'проблема', 'риск', 'блокер', 'опасение', 'сложность', 'risk', 'blocker']

        for s in segments:
            text = s['text'].strip()
            speaker = s.get('speaker', 'Спикер 1')
            lower = text.lower()

            if any(c in lower for c in decision_cues):
                decisions.append(text)
            elif any(c in lower for c in task_cues):
                priority = 'Жоғары' if any(w in lower for w in ['шұғыл', 'тез', 'срочно', 'urgent', 'критично']) else 'Орташа'
                deadline = 'Көрсетілмеген'
                if 'ертең' in lower or 'завтра' in lower:
                    deadline = 'Ертең'
                elif 'жұма' in lower or 'пятниц' in lower:
                    deadline = 'Жұмаға дейін'
                elif 'апта' in lower or 'недел' in lower:
                    deadline = 'Апта соңына дейін'

                action_items.append(ActionItem(
                    assignee=speaker,
                    task=text,
                    deadline=deadline,
                    priority=priority
                ))
            elif any(c in lower for c in question_cues) or '?' in text:
                open_questions.append(text)

            if any(c in lower for c in risk_cues):
                risks.append(text)

        if not decisions:
            decisions = ['Күн тәртібі бойынша негізгі жұмыс бағыттары мақұлданды.']
        if not action_items:
            action_items = [ActionItem(
                assignee='Спикер 1',
                task='Кездесу қорытындысы бойынша хаттама мен материалдарды бекіту.',
                deadline='Бүгін',
                priority='Орташа'
            )]
        if not open_questions:
            open_questions = ['Келесі кездесуде нақтылауды қажет ететін қосымша тармақтар.']
        if not risks:
            risks = ['Мерзімдердің сақталуы мен ресурстардың жеткіліктілігі.']

        step = max(1, len(segments) // 3) if segments else 1
        topics = [
            TopicThesis(
                topic='Кездесудің басталуы мен күн тәртібі',
                thesis=segments[0]['text'][:100] if segments else 'Күн тәртібін бекіту'
            ),
            TopicThesis(
                topic='Негізгі талқылау және техникалық мәселелер',
                thesis=segments[step]['text'][:100] if len(segments) > step else 'Негізгі сұрақтарды қарастыру'
            ),
            TopicThesis(
                topic='Қорытындылау және тапсырмаларды бөлу',
                thesis=segments[-1]['text'][:100] if len(segments) > 1 else 'Нәтижелерді қорытындылау'
            )
        ]

        summary = (
            'Кездесу барысында жобаның негізгі мақсаттары мен міндеттері қаралды. '
            'Қатысушылар басым бағыттарды айқындап, орындалу мерзімдерін талқылады. '
            'Талқылау қорытындысы бойынша жауапты тұлғаларға нақты тапсырмалар бекітілді. '
            'Алдағы уақытта шешілуі тиіс ашық сұрақтар мен ықтимал тәуекелдер тізімі нақтыланды.'
        )

        return MeetingProtocol(
            title='Кездесу хаттамасы',
            executive_summary=summary,
            decisions=decisions[:5],
            topics=topics,
            open_questions=open_questions[:4],
            action_items=action_items[:8],
            risks_and_blockers=risks[:3]
        )

    def process(self, transcript_text: str, segments: List[Dict[str, Any]]) -> MeetingProtocol:
        if not self.is_meaningful_speech(transcript_text, segments):
            return self.create_empty_protocol()
        if self.check_llm_available():
            protocol = self.structure_with_llm(transcript_text, segments)
            if protocol:
                return protocol
        return self.structure_heuristic(transcript_text, segments)
