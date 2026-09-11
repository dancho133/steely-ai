import re
import json
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class MeetingRAGChat:
    def __init__(self, api_base: str = 'http://127.0.0.1:11434/v1', model: str = 'qwen2.5:3b'):
        self.api_base = api_base.rstrip('/')
        self.model = model
        self.segments: List[Dict[str, Any]] = []
        self.summary: str = ''
        self.full_text: str = ''
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None

    def index_transcript(self, segments: List[Dict[str, Any]], summary: str = '', full_text: str = ''):
        self.segments = segments
        self.summary = summary
        self.full_text = full_text or (' '.join(s.get('text', '') for s in segments))
        if not segments:
            self.vectorizer = None
            self.tfidf_matrix = None
            return

        corpus = [s.get('speaker', '') + ': ' + s.get('text', '') for s in segments]
        # Subword char_wb n-grams robustly match inflections across Kazakh, Russian, and English
        self.vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=1)
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.segments or self.vectorizer is None or self.tfidf_matrix is None:
            return []
        try:
            q_vec = self.vectorizer.transform([query])
            sims = cosine_similarity(q_vec, self.tfidf_matrix)[0]
            top_indices = sims.argsort()[::-1][:top_k]
            
            results = []
            for idx in top_indices:
                score = float(sims[idx])
                if score > 0.04:
                    seg = dict(self.segments[idx])
                    seg['relevance_score'] = round(score, 3)
                    results.append(seg)
            return results
        except Exception:
            return []

    def format_time(self, seconds: float) -> str:
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f'{m:02d}:{s:02d}'

    def detect_language(self, text: str) -> str:
        text_lower = text.lower()
        # Kazakh unique characters or keywords
        kz_chars = set('әіңғүұқөһ')
        if any(c in kz_chars for c in text_lower):
            return 'kk'
        kz_keywords = ['не туралы', 'не айтылды', 'не деді', 'қандай', 'кім', 'болды', 'жоқ', 'барма', 'хаттама']
        if any(kw in text_lower for kw in kz_keywords):
            return 'kk'
        
        # Russian / Cyrillic
        if re.search(r'[а-яё]', text_lower):
            return 'ru'
        
        return 'en'

    def is_conversational_or_summary_query(self, query: str) -> bool:
        q = query.lower().strip()
        patterns = [
            r'что (она|он|они|спикер|человек|девушка) говорит',
            r'о ч[её]м (речь|говорится|видео|аудио|разговор|встреча|диалог)',
            r'перескажи',
            r'пересказ',
            r'в ч[её]м суть',
            r'кратко',
            r'кто (говорит|выступает|слышен)',
            r'что обсуждали',
            r'расскажи',
            r'обобщи',
            r'резюме',
            r'общий смысл',
            r'главное',
            r'не туралы',
            r'не айтылды',
            r'не деді',
            r'кім сөйледі',
            r'қысқаша',
            r'мәні не',
            r'не айтып жатыр',
            r'мазмұны',
            r'what (is|are) (she|he|they) saying',
            r'what is (this|it) about',
            r'summarize',
            r'summary',
            r'overview',
            r'tell me about',
            r'who is speaking'
        ]
        return any(re.search(p, q) for p in patterns)

    def is_llm_available(self) -> bool:
        try:
            url = f"{self.api_base}/models"
            req = urllib.request.Request(url, headers={'User-Agent': 'MeetingRAG'})
            with urllib.request.urlopen(req, timeout=0.6) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _query_local_llm(self, user_query: str, context_str: str, lang: str) -> Optional[str]:
        """Queries local Ollama / OpenAI-compatible endpoint with multilingual system prompt."""
        if not self.is_llm_available():
            return None
        if lang == 'ru':
            system_prompt = (
                "Ты — исполнительный ИИ-ассистент анализа совещаний и аудиозаписей. "
                "Отвечай строго на русском языке. Базируй ответ исключительно на приведённом транскрипте встречи. "
                "Указывай спикеров и временные рамки [мм:сс]. Не придумывай того, чего не было в речи."
            )
            user_prompt = f"Вопрос: {user_query}\n\nТранскрипт аудиозаписи:\n{context_str}\n\nОтвет:"
        elif lang == 'kk':
            system_prompt = (
                "Сіз — кездесулер мен аудиожазбаларды талдайтын тәжірибелі ИИ-хатшысыз. "
                "Қатаң түрде қазақ тілінде жауап беріңіз. Төмендегі транскриптке сүйене отырып, спикер мен таймкодтарды [мм:сс] "
                "көрсете отырып нақты жауап беріңіз."
            )
            user_prompt = f"Сұрақ: {user_query}\n\nКездесу үзінділері:\n{context_str}\n\nЖауап:"
        else:
            system_prompt = (
                "You are an executive meeting intelligence AI assistant. "
                "Answer clearly in English based strictly on the transcript below, citing speakers and timestamps [mm:ss]."
            )
            user_prompt = f"Question: {user_query}\n\nTranscript:\n{context_str}\n\nAnswer:"

        payloads = [
            # Standard OpenAI chat completions endpoint (Ollama /v1)
            {
                'url': f"{self.api_base}/chat/completions",
                'body': {
                    'model': self.model,
                    'messages': [
                        {'role': 'system', 'content': system_prompt},
                        {'role': 'user', 'content': user_prompt}
                    ],
                    'temperature': 0.1,
                    'max_tokens': 350
                }
            },
            # Direct Ollama /api/chat endpoint fallback
            {
                'url': f"{self.api_base.replace('/v1', '')}/api/chat",
                'body': {
                    'model': self.model,
                    'messages': [
                        {'role': 'system', 'content': system_prompt},
                        {'role': 'user', 'content': user_prompt}
                    ],
                    'stream': False,
                    'options': {'temperature': 0.1}
                }
            }
        ]

        for p in payloads:
            try:
                body_bytes = json.dumps(p['body']).encode('utf-8')
                req = urllib.request.Request(p['url'], data=body_bytes, headers={'Content-Type': 'application/json'}, method='POST')
                with urllib.request.urlopen(req, timeout=7.0) as resp:
                    resp_data = json.loads(resp.read().decode('utf-8'))
                    if 'choices' in resp_data and resp_data['choices']:
                        ans = resp_data['choices'][0]['message']['content'].strip()
                        if ans:
                            return ans
                    if 'message' in resp_data and 'content' in resp_data['message']:
                        ans = resp_data['message']['content'].strip()
                        if ans:
                            return ans
            except Exception:
                continue

        return None

    def answer_query(self, query: str) -> Dict[str, Any]:
        query_clean = query.strip()
        if not self.segments:
            return {
                'answer': 'Кездесу транскрипті әлі жүктелмеді немесе бос.',
                'sources': []
            }

        lang = self.detect_language(query_clean)
        is_global = self.is_conversational_or_summary_query(query_clean)
        top_matches = self.search(query_clean, top_k=4)

        # If it's a global query or if specific matches are weak, provide broad context
        if is_global or not top_matches:
            # Gather representative segments from the entire conversation
            step = max(1, len(self.segments) // 5)
            context_segments = self.segments[::step][:5]
            if not context_segments:
                context_segments = self.segments[:5]
        else:
            context_segments = top_matches

        # Prepare formatted context snippets and source objects
        sources = []
        snippets = []
        for s in context_segments:
            time_tag = self.format_time(s.get('start', 0.0)) + ' - ' + self.format_time(s.get('end', 0.0))
            spk = s.get('speaker', 'Спикер 1')
            txt = s.get('text', '').strip()
            sources.append({
                'speaker': spk,
                'time': time_tag,
                'timestamp': time_tag,
                'text': txt
            })
            snippets.append(f'[{time_tag}] {spk}: {txt}')

        context_str = '\n'.join(snippets)
        if self.summary:
            context_str = f'Түйіндеме / Summary: {self.summary}\n\n' + context_str

        # Try local LLM (Ollama)
        llm_reply = self._query_local_llm(query_clean, context_str, lang)
        if llm_reply:
            return {
                'answer': llm_reply,
                'sources': sources
            }

        # Deterministic intelligent fallback when local LLM is offline or busy
        speakers = sorted(list(set(s.get('speaker', 'Спикер 1') for s in self.segments)))
        spk_list_str = ', '.join(speakers)
        total_time_str = f"{self.format_time(self.segments[0].get('start', 0.0))} — {self.format_time(self.segments[-1].get('end', 0.0))}"

        if is_global or not top_matches:
            key_quotes = [f'• [{s["time"]}] {s["speaker"]}: «{s["text"][:120]}»' for s in sources[:3]]
            quotes_block = '\n'.join(key_quotes)

            if lang == 'ru':
                summary_part = f"\nКраткое резюме: {self.summary}\n" if self.summary else ""
                fallback_ans = (
                    f"В аудиозаписи выступает {spk_list_str} (хронометраж: {total_time_str}).{summary_part}\n"
                    f"Основные моменты речи:\n{quotes_block}"
                )
            elif lang == 'kk':
                summary_part = f"\nҚысқаша түйіндеме: {self.summary}\n" if self.summary else ""
                fallback_ans = (
                    f"Аудиожазбада {spk_list_str} сөйлейді (уақыты: {total_time_str}).{summary_part}\n"
                    f"Негізгі айтылған ойлар:\n{quotes_block}"
                )
            else:
                summary_part = f"\nExecutive summary: {self.summary}\n" if self.summary else ""
                fallback_ans = (
                    f"The recording features {spk_list_str} (timeframe: {total_time_str}).{summary_part}\n"
                    f"Key spoken points:\n{quotes_block}"
                )
            return {
                'answer': fallback_ans,
                'sources': sources
            }

        # Specific matched query fallback
        primary = sources[0]
        if lang == 'ru':
            ans = f"{primary['speaker']} [{primary['time']}]: «{primary['text']}»"
        elif lang == 'kk':
            ans = f"{primary['speaker']} [{primary['time']}]: «{primary['text']}»"
        else:
            ans = f"{primary['speaker']} [{primary['time']}]: \"{primary['text']}\""

        return {
            'answer': ans,
            'sources': sources
        }