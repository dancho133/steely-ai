import json
import urllib.request
from typing import List, Dict, Any, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class MeetingRAGChat:
    def __init__(self, api_base: str = 'http://127.0.0.1:11434/v1', model: str = 'qwen2.5:3b'):
        self.api_base = api_base.rstrip('/')
        self.model = model
        self.segments: List[Dict[str, Any]] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None

    def index_transcript(self, segments: List[Dict[str, Any]]):
        self.segments = segments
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
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.tfidf_matrix)[0]
        top_indices = sims.argsort()[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            score = float(sims[idx])
            if score > 0.05:
                seg = dict(self.segments[idx])
                seg['relevance_score'] = round(score, 3)
                results.append(seg)
        return results

    def format_time(self, seconds: float) -> str:
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f'{m:02d}:{s:02d}'

    def answer_query(self, query: str) -> Dict[str, Any]:
        top_matches = self.search(query, top_k=3)
        if not top_matches:
            return {
                'answer': 'Кездесу транскриптінде бұл сұраққа қатысты нақты ақпарат табылмады.',
                'sources': []
            }

        sources = []
        context_snippets = []
        for s in top_matches:
            time_tag = self.format_time(s['start']) + ' - ' + self.format_time(s['end'])
            speaker = s.get('speaker', 'Спикер')
            quote = s['text']
            sources.append({
                'speaker': speaker,
                'time': time_tag,
                'text': quote
            })
            context_snippets.append('[' + time_tag + '] ' + speaker + ': ' + quote)

        context_str = '\n'.join(context_snippets)

        try:
            url = self.api_base + '/chat/completions'
            prompt = 'Кездесу үзінділеріне сүйене отырып, сұраққа нақты әрі қысқа жауап беріңіз.\nСпикер мен уақытты міндетті түрде көрсетіңіз. Өз ойыңыздан ештеңе қоспаңыз.\n\nСұрақ: ' + query + '\n\nКездесу үзінділері:\n' + context_str + '\n\nЖауап:'
            body = json.dumps({
                'model': self.model,
                'messages': [{'role': 'user', 'content': prompt}],
                'temperature': 0.1,
                'max_tokens': 200
            }).encode('utf-8')
            req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'}, method='POST')
            with urllib.request.urlopen(req, timeout=8.0) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                llm_ans = data['choices'][0]['message']['content'].strip()
                return {
                    'answer': llm_ans,
                    'sources': sources
                }
        except Exception:
            primary = sources[0]
            fallback_ans = primary['speaker'] + ' (' + primary['time'] + '): "' + primary['text'] + '"'
            return {
                'answer': fallback_ans,
                'sources': sources
            }