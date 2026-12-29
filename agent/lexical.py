"""임베딩 모델 없이 많은 런북에서 후보를 좁히는 키워드 검색(BM25).

최종 근거 판단은 선택 모델이 하므로, 이 단계의 목표는 정답을 후보 안에 남기는 것이다.
역색인을 쓰므로 검색 시간은 전체 문서 수가 아니라 검색어가 등장하는 문서 수에 비례한다.
"""
import math
import re
from collections import Counter, defaultdict

TITLE_WEIGHT = 3
# 모니터링 알림은 영어, 런북은 한국어라 겹치는 단어가 없다. 자주 쓰는 운영 용어만 이어 준다.
OPS_TERMS = {
    "memory": "메모리", "heap": "힙", "leak": "누수", "disk": "디스크", "storage": "디스크",
    "space": "용량", "latency": "지연", "slow": "지연", "timeout": "타임아웃", "timed": "타임아웃",
    "network": "네트워크", "packet": "네트워크", "connection": "커넥션", "pool": "풀",
    "database": "db", "certificate": "인증서", "throughput": "처리량", "restart": "재시작",
    "deploy": "배포", "deployment": "배포",
}


def tokenize(text: str) -> list[str]:
    """영어는 단어, 한국어는 두 글자 조각으로 나눈다. 조사가 붙어도 어간이 일치한다."""
    text = text.lower()
    tokens = re.findall(r"[a-z][a-z0-9]*|[0-9]+", text)
    for word in re.findall(r"[가-힣]+", text):
        tokens += [word[i:i + 2] for i in range(max(1, len(word) - 1))]
    return tokens


def query_terms(text: str) -> set[str]:
    terms = set(tokenize(text))
    for word in terms & OPS_TERMS.keys():
        terms.update(tokenize(OPS_TERMS[word]))
    return terms


class LexicalIndex:
    """서버 시작 시 한 번 만드는 메모리 역색인."""

    def __init__(self, texts: dict[str, str]):
        self.ids = sorted(texts)
        self._postings = defaultdict(list)
        self._lengths = []
        for position, document_id in enumerate(self.ids):
            text = texts[document_id]
            counts = Counter(tokenize(text))
            for token in tokenize(text.partition("\n")[0]):
                counts[token] += TITLE_WEIGHT
            self._lengths.append(sum(counts.values()))
            for token, count in counts.items():
                self._postings[token].append((position, count))
        self._average = sum(self._lengths) / len(self._lengths) or 1

    def _rank(self, text: str, limit: int) -> list[tuple[str, float]]:
        scores = defaultdict(float)
        for term in query_terms(text):
            postings = self._postings.get(term)
            if not postings:
                continue
            rarity = math.log(1 + (len(self.ids) - len(postings) + 0.5) / (len(postings) + 0.5))
            for position, count in postings:
                length = 0.25 + 0.75 * self._lengths[position] / self._average
                scores[position] += rarity * count * 2.2 / (count + 1.2 * length)
        best = sorted(scores, key=lambda position: (-scores[position], position))[:limit]
        return [(self.ids[position], scores[position]) for position in best]

    def search(self, queries: list[str], limit: int) -> list[tuple[str, float]]:
        """질문과 알림을 각각 검색해 번갈아 뽑는다.

        한 검색어로 합치면 단서가 많은 증상이 다른 증상의 문서를 후보에서 밀어낸다.
        문서가 limit개 이하이면 걸러낼 이유가 없으므로 전부 후보로 돌려준다.
        """
        rankings = [self._rank(query, limit) for query in queries]
        picked = {}
        for rank in range(limit):
            for ranking in rankings:
                if rank < len(ranking) and len(picked) < limit:
                    picked.setdefault(*ranking[rank])
        if len(self.ids) <= limit:
            for document_id in self.ids:
                picked.setdefault(document_id, 0.0)
        return list(picked.items())
