"""많은 런북에서도 후보에 정답이 남고, 요청이 서버를 오래 멈추지 않는지 검사한다."""
import json
import random
import time
from pathlib import Path

import pytest

from agent.lexical import LexicalIndex, query_terms
from agent.targets import is_runbook_request, requested_titles

ROOT = Path(__file__).resolve().parents[1]
TOPICS = ["인증서 만료", "컨슈머 지연 누적", "복제 끊김", "배포 실패", "파드 재시작 반복", "레코드 오류",
          "업로드 실패", "배치 작업 누락", "스레드 데드락", "큐 적체", "세션 만료", "승인 실패", "백업 실패"]
SYSTEMS = ["주문", "정산", "회원", "상품", "배송", "추천", "알림", "검색", "쿠폰", "재고"]
STEPS = ["{s} 시스템의 {t} 여부를 확인한다.", "최근 배포와 설정 변경을 대조한다.", "로그와 오류율을 확인한다.",
         "CPU와 메모리 사용률이 정상인지 확인한다.", "디스크 여유 공간과 네트워크 상태를 점검한다.",
         "직전 버전으로 롤백한다.", "타임아웃과 재시도 설정을 확인한다.", "원인을 문서화한다."]


def corpus(size):
    """실제 런북 6개에, 같은 단어를 섞어 쓰는 다른 주제의 런북을 더한다."""
    texts = {p.stem: p.read_text(encoding="utf-8") for p in (ROOT / "data/runbooks").glob("*.md")}
    rng = random.Random(7)
    for i in range(size - len(texts)):
        system, topic = rng.choice(SYSTEMS), rng.choice(TOPICS)
        steps = [step.format(s=system, t=topic) for step in rng.sample(STEPS, 5)]
        texts[f"noise-{i}"] = "\n".join(
            [f"# Runbook: {system} {topic} 대응 절차 {i}", "", *(f"{n}. {s}" for n, s in enumerate(steps, 1))])
    return texts


def missed_cases(index):
    missed = []
    for name in ("rag-dataset.json", "rag-diagnostic-dataset.json"):
        for case in json.loads((ROOT / "tests/fixtures" / name).read_text(encoding="utf-8"))["cases"]:
            required = set(case.get("required_document_ids") or [])
            groups = {}
            for observation in case["input"].get("observations") or []:
                groups.setdefault(observation.get("system_name"), []).extend(observation.get("alerts") or [])
            found = {document_id for alerts in (list(groups.values()) or [[]])
                     for document_id, _ in index.search([case["input"]["query"], *alerts], 10)}
            if not required <= found:
                missed.append(case["id"])
    return missed


@pytest.mark.parametrize("size,allowed", [(6, 0), (1000, 1)])
def test_required_runbooks_stay_in_candidates(size, allowed):
    assert len(missed_cases(LexicalIndex(corpus(size)))) <= allowed


def test_strong_symptom_does_not_push_out_another_symptom():
    texts = {f"cpu-{i}": "# CPU 급증\nCPU CPU 확인" for i in range(20)} | {"disk": "# 디스크 부족\n정리"}
    found = LexicalIndex(texts).search(["현재 상태 확인", "CPU 91%", "disk space low"], 10)
    assert "disk" in dict(found) and len(found) == 10


def test_english_alert_matches_korean_term():
    assert {"메모", "모리"} <= query_terms("memory climbing")


@pytest.mark.parametrize("query,name,title", [
    ("CPU 급증 대응 절차를 찾아줘", "", "cpu 급증 대응 절차"),
    ("web-01의 CPU 급증 대응 절차  보여주세요.", "web-01", "cpu 급증 대응 절차")])
def test_requested_title_ignores_particle_and_system_name(query, name, title):
    assert title in requested_titles(query, name)


def test_ten_thousand_titles_do_not_block_the_server():
    titles = tuple(f"서비스 {i} 대응 절차" for i in range(10_000))
    started = time.perf_counter()
    assert not is_runbook_request("payments-service CPU 급증 원인 진단해줘", titles)
    assert is_runbook_request("서비스 9999 대응 절차를 찾아줘", titles)
    assert time.perf_counter() - started < 0.2
