"""시스템 이름 판별과 조사 대상 제한을 모델 백엔드와 독립적으로 적용한다."""
import json
import re
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path
from typing import Literal


def load_known_systems() -> frozenset[str]:
    """실제 모니터링 목록을 사용한다. 읽기 실패를 임의의 기본 대상으로 숨기지 않는다."""
    path = Path(__file__).resolve().parents[1] / "data/monitoring.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError("모니터링 시스템 목록이 비어 있거나 잘못되었습니다")
    return frozenset(data)


KNOWN_SYSTEMS = load_known_systems()
_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+)+")
_ALIAS_HINTS = {
    "결제": "payments-service", "인증": "auth-service", "캐시": "cache-service",
    "게이트웨이": "gateway-service", "로그": "log-service", "웹": "web-01",
}
_ALIAS = re.compile(r"(?:결제|인증|캐시|게이트웨이|로그|웹|그|해당)\s*(?:서비스|서버|시스템)")
_CHOICE_REPLY = re.compile(
    r"\s*(?:(?:네|예|응|맞아요|yes|ok)\s*[,，]?\s*)?"
    r"(?:\s|[,/&+]|와|과|랑|하고|및|그리고|and)*"
    r"(?:(?:으로|로|을|를)?\s*(?:선택|확인|진단)?\s*"
    r"(?:해\s*줘|해\s*주세요|할게요|입니다|이요|요)?)?[.!?]?\s*", re.IGNORECASE)


@dataclass(frozen=True)
class TargetResolution:
    """확정 대상과 확인이 필요한 이유를 구분한다. 추천은 조사 권한이 아니다."""
    targets: tuple[str, ...]
    reason: str | None = None
    suggestions: tuple[str, ...] = ()


def _diagnostic_identifier(token: str) -> bool:
    """명시적인 오류 코드·분위수 지표만 예외로 둔다. 미등록 서비스까지 무시하지 않는다."""
    return bool(
        re.fullmatch(r"(?:ERR|ERROR|HTTP)_[A-Z0-9]+(?:_[A-Z0-9]+)*", token)
        or re.fullmatch(r"p\d{1,2}(?:[._-](?:latency|duration|response|time|ms|seconds))+",
                        token, re.IGNORECASE)
    )


def _ambiguous_scope(query: str, known: tuple[str, ...]) -> bool:
    """시스템에 걸린 배제만 검사한다. 상태 설명의 'not confirmed' 등은 배제가 아니다."""
    for name in known:
        escaped = re.escape(name)
        if re.search(
            escaped + r"(?:은|는|을|를|이|가|의)?\s*(?:"
            r"말고|빼(?:\s*(?:주|줘)|고)|제외|아니라|아니고|아닌|아냐|아니야|대신|"
            r"(?:조사|확인|진단)(?:은|는|을|를)?\s*(?:하)?지\s*(?:말|마|않))", query
        ):
            return True
        if re.search(
            r"\b(?:except|excluding|exclude|instead\s+of|not|do\s+not|don't)"
            r"\s+(?:(?:investigate|diagnose|check|monitor)\s+)?" + escaped
            + r"(?![A-Za-z0-9_.-])", query, re.IGNORECASE
        ):
            return True
    return bool(re.search(
        r"(?<![가-힣A-Za-z0-9])(?:그|이전|다른|해당)\s*(?:서비스|시스템|서버)|나머지", query))


def resolve_targets(query: str) -> TargetResolution:
    """정확한 식별자만 인정하며 오타·배제 표현·불명확한 지칭은 사용자에게 돌린다."""
    identifiers = list(dict.fromkeys(_IDENTIFIER.findall(query)))
    known = tuple(name for name in identifiers if name in KNOWN_SYSTEMS)
    unknown = [name for name in identifiers
               if name not in KNOWN_SYSTEMS and not _diagnostic_identifier(name)]
    suggestions = tuple(dict.fromkeys(
        [name for token in unknown
         for name in get_close_matches(token, sorted(KNOWN_SYSTEMS), n=1, cutoff=0.65)]
        + [name for label, name in _ALIAS_HINTS.items()
           if re.search(label + r"\s*(?:서비스|서버)", query)
           and name in KNOWN_SYSTEMS and name not in known]
    ))
    if unknown:
        return TargetResolution((), "unknown_system", suggestions)
    if _ambiguous_scope(query, known):
        return TargetResolution((), "ambiguous_scope", known)
    if suggestions:
        return TargetResolution((), "alias_requires_confirmation", suggestions)
    return TargetResolution(known, None if known else "missing_system")


_REFERENCE = re.compile(r"(?<![가-힣A-Za-z0-9])(?:그|해당)\s*(?:서비스|시스템|서버)(?P<plural>\s*들)?")
_OTHER_SCOPE = re.compile(r"이전|다른|나머지|말고|빼고|빼\s*(?:줘|주)|제외|아니|대신")
_CLOSING = re.compile(r"고마|고맙|감사|이름이\s*(?:뭐|무엇)")
_CONTINUATION = re.compile(r"조치|대응|해결|원인|재시작|롤백|증설|런북")
_SYMPTOM = re.compile(
    r"CPU|메모리|디스크|네트워크|패킷|커넥션|응답|지연|느려|느리|급증|다운|오류|에러|누수|타임아웃|"
    r"\b(?:memory|disk|network|latency|timeout|error|down)\b", re.IGNORECASE)


def resolve_followup(query: str, previous: tuple[str, ...]) -> TargetResolution | None:
    """이전 진단을 이어가는 질문이면 대상 또는 추천을, 별개의 질문이면 None을 반환한다.

    '그 서비스'처럼 직접 가리킨 표현만 확정한다. 대상 없이 조치·원인만 묻는 질문이나
    여러 시스템 중 하나를 가리키는 표현은 이전 대상을 추천하고 사용자에게 확인한다.
    """
    resolved = resolve_targets(query)
    if (resolved.reason not in ("missing_system", "ambiguous_scope") or resolved.suggestions
            or _OTHER_SCOPE.search(query) or _CLOSING.search(query)):
        return None
    reference = _REFERENCE.search(query)
    if reference and (len(previous) == 1 or reference["plural"]):
        return TargetResolution(previous)
    if reference or _CONTINUATION.search(query):
        return TargetResolution((), resolved.reason, previous)
    return None


def confirmation_suggestions(query: str, previous: tuple[str, ...]) -> list[str]:
    """확인이 필요한 질문에 추천할 시스템. 화면을 새로고침해도 같은 추천을 다시 만들 수 있다."""
    resolved = resolve_targets(query)
    followup = resolve_followup(query, previous) if previous else None
    return list(resolved.suggestions or (followup.suggestions if followup else ()))


def confirmed_query(query: str, targets: tuple[str, ...]) -> str:
    """원문에 오타·지시 표현이 있어도 확정한 목록을 모델이 알 수 있게 덧붙인다."""
    return query + "\n확정된 조사 대상: " + ", ".join(targets)


def with_previous_question(query: str, question: str, previous_question: str) -> tuple[str, str]:
    """증상이 없는 후속 질문에만 이전 질문을 붙인다. (모델용 질문, 다음에 이어받을 질문)을 반환한다.

    새 증상을 말한 질문에 이전 증상을 섞으면 다른 장애의 런북이 검색된다.
    """
    if _SYMPTOM.search(question):
        return query, question
    return (query + "\n이전 질문(맥락 참고용이며 관측 근거 아님): " + previous_question,
            previous_question)


@dataclass(frozen=True)
class FollowupDecision:
    """확인 대기의 응답을 한 번만 판별해 선택/재질문/취소/새 질문 중 하나로 보낸다."""
    kind: Literal["select", "clarify", "cancel", "new_request"]
    targets: tuple[str, ...] = ()


def classify_followup(query: str) -> FollowupDecision:
    """공손한 선택 표현은 재개하고, 불확실한 선택으로 원래 질문을 삭제하지 않는다."""
    query = query.strip()
    if re.fullmatch(r"(?:취소(?:해\s*줘|해\s*주세요)?|cancel)[.!?]?", query, re.IGNORECASE):
        return FollowupDecision("cancel")
    resolved = resolve_targets(query)
    rest = _IDENTIFIER.sub("", query)
    if _CHOICE_REPLY.fullmatch(rest):
        return (FollowupDecision("select", resolved.targets) if resolved.targets
                else FollowupDecision("clarify"))
    # 새 증상·명시적인 새 요청은 이전 증상과 섞지 않는다.
    if re.search(r"CPU|메모리|디스크|장애|급증|지연|느려|느리|오류|원인|상태|"
                 r"새\s*(?:질문|요청)|새로|런북|절차|설명|"
                 r"\b(?:memory|disk|latency|error|new\s+question)\b", query, re.IGNORECASE):
        return FollowupDecision("new_request")
    # 등록 시스템이 확정된 문장은 증상 표현과 무관하게 새 요청이다. 추측 표현은 선택으로 보지 않는다.
    if (resolved.targets and resolved.reason is None
            and not re.search(r"아마|일\s*거|\b(?:maybe|probably)\b", query, re.IGNORECASE)):
        return FollowupDecision("new_request")
    if (_IDENTIFIER.search(query) or _ALIAS.search(query)
            or re.fullmatch(r"(?:네|응|예|맞아|맞아요|확인|yes|ok)[.!?]?", query, re.IGNORECASE)):
        return FollowupDecision("clarify")
    # 일반 대화는 키워드 목록에 가두지 않는다.
    return FollowupDecision("new_request")


def load_runbook_titles(retriever=None) -> tuple[str, ...]:
    """그래프 생성 시 색인의 원문을 재사용한다. 검색기 없는 비교 경로만 파일을 한 번 읽는다."""
    documents = getattr(retriever, "documents", None)
    texts = ([document.text for document in documents.values()] if documents is not None else
             [path.read_text(encoding="utf-8") for path in
              (Path(__file__).resolve().parents[1] / "data/runbooks").glob("*.md")])
    titles = []
    for text in texts:
        lines = text.splitlines()
        if not lines or not lines[0].startswith("# Runbook: "):
            continue
        title = " ".join(lines[0].removeprefix("# Runbook: ").split())
        titles.append(title)
    return tuple(titles)


_TITLE_REQUEST = re.compile(r"(.+) (?:찾아줘|찾아주세요|보여줘|보여주세요)[.!?]?")


def requested_titles(query: str, system_name: str = "") -> set[str]:
    """'<제목>을 찾아줘' 형태의 질문이 가리킬 수 있는 제목(소문자)을 돌려준다. 아니면 비어 있다.

    제목마다 정규식을 만들면 런북 1만 개에서 요청마다 서버가 0.8초씩 멈추므로 문자열로 비교한다.
    """
    request = _TITLE_REQUEST.fullmatch(" ".join(query.split()))
    if not request:
        return set()
    titles = {request[1].lower()}
    if system_name:
        name = re.escape(system_name.lower())
        titles |= {re.sub(rf"^{name}(?:의)? ", "", title) for title in titles}
    return titles | {title[:-1] for title in titles if title.endswith(("를", "을"))}


def is_runbook_request(query: str, titles: tuple[str, ...]) -> bool:
    """시작 때 확보한 제목으로만 검사하므로 요청 경로에서 파일을 읽지 않는다."""
    requested = requested_titles(query)
    return bool(requested) and any(title.lower() in requested for title in titles)


def research_tasks(targets: tuple[str, ...] | list[str]) -> list[dict]:
    """확정된 대상마다 정확히 하나의 조사 작업을 만든다."""
    return [
        {"id": f"task-{i}", "agent": "research", "kind": "monitoring",
         "target": target, "status": "pending"}
        for i, target in enumerate(dict.fromkeys(targets))
    ]
