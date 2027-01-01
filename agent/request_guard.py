"""인증이 없는 로컬 서버를 다른 웹사이트가 사용자 브라우저로 이용하지 못하게 막는다."""
import os

from fastapi import FastAPI, HTTPException, Request
from starlette.middleware.trustedhost import TrustedHostMiddleware

MAX_MESSAGE_CHARS = 4000  # 긴 질문은 모델 비용으로 이어진다. 알림이나 로그 일부를 붙여 넣기에는 충분하다.
MAX_THREAD_ID_CHARS = 200


def reject_cross_site(request: Request) -> None:
    """브라우저가 붙이는 Sec-Fetch-Site만 검사한다. 헤더가 없는 curl·프록시는 허용한다."""
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "다른 사이트에서 보낸 요청은 허용하지 않습니다.")


def allow_known_hosts(app: FastAPI) -> None:
    """허용한 주소로 들어온 요청만 받는다.

    악성 사이트가 자기 도메인을 127.0.0.1로 바꿔 연결하면 같은 사이트의 요청으로 보여 위 검사를 지나간다.
    이때도 Host 헤더에는 그 도메인이 남는다.
    """
    extra = [host.strip() for host in os.environ.get("ALLOWED_HOSTS", "").split(",") if host.strip()]
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", *extra])
