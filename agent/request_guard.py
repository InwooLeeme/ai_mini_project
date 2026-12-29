"""비용이 드는 요청을 다른 웹사이트가 사용자 브라우저로 대신 보내지 못하게 막는다."""
from fastapi import HTTPException, Request


def reject_cross_site(request: Request) -> None:
    """브라우저가 붙이는 Sec-Fetch-Site만 검사한다. 헤더가 없는 curl·프록시는 허용한다."""
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "다른 사이트에서 보낸 요청은 허용하지 않습니다.")
