"""채팅 화면(web_chat.html)을 띄우고 /chat 요청을 server.py(:8100)로 중계한다.

화면과 API의 출처(origin)가 같아져 브라우저의 CORS 제약 없이 에이전트와 대화할 수 있다.
server.py는 8100에 미리 띄워 놓아야 한다.

실행:
    python3 web_demo_server.py        # http://localhost:8600 에서 채팅 화면 오픈
"""
import os
from pathlib import Path

import httpx
import uvicorn
from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from agent.request_guard import MAX_MESSAGE_CHARS, MAX_THREAD_ID_CHARS, allow_known_hosts, reject_cross_site

BACKEND = "http://127.0.0.1:8100"
HERE = Path(__file__).parent
# 인증이 없어 접속자가 모든 대화를 보고 과금 요청도 보낼 수 있다. 외부 공개는 명시할 때만 한다.
HOST = os.environ.get("WEB_HOST") or "127.0.0.1"

# 답변에 외부 이미지나 주소가 섞여도 브라우저가 이 서버 밖으로 요청을 보내지 못하게 한다.
# 화면 코드가 HTML 안에 있고 Vue가 실행 중에 템플릿을 컴파일하므로 inline과 eval은 허용한다.
CONTENT_SECURITY_POLICY = (
    "default-src 'none'; script-src 'self' 'unsafe-inline' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")

app = FastAPI()
allow_known_hosts(app)
# 인터넷이나 CDN이 막힌 곳에서도 화면이 열리도록 라이브러리를 직접 제공한다.
app.mount("/vendor", StaticFiles(directory=HERE / "vendor"), name="vendor")


@app.get("/")
async def index():
    return FileResponse(HERE / "web_chat.html", headers={"Content-Security-Policy": CONTENT_SECURITY_POLICY})


@app.get("/health")
async def proxy_health():
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.get(f"{BACKEND}/health")
    return JSONResponse(r.json(), status_code=r.status_code)


@app.get("/history")
async def proxy_history(thread_id: str):
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.get(f"{BACKEND}/history", params={"thread_id": thread_id})
    return JSONResponse(r.json(), status_code=r.status_code)


@app.get("/threads")
async def proxy_threads():
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.get(f"{BACKEND}/threads")
    return JSONResponse(r.json(), status_code=r.status_code)


@app.post("/chat", dependencies=[Depends(reject_cross_site)])
async def proxy_chat(req: Request):
    body = await req.body()
    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(f"{BACKEND}/chat", content=body,
                              headers={"content-type": "application/json"})
    return JSONResponse(r.json(), status_code=r.status_code)


@app.get("/chat/stream", dependencies=[Depends(reject_cross_site)])
async def proxy_stream(message: str = Query(max_length=MAX_MESSAGE_CHARS),
                       thread_id: str = Query("web-demo", max_length=MAX_THREAD_ID_CHARS)):
    async def relay():
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "GET", f"{BACKEND}/chat/stream",
                params={"message": message, "thread_id": thread_id},
            ) as upstream:
                async for chunk in upstream.aiter_bytes():
                    yield chunk

    return StreamingResponse(relay(), media_type="text/event-stream")


if __name__ == "__main__":
    print("브라우저에서 http://localhost:8600 을 열어보세요 (server.py가 8100에 떠 있어야 합니다)")
    uvicorn.run(app, host=HOST, port=8600)
