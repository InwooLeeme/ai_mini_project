#!/usr/bin/env bash
#
# 실제 Claude API로 에이전트를 기동해 두는 스크립트. 런북 선택도 기본적으로 Claude를 쓴다.
#
# ⚠️ 요청마다 ANTHROPIC_API_KEY가 속한 Claude Console 조직의 크레딧을 쓴다.
#
# 대화 이력을 지우고 시작하려면 --reset 옵션을 준다. 종료하려면 이 터미널에서 Ctrl+C.
#
set -euo pipefail
cd "$(dirname "$0")/.."
source sh/_process.sh

[ -x ".venv/bin/python3" ] && export PATH="$PWD/.venv/bin:$PATH"

# ── 0) 환경 변수 ───────────────────────────────────────────────────────
if [ ! -f .env ]; then
    echo "ERROR: .env가 없습니다 — .env.example을 복사해 .env로 만들고 본인 API 키를 채워주세요."
    echo "  cp .env.example .env"
    exit 1
fi
set -a; source .env; set +a
export RAG_BACKEND="${RAG_BACKEND:-claude}"
export LANGCHAIN_PROJECT="capstone-all-total-claude"

if [ -z "${ANTHROPIC_API_KEY:-}" ] || [ "$ANTHROPIC_API_KEY" = "sk-ant-..." ]; then
    echo "ERROR: ANTHROPIC_API_KEY가 비어있거나 플레이스홀더입니다 — .env에 본인 키를 채우세요 (.env.example 참고)."
    exit 1
fi

if [ "$RAG_BACKEND" = "ollama" ]; then
    INSTALLED="$(curl -s --max-time 2 "${RAG_OLLAMA_URL:-http://127.0.0.1:11434}/api/tags" || true)"
    if [ -z "$INSTALLED" ]; then
        echo "ERROR: 런북 검색에 쓸 Ollama가 실행 중이 아닙니다 — 'ollama serve' 후 다시 실행하거나 .env의 RAG_BACKEND를 지우세요."
        exit 1
    fi
    for m in "${RAG_EMBEDDING_MODEL:-embeddinggemma:300m}" "${RAG_SELECTION_MODEL:-qwen3:8b}"; do
        [[ "$INSTALLED" == *"\"$m"* ]] \
            || { echo "ERROR: 모델 $m 미설치 — 'ollama pull $m' 후 재실행"; exit 1; }
    done
fi

echo "모델: fast=${CLAUDE_FAST_MODEL:-claude-haiku-5-5} / writer=${CLAUDE_QUALITY_MODEL:-claude-sonnet-5-6} / validator=${CLAUDE_VALIDATOR_MODEL:-claude-sonnet-5-6}"
echo "RAG: $RAG_BACKEND"
echo
echo "⚠️  보내는 요청마다 Claude Console 조직의 크레딧이 차감됩니다."
read -r -p "계속하시겠습니까? [y/N] " CONFIRM
case "$CONFIRM" in
    [yY]|[yY][eE][sS]) ;;
    *) echo "중단합니다."; exit 1 ;;
esac

# ── 1) 이전 실행 정리 ──────────────────────────────────────────────────
free_port 8100 server.py
# 대화 이력(session.db)은 재시작해도 유지한다. --reset을 주면 지우고 새로 시작한다.
if [ "${1:-}" = "--reset" ]; then
    rm -f session.db
    echo "session.db를 지웠습니다 (--reset)."
fi

SERVER_PID=""
cleanup() {
    echo
    echo "에이전트를 종료합니다..."
    [ -n "$SERVER_PID" ] && stop_process "$SERVER_PID"
}
trap cleanup EXIT

# ── 2) 서버 기동 (백그라운드로 띄운 뒤 준비될 때까지 대기) ─────────────
LLM_BACKEND=claude SUPERVISOR_VERSION=v2 python3 server.py &
SERVER_PID=$!
wait_until_ready "$SERVER_PID" http://127.0.0.1:8100/health

echo
curl -s http://127.0.0.1:8100/health | python3 -m json.tool --no-ensure-ascii || true

cat <<EOF

################################################################
 에이전트가 떠 있습니다 (http://127.0.0.1:8100, LLM_BACKEND=claude, RAG_BACKEND=$RAG_BACKEND)
 ⚠️  아래 요청들은 전부 실제 크레딧을 씁니다.
################################################################

지금 바로 테스트해볼 수 있는 방법:

1) curl로 말 걸어보기
   curl -s -X POST localhost:8100/chat -H 'Content-Type: application/json' \\
     -d '{"message":"auth-service 로그인 응답이 느려졌어요. 원인 확인해주세요","thread_id":"t-test"}' \\
     | python3 -m json.tool --no-ensure-ascii

2) 실시간 진행 상황 보기 (스트리밍)
   curl -sN -G "localhost:8100/chat/stream" \\
     --data-urlencode "message=web-01 CPU 급증 원인 진단해줘" \\
     --data-urlencode "thread_id=t-test-sse"

3) 브라우저 채팅 화면으로 써보기 (새 터미널에서)
   python3 web_demo_server.py
   → http://localhost:8600 접속

종료하려면 이 터미널에서 Ctrl+C.
EOF

wait "$SERVER_PID"
