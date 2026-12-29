#!/usr/bin/env bash
#
# 모델·API 키 없이 서버를 띄운다. 답변은 정해진 응답이며 실제 진단 능력이 아니다.
# 종료하려면 이 터미널에서 Ctrl+C.
#
set -euo pipefail
cd "$(dirname "$0")/.."
source sh/_process.sh
[ -x ".venv/bin/python3" ] && export PATH="$PWD/.venv/bin:$PATH"

echo "http://127.0.0.1:8100 에서 기동합니다 (LLM_BACKEND=fake)"
# RAG_BACKEND를 비워 .env에 값이 있어도 외부 모델에 연결하지 않는다.
free_port 8100 server.py
LLM_BACKEND=fake RAG_BACKEND= SUPERVISOR_VERSION=v2 exec python3 server.py
