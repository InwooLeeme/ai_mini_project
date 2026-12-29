# 실행 스크립트가 함께 쓰는 프로세스 관리 함수. 직접 실행하지 않고 source로 불러온다.

# TERM으로 먼저 종료해 추적 전송·MCP 정리를 마치게 하고, 15초 안에 끝나지 않을 때만 강제 종료한다.
stop_process() {
    kill "$1" 2>/dev/null || return 0
    for _ in $(seq 1 75); do
        kill -0 "$1" 2>/dev/null || return 0
        sleep 0.2
    done
    kill -9 "$1" 2>/dev/null || true
}

# 포트를 쓰는 이 프로젝트의 이전 서버만 종료한다. 접속 중인 브라우저(클라이언트)는 대상이 아니며,
# 다른 프로그램이 포트를 쓰고 있으면 건드리지 않고 중단한다.
free_port() {
    local port="$1" script="$2" pid command cwd
    for pid in $(lsof -nP -t -iTCP:"$port" -sTCP:LISTEN 2>/dev/null || true); do
        command="$(ps -o command= -p "$pid" 2>/dev/null || true)"
        cwd="$(lsof -a -p "$pid" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p' || true)"
        if [ "$cwd" = "$(pwd -P)" ] && [[ "$command" =~ (^|[[:space:]/])"$script"($|[[:space:]]) ]]; then
            echo "이전에 띄운 $script(PID $pid)를 종료합니다..."
            stop_process "$pid"
        else
            echo "ERROR: 포트 $port를 다른 프로그램이 쓰고 있습니다 (PID $pid: $command)."
            echo "  해당 프로그램을 종료한 뒤 다시 실행하세요."
            exit 1
        fi
    done
}

# 서버가 응답할 때까지 최대 20초 기다린다. 기동 중 종료됐으면 준비된 것처럼 안내하지 않는다.
wait_until_ready() {
    local pid="$1" url="$2"
    for _ in $(seq 1 40); do
        kill -0 "$pid" 2>/dev/null || { echo "ERROR: 서버가 기동 중 종료됐습니다. 위 오류를 확인하세요."; exit 1; }
        curl -s --max-time 2 "$url" >/dev/null 2>&1 && return 0
        sleep 0.5
    done
    echo "아직 응답이 없습니다. 모델 준비가 길어질 수 있으니 $url 로 상태를 확인하세요."
}
