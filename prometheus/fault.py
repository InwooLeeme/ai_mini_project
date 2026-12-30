"""데모 서비스의 장애를 켜고 끄고, Prometheus가 수집한 현재 상태를 보여준다.

    python prometheus/fault.py status
    python prometheus/fault.py start memory-leak             # 15분 뒤 자동으로 꺼짐
    python prometheus/fault.py start cpu-overload --minutes 5
    python prometheus/fault.py stop                          # 켜진 장애를 모두 끔
"""
import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

SERVICES = {"payments-service": "http://127.0.0.1:9101", "cache-service": "http://127.0.0.1:9102"}
PROMETHEUS = "http://127.0.0.1:9090"
FAULTS = {
    "memory-leak": ("cache-service", "캐시가 항목을 지우지 않아 메모리가 계속 늘어남"),
    "cpu-overload": ("payments-service", "무거운 계산이 반복되어 CPU를 한도 가까이 사용"),
    "slow-cache": ("cache-service", "캐시 응답이 느려져 payments-service까지 느려짐"),
    "slow-query": ("payments-service", "쿼리가 DB 커넥션을 오래 붙잡아 커넥션 풀이 부족해짐"),
    "cache-down": ("cache-service", "캐시가 응답하지 않아 결제 요청이 실패함"),
}
NAMES = {"slow-cache": "slow-response", "slow-query": "pool-exhaustion", "cache-down": "outage"}  # 명령 이름과 서비스 안의 이름이 다른 장애
METRICS = {"CPU": ("service:cpu_percent", "{:.0f}%"), "메모리": ("service:memory_percent", "{:.0f}%"),
           "p95 지연": ("service:latency_p95_seconds", "{:.2f}초"),
           "오류율": ("service:error_percent", "{:.0f}%"), "커넥션 풀": ("service:pool_percent", "{:.0f}%")}


def request(url: str, body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    call = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(call, timeout=5) as response:
        return json.load(response)


def set_fault(name: str, enabled: bool, minutes: float = 15) -> None:
    service, _ = FAULTS[name]
    request(f"{SERVICES[service]}/fault",
            {"name": NAMES.get(name, name), "enabled": enabled, "minutes": minutes})


def query(expression: str) -> dict[str, float]:
    """서비스 이름별 현재 값. 아직 수집되지 않은 값(NaN)은 뺀다."""
    result = request(f"{PROMETHEUS}/api/v1/query?" + urllib.parse.urlencode({"query": expression}))
    values = {row["metric"]["service"]: float(row["value"][1]) for row in result["data"]["result"]}
    return {service: value for service, value in values.items() if value == value}


def print_status() -> None:
    values = {label: query(expression) for label, (expression, _) in METRICS.items()}
    alerts = request(f"{PROMETHEUS}/api/v1/alerts")["data"]["alerts"]
    for service in SERVICES:
        shown = [f"{label} {pattern.format(values[label][service]) if service in values[label] else '수집 안 됨'}"
                 for label, (_, pattern) in METRICS.items()
                 if label != "커넥션 풀" or service == "payments-service"]  # cache-service에는 DB 커넥션 풀이 없다.
        print(f"{service}: {', '.join(shown)}")
        for alert in alerts:
            if alert["labels"].get("service") == service and alert["state"] == "firing":
                print(f"  알림: {alert['annotations']['summary']}")
    running = {name: left for url in SERVICES.values() for name, left in request(f"{url}/fault").items()}
    commands = {NAMES.get(name, name): name for name in FAULTS}
    print("켜진 장애: " + (", ".join(f"{commands[name]}({left}초 뒤 꺼짐)" for name, left in running.items()) or "없음"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="현재 수치, 알림, 켜진 장애")
    start = commands.add_parser("start", help="장애 켜기")
    start.add_argument("fault", choices=FAULTS)
    start.add_argument("--minutes", type=float, default=15, help="자동으로 꺼질 때까지의 시간(최대 60)")
    commands.add_parser("stop", help="모든 장애 끄기")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")
    if args.command == "start" and not 0 < args.minutes <= 60:
        parser.error("--minutes는 0보다 크고 60 이하여야 합니다")
    try:
        if args.command == "start":
            set_fault(args.fault, True, args.minutes)
            service, description = FAULTS[args.fault]
            print(f"{service}에 장애를 켰습니다: {description}. {args.minutes:g}분 뒤 자동으로 꺼집니다.")
        elif args.command == "stop":
            for name in FAULTS:
                set_fault(name, False)
            print("모든 장애를 껐습니다. 수치가 정상으로 돌아오는 데 1분 정도 걸립니다.")
        else:
            print_status()
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        print(f"데모 서비스에 연결하지 못했습니다: {error}\n"
              "먼저 실행하세요: docker compose -f prometheus/compose.yml up -d --build", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
