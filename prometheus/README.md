# 장애 재현과 Prometheus

실제로 실행되는 서비스 두 개에 장애를 일으키고 Prometheus로 관측합니다. 에이전트가 고정된 예제 데이터가 아닌 실시간 수치로 진단하게 하기 위한 환경입니다.

```mermaid
flowchart LR
    T["결제 요청<br/>초당 5건"] --> P["payments-service"]
    P --> C["cache-service"]
    M["Prometheus<br/>5초마다 수집"] -.-> P
    M -.-> C
```

## 실행

Docker가 필요합니다. 명령은 프로젝트 루트에서 실행합니다.

```bash
docker compose -f prometheus/compose.yml up -d --build   # 시작
python prometheus/fault.py status                        # 약 1분 뒤 현재 수치 확인
docker compose -f prometheus/compose.yml down            # 종료 (수집한 기록까지 지우려면 -v 추가)
```

컨테이너마다 메모리는 256MB, CPU는 0.5코어로 제한합니다. 포트(9090, 9101, 9102)는 이 PC에서만 접속할 수 있습니다.

## 에이전트 연결

`.env`에 아래 줄을 추가하고 `server.py`를 다시 켭니다. 화면 위쪽에 `Prometheus`가 표시되면 연결된 것입니다.

```bash
MONITORING_BACKEND=prometheus
```

장애를 켜고 1분쯤 뒤에 질문하면 그 순간의 수치와 최근 15분의 기록으로 답합니다. 기록에서는 5분 전 값과, 런북의 조치 기준(CPU·메모리 90%, p95 지연 1초)을 넘은 상태가 끊기지 않고 이어진 시간을 씁니다. 지금은 내려왔어도 15분 안에 기준을 넘었다면 최고값과 마지막으로 넘은 때를 알려 줍니다. CPU와 지연은 30초 평균이라 지속 시간이 실제보다 30초쯤 짧게 나옵니다. payments-service를 물으면 그 서비스가 호출하는 cache-service의 상태와 기다린 시간도 함께 조회합니다. Prometheus가 꺼져 있으면 예제 값으로 대신하지 않고 연결하지 못했다고 안내합니다.

## 장애

| 명령 | 일어나는 일 | 관측되는 현상 | 원인 |
|---|---|---|---|
| `start memory-leak` | 캐시가 항목을 지우지 않음 | cache-service 메모리가 1분에 약 23%p씩 늘어 3분쯤 뒤 90%를 넘고 95%에서 멈춤 | cache-service |
| `start cpu-overload` | 무거운 계산을 반복 | payments-service CPU가 한도의 약 98% | payments-service |
| `start slow-cache` | 캐시 응답이 1.4초 늦어짐 | **두 서비스 모두** p95 지연이 약 1.5초 | cache-service |
| `start slow-query` | 쿼리가 DB 커넥션을 오래 붙잡음 | payments-service만 p95 지연이 2초를 넘고, 커넥션 풀 100%, 오류율 약 17% | payments-service |
| `start cache-down` | 캐시가 요청과 지표 수집에 답하지 않음 | payments-service 오류율 100%. CPU, 메모리, 지연은 정상 | cache-service |

```bash
python prometheus/fault.py start memory-leak              # 15분 뒤 자동으로 꺼짐
python prometheus/fault.py start cpu-overload --minutes 5
python prometheus/fault.py stop                           # 모든 장애 끄기
```

켜진 장애는 Prometheus 지표에 넣지 않습니다. 진단하는 쪽이 정답을 볼 수 없어야 하기 때문입니다.

## 진단 채점

장애를 하나씩 일으키고 에이전트에게 물어, 원인과 조치를 맞혔는지 자동으로 채점합니다. 컨테이너와 `server.py`를 켜 둔 상태에서 실행합니다.

```bash
python -m evaluation.fault_diagnosis                   # 예상 시간과 비용만 확인
python -m evaluation.fault_diagnosis --run             # 8건, 약 52분
python -m evaluation.fault_diagnosis --run --group new --repeats 3 # 새 상황만 12건, 약 78분
python -m evaluation.fault_diagnosis --run --only cache-down,cpu-spike
```

| 상황 | 묻는 시스템 | 정답 원인 | 맞는 첫 조치 |
|---|---|---|---|
| memory-leak | cache-service | cache-service 메모리 | 재시작 |
| cpu-overload | payments-service | payments-service CPU | 증설 |
| slow-cache | **payments-service** | **cache-service** 지연 | 확인·점검 |
| normal | payments-service | 이상 없음 | 없음 또는 확인 |
| slow-query | payments-service | payments-service 커넥션 풀(또는 지연) | 풀 설정 변경 또는 확인 |
| cache-down | **payments-service** | **cache-service** 중단 | 재시작 또는 확인 |
| cpu-spike | payments-service | payments-service CPU가 높았다가 회복됨 | 없음 또는 확인 |
| two-faults | 두 서비스 모두 | payments-service CPU와 cache-service 메모리 | 각각 증설, 재시작 |

앞의 4가지(`--group known`)는 에이전트를 고칠 때 썼고, 뒤의 4가지(`--group new`)는 그 뒤에 더했습니다. 고칠 때 보지 않은 상황에서도 맞히는지 따로 재기 위해서입니다.

2026-12-30에 앞의 4가지를 3번씩 측정했을 때 원인과 첫 조치를 12건 모두 맞혔습니다. 과정과 한계는 [문제 해결 기록](../doc/case-studies.md#6-다른-서비스에서-시작된-장애)에 있습니다.

- 질문에는 증상을 넣지 않습니다. 들은 증상을 원인이라고 되풀이하는 것을 막기 위해서입니다.
- 답변은 정답을 모르는 모델이 현재 상태, 원인, 시스템별 첫 조치로 요약하고, 정답과의 비교는 코드가 합니다.
- 원인을 하나라도 빠뜨리거나 더 지목하면 틀린 것으로 봅니다. 원인이 아닌 시스템을 재시작하거나 증설하라고 해도 조치가 틀린 것입니다.
- 이전 장애의 기록이 섞이지 않도록, 상황이 바뀔 때마다 1분을 기다린 뒤 **Prometheus에 쌓인 기록을 지우고** 5분 이상 새로 쌓습니다. 이전 그래프도 함께 지워집니다.
- 실행 중에는 PC가 절전 모드로 들어가지 않게 하고, 다른 장애를 켜지 마세요.

## 그래프

![cache-service 메모리가 95%까지 오른 뒤 장애가 꺼지며 돌아오는 그래프](../doc/images/prometheus-memory-leak.png)

| 지표 | 주소 |
|---|---|
| CPU | [service:cpu_percent](http://localhost:9090/query?g0.expr=service%3Acpu_percent&g0.tab=graph&g0.range_input=30m) |
| 메모리 | [service:memory_percent](http://localhost:9090/query?g0.expr=service%3Amemory_percent&g0.tab=graph&g0.range_input=30m) |
| 호출하고 기다린 시간 | [service_dependency:latency_p95_seconds](http://localhost:9090/query?g0.expr=service_dependency%3Alatency_p95_seconds&g0.tab=graph&g0.range_input=30m) |
| p95 지연 | [service:latency_p95_seconds](http://localhost:9090/query?g0.expr=service%3Alatency_p95_seconds&g0.tab=graph&g0.range_input=30m) |
| 오류율 | [service:error_percent](http://localhost:9090/query?g0.expr=service%3Aerror_percent&g0.tab=graph&g0.range_input=30m) |
| 커넥션 풀 | [service:pool_percent](http://localhost:9090/query?g0.expr=service%3Apool_percent&g0.tab=graph&g0.range_input=30m) |
| 알림 | [Alerts](http://localhost:9090/alerts) |

알림 기준은 `config/rules.yml`에 있습니다.
