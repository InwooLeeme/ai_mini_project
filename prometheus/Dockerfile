FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY service.py .
# 큰 메모리를 해제하면 바로 운영체제에 돌려주게 해, 누수를 끈 뒤 사용률이 내려가는 것이 보이게 한다.
ENV MALLOC_MMAP_THRESHOLD_=131072
# 로그를 바로 내보내고, 쓰기 권한이 없는 폴더에 .pyc를 만들려고 시도하지 않는다.
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER nobody
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "warning"]
