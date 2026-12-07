FROM python:3.12-slim-bookworm

WORKDIR /service
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_DISABLE_XET=1 \
    ASSIGNMENT5_BASE=/opt/gpt2 \
    ASSIGNMENT5_THREADS=4

RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY from_generation_to_reasoning/ from_generation_to_reasoning/
RUN python -c "from from_generation_to_reasoning.model import download_base; download_base('/opt/gpt2')"
COPY artifacts/assignment5-rl/adapter_config.json artifacts/assignment5-rl/adapter_model.safetensors artifacts/assignment5-rl/

ENV HF_HUB_OFFLINE=1
USER 65532:65532
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=75s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "from_generation_to_reasoning.api:app", "--host", "0.0.0.0", "--port", "8000"]
