FROM python:3.13-slim-bookworm AS native
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY src/solver/*.cpp ./src/solver/
RUN mkdir -p /opt/elf && for tool in elf_search elf_polish elf_merge; do \
    g++ -O3 -std=c++17 -fopenmp src/solver/$tool.cpp -o /opt/elf/$tool || exit 1; done && \
    cp "$(g++ -print-file-name=libgomp.so.1)" /opt/elf/

FROM python:3.13-slim-bookworm AS deps
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MLFLOW_DISABLE_TELEMETRY=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false ELF_BIN=/opt/elf LD_LIBRARY_PATH=/opt/elf
WORKDIR /app
COPY requirements/service.lock requirements/service.lock
RUN pip install --no-cache-dir --retries 5 --timeout 120 -r requirements/service.lock
COPY --from=native /opt/elf /opt/elf
RUN useradd -m -u 10001 elf && mkdir -p artifacts data/processed outputs reports mlruns && chown -R elf:elf /app

FROM deps AS training
COPY requirements/model.lock requirements/model.lock
RUN pip install --no-cache-dir -r requirements/model.lock
COPY src ./src
COPY tools ./tools
USER elf
CMD ["python", "-m", "src.batch.run"]

FROM deps AS service
COPY src ./src
COPY tools ./tools
COPY artifacts/ ./artifacts/
COPY examples/ ./examples/
COPY .streamlit/ ./.streamlit/
USER elf
EXPOSE 8000 8501
CMD ["uvicorn","src.api.main:app","--host","0.0.0.0","--port","8000"]
