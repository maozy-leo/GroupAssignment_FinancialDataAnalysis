FROM python:3.11-slim
ENV PYTHONPATH=/opt/research PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR=/work MPLCONFIGDIR=/work/mpl \
    HOME=/work MPLBACKEND=Agg
COPY requirements.txt /opt/
RUN grep -E '^(pydantic|numpy|pandas|duckdb|scipy|statsmodels|arch|scikit-learn|matplotlib|pillow)==' /opt/requirements.txt > /opt/worker.txt \
    && TMPDIR=/tmp HOME=/tmp pip install --no-cache-dir --only-binary=:all: -r /opt/worker.txt
COPY financial_core /opt/research/financial_core
COPY research_tools /opt/research/research_tools
COPY execution /opt/research/execution
USER 65534:65534
WORKDIR /work
ENTRYPOINT ["python", "-B", "/opt/research/execution/container_worker.py"]
