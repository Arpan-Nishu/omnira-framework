FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=2026

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/ra_phd_kit

COPY 09_Reproducibility_Docker_and_Master_Test_Suite/requirements_pinned.txt /tmp/requirements_pinned.txt
RUN pip install --no-cache-dir --index-url https://pypi.org/simple -r /tmp/requirements_pinned.txt

# Air-gapped default execution mounts the complete local kit read-only/read-write via compose
CMD ["python3", "09_Reproducibility_Docker_and_Master_Test_Suite/run_master_reproducibility_suite.py", "--verify-sums"]
