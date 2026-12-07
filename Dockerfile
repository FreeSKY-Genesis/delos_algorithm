# CPU image for the DELOS network and training framework.
#
# Build: docker build -t delos-algorithm .
# Run:   docker run --rm -v "$PWD/data:/data" delos-algorithm \
#            --train-dir /data/train --valid-dir /data/valid --output-dir /runs
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

WORKDIR /delos

RUN pip install --upgrade pip \
 && pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE CITATION.cff ./
COPY delos ./delos
COPY configs ./configs
COPY docs ./docs
COPY examples ./examples

RUN pip install -e ".[train]"

ENTRYPOINT ["delos-train"]
CMD ["--help"]
