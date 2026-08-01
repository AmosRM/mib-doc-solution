FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp \
    TMPDIR=/tmp \
    XDG_CACHE_HOME=/tmp/xdg-cache \
    TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md /app/
COPY src /app/src
COPY run.sh /app/run.sh

RUN pip install --no-cache-dir . \
    && chmod +x /app/run.sh \
    && mkdir -p /tmp/xdg-cache \
    && useradd --create-home --home-dir /tmp/mib --shell /usr/sbin/nologin mib \
    && chown -R mib:mib /tmp/mib /tmp/xdg-cache

USER mib

ENTRYPOINT ["/app/run.sh"]
