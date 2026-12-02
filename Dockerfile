# CPU image: python slim + ffmpeg + CPU-only torch.
#   docker build -t trascrivi .
#   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/data" -v trascrivi-models:/models -e HF_TOKEN trascrivi rec.m4a
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# Install CPU torch first so pyannote does not pull the multi-GB CUDA wheels.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio

WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu . \
    && rm -rf /src

# Runs as any uid: pass --user "$(id -u):$(id -g)" so outputs in /data belong to you.
# Every cache lives under /models (mount a volume to keep downloaded models).
ENV HOME=/tmp \
    XDG_CACHE_HOME=/models/cache \
    TORCH_HOME=/models/torch \
    MPLCONFIGDIR=/tmp/matplotlib
RUN mkdir -p /data /models && chmod 1777 /data /models

VOLUME ["/models"]
WORKDIR /data
ENTRYPOINT ["trascrivi"]
CMD ["--help"]
