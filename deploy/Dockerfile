# SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
# Copyright (c) 2026 BSODsystem32
#
# Multi-stage Docker image for Tokamak (tkm CLI + tkm_serve OpenAI API server)
#
# Build:
#   docker build -f deploy/Dockerfile -t tokamak:latest .
#
# Run OpenAI-compatible server:
#   docker run --gpus all -p 8080:8080 \
#     -e TKM_API_KEY="change-me" \
#     -v /path/to/model:/models/model:ro \
#     tokamak:latest --model-dir /models/model --paged-kv
#
# Run diagnostics:
#   docker run --gpus all --entrypoint tkm tokamak:latest doctor

FROM nvidia/cuda:12.6.3-devel-ubuntu22.04 AS builder

ARG DEBIAN_FRONTEND=noninteractive
ARG ARCH="-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90"

RUN apt-get update -qq \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN make -j"$(nproc)" ARCH="${ARCH}" \
    && make -j"$(nproc)" ARCH="${ARCH}" tkm_serve \
    && make install PREFIX=/usr/local DESTDIR=/out \
    && install -m 755 tkm_serve /out/usr/local/bin/tkm_serve

FROM nvidia/cuda:12.6.3-runtime-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update -qq \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Ensure NVRTC runtime libraries are present for Tokamak Plasma JIT compilation
COPY --from=builder /usr/local/cuda/lib64/libnvrtc* /usr/local/cuda/lib64/
COPY --from=builder /out/usr/local /usr/local

RUN ldconfig \
    && useradd -r -m -s /usr/sbin/nologin tokamak \
    && mkdir -p /models /var/cache/tokamak \
    && chown -R tokamak:tokamak /models /var/cache/tokamak

USER tokamak
WORKDIR /models

ENV TKM_HOST=0.0.0.0 \
    TKM_PORT=8080 \
    HOME=/var/cache/tokamak

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${TKM_PORT}/livez" || exit 1

ENTRYPOINT ["/usr/local/bin/tkm_serve"]
