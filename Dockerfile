# Multi-stage Docker build for VoltaXceed (Tesla V100 / Titan V, Volta sm_70, CUDA 12.9).
# Build:
#   docker build -t voltaxceed:volta .
# Run (1-card or 4-card V100):
#   docker run --gpus all -p 8080:8080 -v /path/to/models:/models \
#     -e VX_API_KEY=change-me voltaxceed:volta \
#     serve /models/Qwen4-35B-A3B-KO-FITQ-4.5bpw-00001-of-00002.gguf \
#     --host 0.0.0.0 --port 8080 --stages auto

FROM nvidia/cuda:12.9.1-devel-ubuntu24.04 AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake ninja-build g++ python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

ARG VX_CUDA_ARCH=70-real
RUN cmake -S . -B build-volta -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DVX_CUDA=ON \
      -DVX_CUDA_ARCH="${VX_CUDA_ARCH}" \
      -DVX_WERROR=ON \
    && cmake --build build-volta -j \
    && cmake --install build-volta --prefix /opt/voltaxceed

FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04 AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/voltaxceed/ /usr/local/

ENV VX_ASSETS_DIR=/usr/local/share/voltaxceed/assets
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8080/health || exit 1

ENTRYPOINT ["vx"]
CMD ["--help"]
