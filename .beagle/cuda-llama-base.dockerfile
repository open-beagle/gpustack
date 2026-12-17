ARG BASE=ghcr.io/open-beagle/gpustack:cuda13.0.3-vllm0.35.0-omni0.35.0rc1
FROM $BASE

# 仅更新引擎，复用现有 CUDA、vLLM 和 llama-box 层。
COPY ./.beagle/llama.cpp.lock /tmp/llama.cpp.lock
COPY ./.beagle/cuda_llama_cpp.py /tmp/cuda_llama_cpp.py
RUN --mount=type=bind,source=dist/llama.cpp.tar.gz,target=/tmp/llama.cpp.tar.gz \
    python3 /tmp/cuda_llama_cpp.py install /tmp/llama.cpp.tar.gz \
      /tmp/llama.cpp.lock /opt/gpustack/third_party/bin && \
    rm -f /tmp/llama.cpp.lock /tmp/cuda_llama_cpp.py

ARG VERSION=dev
LABEL version=$VERSION
