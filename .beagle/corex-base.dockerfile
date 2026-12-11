ARG BASE=registry.cn-qingdao.aliyuncs.com/wod/vllm-iluvatar:0.27.1_py3.12-corex.5.0.0-ubuntu24.04-x86_64@sha256:c2c0229d72eefb28cf9e8fcb2cff38be84e139d3891bdd5349c0496adb320aa6
FROM ${BASE}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl wget git tzdata iproute2 tini \
    python3-venv python3-dev build-essential pkg-config \
    libxml2-dev libxslt1-dev libxmlsec1-dev libxmlsec1-openssl \
    libffi-dev libssl-dev ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/share/zoneinfo/Asia/Shanghai /etc/localtime \
    && echo "Asia/Shanghai" > /etc/timezone \
    && python3 -m venv /opt/gpustack/venv \
    && mkdir -p /var/lib/gpustack /opt/gpustack/third_party/bin \
    && chmod 0755 /var/lib/gpustack

ENV PATH=/opt/gpustack/venv/bin:/usr/local/bin:${PATH} \
    PYTHONPATH="" \
    PIP_CONSTRAINT="" \
    GPUSTACK_DISABLE_RPC_SERVERS=true \
    PIPX_HOME=/var/lib/gpustack/pipx \
    PIPX_LOCAL_VENVS=/var/lib/gpustack/pipx/venvs \
    PIPX_BIN_DIR=/var/lib/gpustack/bin \
    GPUSTACK_THIRD_PARTY_BIN=/opt/gpustack/third_party/bin \
    GPUSTACK_COREX_VENDOR_PYTHON=/usr/local/bin/python3 \
    PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/

COPY ./dist/requirements-corex.txt /tmp/requirements-corex.txt
COPY ./.beagle/corex-constraints.txt /tmp/corex-constraints.txt
COPY ./.beagle/prepare_corex_base.py /opt/gpustack/prepare_corex_base.py
RUN --mount=type=bind,source=.beagle/corex-wheelhouse,target=/tmp/corex-wheelhouse,readonly \
    vendor_python="$(head -n 1 /usr/local/bin/vllm | cut -c3-)" \
    && test -x "${vendor_python}" \
    && "${vendor_python}" /opt/gpustack/prepare_corex_base.py --prepare-install \
    && if ! /opt/gpustack/venv/bin/python -m pip install --no-cache-dir --default-timeout=120 --no-binary=lxml,xmlsec \
      --find-links=/tmp/corex-wheelhouse \
      -r /tmp/requirements-corex-install.txt -c /tmp/requirements-corex-install.constraints.txt \
      -c /tmp/corex-constraints.txt 'pipx==1.7.1'; then \
        echo "本地缓存安装失败，重建应用环境并按原始清单解析"; \
        rm -rf /opt/gpustack/venv \
        && "${vendor_python}" -m venv /opt/gpustack/venv \
        && /opt/gpustack/venv/bin/python -m pip install --no-cache-dir --default-timeout=120 --no-binary=lxml,xmlsec \
          -r /tmp/requirements-corex.txt -c /tmp/corex-constraints.txt 'pipx==1.7.1'; \
      fi \
    && test -x /usr/local/bin/vllm && test -x /usr/local/bin/ray \
    && ln -sf /usr/local/bin/vllm /opt/gpustack/venv/bin/vllm \
    && ln -sf /usr/local/bin/ray /opt/gpustack/venv/bin/ray \
    && vendor_python="$(head -n 1 /usr/local/bin/vllm | cut -c3-)" \
    && test -x "${vendor_python}" \
    && "${vendor_python}" /opt/gpustack/prepare_corex_base.py --venv /opt/gpustack/venv \
    && rm -f /tmp/requirements-corex.txt /tmp/requirements-corex-install.txt \
      /tmp/requirements-corex-install.constraints.txt /tmp/corex-constraints.txt

ARG TOOLS_DOWNLOAD_BASE_URL=https://cache.ali.wodcloud.com/vscode
COPY ./.beagle/build-corex-tools.sh /tmp/build-corex-tools.sh
RUN TOOLS_DOWNLOAD_BASE_URL="${TOOLS_DOWNLOAD_BASE_URL}" bash /tmp/build-corex-tools.sh \
    && rm -f /tmp/build-corex-tools.sh

ARG VERSION=corex5.0.0-vllm0.27.1-py3.12-base-r1
LABEL version=$VERSION
