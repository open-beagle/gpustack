ARG BASE=ghcr.io/open-beagle/gpustack:corex5.0.0-vllm0.27.1-py3.12-base-r1
FROM ${BASE}

# 厂商 /tmp 中遗留推理栈 wheel，应用包必须使用独立目录。
COPY ./dist/corex/*.whl /tmp/gpustack-app/
COPY ./dist/requirements-corex.txt /tmp/gpustack-app/requirements-corex.txt
COPY ./.beagle/prepare_corex_base.py /opt/gpustack/prepare_corex_base.py
COPY ./gpustack/_sitecustomize.py /usr/local/lib/python3.12/site-packages/gpustack_corex_ray_hook.py
RUN /opt/gpustack/venv/bin/python -m pip install --no-cache-dir --no-deps --force-reinstall /tmp/gpustack-app/*.whl \
    && printf '%s\n' 'import gpustack_corex_ray_hook' > /usr/local/lib/python3.12/site-packages/gpustack_corex_ray_hook.pth \
    && /opt/gpustack/venv/bin/python -m pip check \
    && /opt/gpustack/venv/bin/python -m gpustack.migrations.validate \
    && vendor_python="$(head -n 1 /usr/local/bin/vllm | cut -c3-)" \
    && test -x "${vendor_python}" \
    && "${vendor_python}" /opt/gpustack/prepare_corex_base.py --validate-app --venv /opt/gpustack/venv --requirements /tmp/gpustack-app/requirements-corex.txt \
    && rm -rf /tmp/gpustack-app

ARG VERSION=dev
LABEL version=$VERSION
ENTRYPOINT ["tini", "--", "gpustack", "start"]
