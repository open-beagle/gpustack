# CoreX 5.0.0 安装与构建

本配置面向 Linux x86_64、天数 BI-V150，基于厂商 vLLM 0.27.1 / PyTorch 2.10.0 / Python 3.12 镜像。其他卡型需要单独验证。宿主机必须先安装匹配的 CoreX 5.0.0 驱动和容器运行时，执行 `ixsmi` 确认设备正常。

## 镜像分层

厂商镜像固定为：

```text
registry.cn-qingdao.aliyuncs.com/wod/vllm-iluvatar:0.27.1_py3.12-corex.5.0.0-ubuntu24.04-x86_64
sha256:c2c0229d72eefb28cf9e8fcb2cff38be84e139d3891bdd5349c0496adb320aa6
```

基础镜像预装系统依赖、应用依赖和工具，应用镜像只安装 GPUStack wheel。与 CUDA 一样，基础镜像存入 GHCR，应用镜像发布到阿里云；仓库复用已存在的层，新机器仍需下载缺失层。

| 用途 | 构建文件 | GitHub Actions 触发分支 | 目标镜像标签 |
| --- | --- | --- | --- |
| 基础镜像 | `.beagle/corex-base.dockerfile` | `release-corex-base` | `corex5.0.0-vllm0.27.1-py3.12-base-r1` |
| 应用镜像 | `.beagle/corex.dockerfile` | `release-corex` | `v0.7.17-corex` |

基础仓库为 `ghcr.io/open-beagle/gpustack`，应用仓库为 `registry.cn-qingdao.aliyuncs.com/wod/windstack`。上述标签是构建配置，需流水线成功推送后才能拉取。两条流水线也支持手动触发；GHCR 使用工作流 `GITHUB_TOKEN`，应用发布使用现有 `REGISTRY_USER_ALIYUN`、`REGISTRY_PASSWORD_ALIYUN` 密钥。`dev` 不自动发布；旧 `.beagle.yml` 保留其他平台入口。

首次先构建基础镜像，再构建应用镜像。应用依赖变更时重新构建基座并递增 `base-rN`，同步修改两条工作流及应用 Dockerfile 的标签。基座校验会拒绝应用覆盖已有依赖。两个工作流分别使用独立的 registry BuildKit 缓存。

与 CUDA 一样使用 GitHub 的 `ubuntu-latest` 临时 Runner，不需要新增常驻构建机。每次构建仍需下载缺失的基础镜像层；拆分解决的是重复安装、编译底层依赖，registry 缓存不能保证空机器不下载基础层。61 仅用于验证，不注册为 GitHub Runner。

## 本地构建

```bash
python3 -m pip install poetry-core packaging
python3 .beagle/export_corex_requirements.py --output dist/requirements-corex.txt
docker build -f .beagle/corex-base.dockerfile -t windstack-corex-base:test .

BACKEND=corex VERSION=v0.7.17 UI_VERSION=v0.7.11 bash .beagle/build.sh
docker build -f .beagle/corex.dockerfile \
  --build-arg BASE=windstack-corex-base:test \
  -t windstack-corex:test .
```

构建使用临时源码副本，应用产物写入 `dist/corex/`，不修改通用 `pyproject.toml` 和源码版本文件。UI 优先使用 `COREX_UI_DIR`，其次 `../gpustack-ui/dist`、现有 `gpustack/ui`，最后下载指定 `UI_VERSION` 的归档。

基础构建可将匹配 Linux/Python 3.12 的预下载 wheel、源码包放入 `.beagle/corex-wheelhouse/`。默认目录为空，仍从配置的软件源安装；本地缓存通过 BuildKit 只读挂载参与安装，不写入镜像层、不纳入 Git。满足依赖和版本约束的缓存会生成文件直接引用；缓存组合安装失败时，重建应用 venv，按原始清单从软件源完整解析。`lxml` 和 `xmlsec` 始终从源码编译，以使用相同的系统 libxml2。

## 运行

首次验证应使用独立数据目录和端口。以下使用本地测试标签，正式部署时换成已发布应用标签：

```bash
docker run -d --name windstack-corex-test \
  --privileged --network host --ipc host \
  -v /dev:/dev \
  -v /usr/local/corex/lib64/libcuda.so:/usr/local/corex/lib64/libcuda.so:ro \
  -v /usr/local/corex/lib64/libcuda.so.1:/usr/local/corex/lib64/libcuda.so.1:ro \
  -v /usr/local/corex/lib64/libixml.so:/usr/local/corex/lib64/libixml.so:ro \
  -v /usr/local/corex/bin/ixsmi:/usr/local/corex/bin/ixsmi:ro \
  -v /data/windstack-corex-test:/var/lib/gpustack \
  windstack-corex:test \
  --port 18080 --worker-port 18101 --worker-name corex-test
```

驱动只映射必要文件，不能将宿主机整个 `/usr/local/corex` 覆盖到镜像内，否则会替换厂商配套用户态库。单独映射 `/dev/iluvatar0` 不足以初始化设备，还涉及控制与链路设备。

启动后检查 `docker logs windstack-corex-test` 和 Worker 设备列表。部署本地模型可添加独立的模型目录只读挂载。BI-V150 首次验证建议使用小模型、`--dtype half --enforce-eager --max-model-len 1024`，再根据业务调整。

## 运行时约束

应用位于 `/opt/gpustack/venv`，厂商推理栈保留在全局 Python，两者不能混装。应用 vLLM、Ray 命令链接厂商入口，Ray 统一为 2.58.0；厂商 Python 只加载独立的 placement-group 钩子，不加载整个应用环境。

基础镜像会清空厂商继承的 `PYTHONPATH` 和 `PIP_CONSTRAINT`，防止其将全局包和厂商约束注入应用 venv；厂商 Python 仍通过默认 site-packages 加载自身运行时。

显式指定 vLLM 后端版本时必须匹配厂商基础版本 `0.27.1`，不会从 PyPI 安装其他版本。当前不启用 vLLM-Omni。llama-box 预装 `v0.0.171` CPU 包，gguf-parser 为 `v0.22.1`；不能据此宣称 llama-box 支持天数 GPU。

厂商原镜像的 `pip check` 已有 18 项 CUDA 上游元数据差异。校验脚本限定并记录这些差异，拒绝其他依赖错误；应用隔离环境的 `pip check` 必须通过，完整版本记录保存在 `/opt/gpustack/corex-runtime.json`。禁止通过全局升级包或补装 NVIDIA 依赖消除厂商差异。

旧 `v0.7.5-corex` 使用 CoreX 4.3 用户态库，在已升级的 5.0 驱动环境未通过兼容性验证，不能直接恢复使用。迁移业务前备份数据库、配置和模型记录，在副本上确认迁移及推理后再切换。
