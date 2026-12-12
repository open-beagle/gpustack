# CUDA llama.cpp 升级与缓存

CUDA 应用版本为 `v0.7.18`，llama.cpp 固定为 `b13146-mix-b2e591c`，提交 `963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a`。继续使用 CUDA 13.0.3 和现有 vLLM 基础镜像。

## 构建与 S3

`.beagle/llama.cpp.lock` 同时记录版本、提交、CUDA 架构和包 SHA256。基础镜像流水线使用 `.beagle/download-cuda-llama-cpp.sh`，只从自有缓存下载并校验正式包：

```text
https://cache.ali.wodcloud.com/vscode/gpustack/llama.cpp/llama-cpp-cuda-13.0.3-b13146-mix-b2e591c-linux-x64.tar.gz
```

基础镜像流水线默认通过 `cuda-llama-base.dockerfile` 将引擎单独安装成层，不重建 CUDA、vLLM 和 llama-box。新基础镜像标签为 `cuda13.0.3-vllm0.26.0-omni0.26.0-llamacppb13146mixb2e591c`。先发布 `release-cuda-base`，基础镜像成功后发布 `release-cuda`。应用构建检查基础镜像锁文件与应用声明一致。手动执行基础流水线并勾选 `rebuild_runtime` 时，才完整重建 CUDA/vLLM 运行时。包包含服务端、命令行、RPC 服务端、动态库及构建信息，支持 `75;80;86;89;90;100;120`。该包来自 Unsloth 官方 `b13146-mix-b2e591c` 增强版构建，在保留通用 GGUF 支持的基础上增加了 DeepSeek V4.1 所需的 MXFP8/Engram 支持。

重建时在 CUDA 13.0.3 开发镜像中运行 `.beagle/build-cuda-tools.sh`。脚本严格校验锁定提交，补齐 NVML 开发依赖，验证产物后更新摘要。将 `dist/llama.cpp.tar.gz` 上传到锁定名称的 S3 对象，确认 HTTP 下载摘要一致后再提交新锁文件。日常应用改动直接复用缓存，不重新编译引擎。运行时补装当前锁定版本也会校验 SHA256 和构建信息；旧镜像未记录摘要或显式选择其他历史版本时，保留原有安装兼容性，不套用其他版本的摘要。

## 启动兼容

运行时通过实际二进制的帮助信息识别加载参数，兼容旧引擎和自定义引擎。新版使用 `--load-mode`；历史 `--no-mmap` 等参数自动转换。显式指定的引擎版本不会被 PATH 中另一版本代替，默认版本优先读取内置锁文件。

聊天模板仍通过通用后端参数显式配置，不依据模型名称自动替换模板：

```text
--chat-template-file={data_dir}/chat_templates/deepseek-v4.1.jinja
```

上面的 V4.1 模板随应用分发，来源为模型仓库的 [chat_template.jinja](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/master/chat_template.jinja)。模板逻辑及提示词保留原样。此模型的部分 GGUF 量化包内嵌通用 ChatML，实测会泄漏 `<|im_end|>`，显式使用仓库模板后恢复正常结束。

其他模型可以指定自己的模板文件，支持绝对路径，以及相对模型所在目录的路径。多 worker 部署时，各目标 worker 都需能读取相应文件。模型文件不会因引擎升级而重新下载。

## 实测范围

A100 上已验证 DevQuasar DeepSeek V4.1 Q5_K_M 的 33 分片加载、算术非流式生成及中文流式生成。测试配置为 GPU 2～7、30 层 GPU 卸载、CPU 混合加载、上下文 2048、单并发；不能将该结果视为长上下文、视觉、工具调用或高并发验证。
