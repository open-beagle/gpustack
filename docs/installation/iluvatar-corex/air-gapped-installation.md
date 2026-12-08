# CoreX 离线安装

离线 BI-V150 主机需预先安装 CoreX 5.0.0 驱动、Docker 和天数容器运行时。镜像配置及驱动文件映射见[安装与构建](./online-installation.md)。

在联网环境完成基础镜像和应用镜像构建、发布与验证后，导出应用镜像。应用镜像已包含基础镜像各层，不需要单独导出厂商镜像。

```bash
docker pull registry.cn-qingdao.aliyuncs.com/wod/windstack:v0.7.17-corex
docker save registry.cn-qingdao.aliyuncs.com/wod/windstack:v0.7.17-corex \
  -o windstack-v0.7.17-corex.tar
sha256sum windstack-v0.7.17-corex.tar > windstack-v0.7.17-corex.tar.sha256
```

上述标签须已成功发布。将文件及校验清单传到离线主机：

```bash
sha256sum -c windstack-v0.7.17-corex.tar.sha256
docker load -i windstack-v0.7.17-corex.tar
ixsmi
```

使用安装指南中的启动命令，将测试镜像标签换成导入的应用标签，并挂载本地模型。默认 vLLM 使用镜像内厂商版本，不指定其他后端版本；模型文件和 tokenizer 等资源必须完整准备，避免运行时联网下载。

迁移旧业务前备份数据，在独立数据目录完成数据库迁移与真实推理验证。CoreX 4.3 的旧应用镜像不能直接替代本次构建的 5.0 应用镜像。
