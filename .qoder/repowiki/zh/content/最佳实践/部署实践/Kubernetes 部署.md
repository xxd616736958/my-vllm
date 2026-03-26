# Kubernetes 部署

<cite>
**本文引用的文件**
- [Chart.yaml](file://examples/online_serving/chart-helm/Chart.yaml)
- [values.yaml](file://examples/online_serving/chart-helm/values.yaml)
- [deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)
- [service.yaml](file://examples/online_serving/chart-helm/templates/service.yaml)
- [hpa.yaml](file://examples/online_serving/chart-helm/templates/hpa.yaml)
- [poddisruptionbudget.yaml](file://examples/online_serving/chart-helm/templates/poddisruptionbudget.yaml)
- [configmap.yaml](file://examples/online_serving/chart-helm/templates/configmap.yaml)
- [secrets.yaml](file://examples/online_serving/chart-helm/templates/secrets.yaml)
- [pvc.yaml](file://examples/online_serving/chart-helm/templates/pvc.yaml)
- [custom-objects.yaml](file://examples/online_serving/chart-helm/templates/custom-objects.yaml)
- [k8s.md](file://docs/deployment/k8s.md)
- [README.md（Helm Chart）](file://examples/online_serving/chart-helm/README.md)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考虑](#性能考虑)
8. [故障排除指南](#故障排除指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本指南面向在 Kubernetes 上部署 vLLM 的用户，提供从 Helm Chart 使用到清单示例、服务暴露、Ingress 配置、HPA 自动扩缩容、PDB 与优雅停机、以及部署验证与故障排除的完整实践。内容基于仓库中 Helm Chart 模板与官方 Kubernetes 部署文档，确保可操作性与可追溯性。

## 项目结构
Helm Chart 位于 examples/online_serving/chart-helm，包含 Chart 元数据、默认值、模板与测试说明；Kubernetes 部署指南位于 docs/deployment/k8s.md。

```mermaid
graph TB
A["Chart.yaml<br/>图表元数据"] --> B["values.yaml<br/>默认值与参数"]
B --> C["templates/deployment.yaml<br/>Deployment 模板"]
B --> D["templates/service.yaml<br/>Service 模板"]
B --> E["templates/hpa.yaml<br/>HPA 模板"]
B --> F["templates/poddisruptionbudget.yaml<br/>PDB 模板"]
B --> G["templates/configmap.yaml<br/>ConfigMap 模板"]
B --> H["templates/secrets.yaml<br/>Secret 模板"]
B --> I["templates/pvc.yaml<br/>PVC 模板"]
B --> J["templates/custom-objects.yaml<br/>自定义对象模板"]
K["k8s.md<br/>K8s 部署指南"] -.参考.-> C
K -.参考.-> D
```

图示来源
- [Chart.yaml:1-22](file://examples/online_serving/chart-helm/Chart.yaml#L1-L22)
- [values.yaml:1-175](file://examples/online_serving/chart-helm/values.yaml#L1-L175)
- [deployment.yaml:1-131](file://examples/online_serving/chart-helm/templates/deployment.yaml#L1-L131)
- [service.yaml:1-14](file://examples/online_serving/chart-helm/templates/service.yaml#L1-L14)
- [hpa.yaml:1-31](file://examples/online_serving/chart-helm/templates/hpa.yaml#L1-L31)
- [poddisruptionbudget.yaml:1-7](file://examples/online_serving/chart-helm/templates/poddisruptionbudget.yaml#L1-L7)
- [configmap.yaml:1-11](file://examples/online_serving/chart-helm/templates/configmap.yaml#L1-L11)
- [secrets.yaml:1-10](file://examples/online_serving/chart-helm/templates/secrets.yaml#L1-L10)
- [pvc.yaml:1-13](file://examples/online_serving/chart-helm/templates/pvc.yaml#L1-L13)
- [custom-objects.yaml:1-6](file://examples/online_serving/chart-helm/templates/custom-objects.yaml#L1-L6)
- [k8s.md:1-404](file://docs/deployment/k8s.md#L1-L404)

章节来源
- [Chart.yaml:1-22](file://examples/online_serving/chart-helm/Chart.yaml#L1-L22)
- [README.md（Helm Chart）:1-34](file://examples/online_serving/chart-helm/README.md#L1-L34)

## 核心组件
- Helm Chart：定义应用类型、版本与维护者信息，作为打包与发布入口。
- 默认值与参数：集中管理镜像、端口、副本数、资源、GPU 类型、探针、HPA、PDB、Init 容器、额外容器、ConfigMap/Secrets、PVC 等。
- 模板：生成 Deployment、Service、HPA、PDB、ConfigMap、Secret、PVC、自定义对象等清单。
- 参考文档：官方 Kubernetes 部署指南提供 CPU/GPU 场景的原生清单与验证步骤。

章节来源
- [values.yaml:1-175](file://examples/online_serving/chart-helm/values.yaml#L1-L175)
- [deployment.yaml:1-131](file://examples/online_serving/chart-helm/templates/deployment.yaml#L1-L131)
- [service.yaml:1-14](file://examples/online_serving/chart-helm/templates/service.yaml#L1-L14)
- [hpa.yaml:1-31](file://examples/online_serving/chart-helm/templates/hpa.yaml#L1-L31)
- [poddisruptionbudget.yaml:1-7](file://examples/online_serving/chart-helm/templates/poddisruptionbudget.yaml#L1-L7)
- [configmap.yaml:1-11](file://examples/online_serving/chart-helm/templates/configmap.yaml#L1-L11)
- [secrets.yaml:1-10](file://examples/online_serving/chart-helm/templates/secrets.yaml#L1-L10)
- [pvc.yaml:1-13](file://examples/online_serving/chart-helm/templates/pvc.yaml#L1-L13)
- [custom-objects.yaml:1-6](file://examples/online_serving/chart-helm/templates/custom-objects.yaml#L1-L6)
- [k8s.md:1-404](file://docs/deployment/k8s.md#L1-L404)

## 架构总览
下图展示 vLLM 在 Kubernetes 中的典型部署拓扑：Deployment 管理多个 Pod，每个 Pod 内运行 vLLM 容器；Service 提供稳定访问入口；可选 HPA 基于资源使用率自动扩缩；PDB 保障可用性；Init 容器用于模型下载与就绪等待；ConfigMap/Secret 注入配置与密钥；PVC 存储模型缓存。

```mermaid
graph TB
subgraph "命名空间"
SVC["Service<br/>ClusterIP/NodePort/LoadBalancer"]
DEP["Deployment<br/>replicas=N"]
POD1["Pod #1"]
POD2["Pod #2"]
PODN["Pod #N"]
HPA["HPA<br/>基于资源利用率"]
PDB["PDB<br/>maxUnavailable"]
CM["ConfigMap<br/>注入环境变量"]
SEC["Secret<br/>敏感配置"]
PVC["PVC<br/>模型缓存存储"]
end
DEP --> POD1
DEP --> POD2
DEP --> PODN
POD1 --> SVC
POD2 --> SVC
PODN --> SVC
HPA --> DEP
PDB --> DEP
CM --> POD1
CM --> POD2
CM --> PODN
SEC --> POD1
SEC --> POD2
SEC --> PODN
PVC --> POD1
PVC --> POD2
PVC --> PODN
```

图示来源
- [deployment.yaml:1-131](file://examples/online_serving/chart-helm/templates/deployment.yaml#L1-L131)
- [service.yaml:1-14](file://examples/online_serving/chart-helm/templates/service.yaml#L1-L14)
- [hpa.yaml:1-31](file://examples/online_serving/chart-helm/templates/hpa.yaml#L1-L31)
- [poddisruptionbudget.yaml:1-7](file://examples/online_serving/chart-helm/templates/poddisruptionbudget.yaml#L1-L7)
- [configmap.yaml:1-11](file://examples/online_serving/chart-helm/templates/configmap.yaml#L1-L11)
- [secrets.yaml:1-10](file://examples/online_serving/chart-helm/templates/secrets.yaml#L1-L10)
- [pvc.yaml:1-13](file://examples/online_serving/chart-helm/templates/pvc.yaml#L1-L13)

## 详细组件分析

### Helm Chart 使用与参数
- Chart 元数据：声明应用类型、版本与维护者。
- 默认值与参数：集中在 values.yaml，覆盖镜像仓库/标签、启动命令、容器端口、Service 名称/端口、副本数、部署策略、资源请求/限制、GPU 类型、HPA 开关与阈值、探针、Init 容器（含 S3 模型下载）、额外容器、ConfigMap/Secret、PVC 大小、PDB 最大不可用数、自定义对象等。
- 模板渲染：通过 helpers 与 values 渲染出最终清单；支持根据资源中 GPU 数量自动设置 runtimeClassName 与节点亲和。

章节来源
- [Chart.yaml:1-22](file://examples/online_serving/chart-helm/Chart.yaml#L1-L22)
- [values.yaml:1-175](file://examples/online_serving/chart-helm/values.yaml#L1-L175)
- [deployment.yaml:118-131](file://examples/online_serving/chart-helm/templates/deployment.yaml#L118-L131)

### Deployment 清单（副本数、资源、滚动更新）
- 副本数：由 replicaCount 控制。
- 资源限制与请求：requests/limits 支持 CPU、内存与 GPU（nvidia.com/gpu），GPU 数大于 0 时启用 runtimeClassName 与节点亲和。
- 滚动更新策略：可通过 deploymentStrategy 自定义（如滚动更新相关字段）。
- 探针：readinessProbe 与 livenessProbe 均指向容器端口的 /health 路径，可按需调整初始延迟与失败阈值。
- Init 容器：当启用 extraInit.modelDownload 时，会注入等待与下载模型的 init 容器，并挂载 PVC。
- 额外容器：extraContainers 支持注入 sidecar。
- 环境与配置：支持 env、envFrom（ConfigMap/Secret/外部配置）。
- 卷与挂载：默认挂载 PVC 到 /data。

```mermaid
flowchart TD
Start(["开始渲染 Deployment"]) --> SetReplicas["设置副本数"]
SetReplicas --> SetResources["设置资源请求/限制<br/>含 GPU"]
SetResources --> SetProbes["配置就绪/存活探针"]
SetProbes --> InitEnabled{"是否启用模型下载 Init 容器？"}
InitEnabled --> |是| AddInit["添加等待与下载 Init 容器<br/>挂载 PVC"]
InitEnabled --> |否| SkipInit["跳过 Init 容器"]
AddInit --> ExtraContainers{"是否有额外容器？"}
SkipInit --> ExtraContainers
ExtraContainers --> |是| AppendExtra["追加额外容器"]
ExtraContainers --> |否| EnvFrom["注入环境变量与配置"]
AppendExtra --> EnvFrom
EnvFrom --> Render["输出 Deployment 清单"]
```

图示来源
- [deployment.yaml:1-131](file://examples/online_serving/chart-helm/templates/deployment.yaml#L1-L131)
- [values.yaml:22-60](file://examples/online_serving/chart-helm/values.yaml#L22-L60)

章节来源
- [deployment.yaml:1-131](file://examples/online_serving/chart-helm/templates/deployment.yaml#L1-L131)
- [values.yaml:22-60](file://examples/online_serving/chart-helm/values.yaml#L22-L60)

### Service 配置（ClusterIP/NodePort/LoadBalancer）
- 默认类型：ClusterIP，暴露容器端口。
- 可通过 values.yaml 覆盖 serviceName、servicePort 与额外端口列表。
- 若需外部访问，可在 values 中调整 servicePort 或在安装时覆写；也可在集群中结合 Ingress 控制器实现。

章节来源
- [service.yaml:1-14](file://examples/online_serving/chart-helm/templates/service.yaml#L1-L14)
- [values.yaml:15-21](file://examples/online_serving/chart-helm/values.yaml#L15-L21)

### Ingress 控制器配置
- 仓库未提供 Ingress 模板，但官方文档提供了使用方式与注意事项。建议在集群中部署 Ingress 控制器（如 Nginx、Traefik、Contour 等），并为 vLLM Service 创建 Ingress，以实现 TLS 终止、路径路由与负载均衡。
- 参考官方文档中的部署与验证步骤，结合 Ingress 的证书管理与后端健康检查进行配置。

章节来源
- [k8s.md:338-388](file://docs/deployment/k8s.md#L338-L388)

### HorizontalPodAutoscaler（HPA）
- 启用条件：autoscaling.enabled=true。
- 范围：minReplicas/maxReplicas。
- 指标：当前模板支持基于 CPU 利用率的资源指标；可扩展增加内存利用率或自定义指标。
- 关联目标：scaleTargetRef 指向 Deployment。

```mermaid
sequenceDiagram
participant K as "Kubernetes API"
participant H as "HPA 控制器"
participant D as "Deployment"
participant P as "Pods"
K->>H : "上报资源使用率"
H->>H : "计算目标副本数"
H->>D : "更新 replicas"
D->>P : "按策略增减 Pod"
Note over H,D : "受 minReplicas/maxReplicas 限制"
```

图示来源
- [hpa.yaml:1-31](file://examples/online_serving/chart-helm/templates/hpa.yaml#L1-L31)
- [values.yaml:49-60](file://examples/online_serving/chart-helm/values.yaml#L49-L60)

章节来源
- [hpa.yaml:1-31](file://examples/online_serving/chart-helm/templates/hpa.yaml#L1-L31)
- [values.yaml:49-60](file://examples/online_serving/chart-helm/values.yaml#L49-L60)

### PodDisruptionBudget（PDB）与优雅停机
- PDB：通过 maxUnavailablePodDisruptionBudget 设置最大不可用副本数，默认值来自 values。
- 优雅停机：可通过 Pod 的 terminationGracePeriodSeconds 与优雅关闭信号处理实现；若需要更细粒度控制，可在 Deployment 的模板中补充相应字段。

章节来源
- [poddisruptionbudget.yaml:1-7](file://examples/online_serving/chart-helm/templates/poddisruptionbudget.yaml#L1-L7)
- [values.yaml:73-75](file://examples/online_serving/chart-helm/values.yaml#L73-L75)

### ConfigMap 与 Secret 注入
- ConfigMap：将 configs 字段渲染为键值对注入到容器环境。
- Secret：将 secrets 字段以 base64 编码注入为 Opaque Secret。
- 外部配置：支持通过 externalConfigs 扩展注入来源。

章节来源
- [configmap.yaml:1-11](file://examples/online_serving/chart-helm/templates/configmap.yaml#L1-L11)
- [secrets.yaml:1-10](file://examples/online_serving/chart-helm/templates/secrets.yaml#L1-L10)
- [values.yaml:61-69](file://examples/online_serving/chart-helm/values.yaml#L61-L69)

### PVC 与模型缓存
- 当启用 extraInit.modelDownload 时，会创建 PVC 并挂载到 /data，便于模型下载与缓存。
- PVC 大小由 extraInit.pvcStorage 指定。

章节来源
- [pvc.yaml:1-13](file://examples/online_serving/chart-helm/templates/pvc.yaml#L1-L13)
- [values.yaml:134-136](file://examples/online_serving/chart-helm/values.yaml#L134-L136)

### 自定义对象与 Init 容器
- 自定义对象：customObjects 支持注入任意 CRD 或自定义资源。
- Init 容器：支持等待模型就绪与执行模型下载任务；可配置额外 initContainers。

章节来源
- [custom-objects.yaml:1-6](file://examples/online_serving/chart-helm/templates/custom-objects.yaml#L1-L6)
- [values.yaml:77-136](file://examples/online_serving/chart-helm/values.yaml#L77-L136)

## 依赖关系分析
- Chart 与模板：Chart.yaml 定义图表属性，values.yaml 提供参数，templates 下各模板按需渲染。
- 运行时依赖：GPU 场景依赖设备插件与 runtimeClassName；探针依赖容器内 /health 路径。
- 外部集成：Ingress 控制器、Prometheus/Grafana（监控）、Cert Manager（TLS）等可选组件。

```mermaid
graph LR
CH["Chart.yaml"] --> V["values.yaml"]
V --> T1["deployment.yaml"]
V --> T2["service.yaml"]
V --> T3["hpa.yaml"]
V --> T4["poddisruptionbudget.yaml"]
V --> T5["configmap.yaml"]
V --> T6["secrets.yaml"]
V --> T7["pvc.yaml"]
V --> T8["custom-objects.yaml"]
```

图示来源
- [Chart.yaml:1-22](file://examples/online_serving/chart-helm/Chart.yaml#L1-L22)
- [values.yaml:1-175](file://examples/online_serving/chart-helm/values.yaml#L1-L175)
- [deployment.yaml:1-131](file://examples/online_serving/chart-helm/templates/deployment.yaml#L1-L131)
- [service.yaml:1-14](file://examples/online_serving/chart-helm/templates/service.yaml#L1-L14)
- [hpa.yaml:1-31](file://examples/online_serving/chart-helm/templates/hpa.yaml#L1-L31)
- [poddisruptionbudget.yaml:1-7](file://examples/online_serving/chart-helm/templates/poddisruptionbudget.yaml#L1-L7)
- [configmap.yaml:1-11](file://examples/online_serving/chart-helm/templates/configmap.yaml#L1-L11)
- [secrets.yaml:1-10](file://examples/online_serving/chart-helm/templates/secrets.yaml#L1-L10)
- [pvc.yaml:1-13](file://examples/online_serving/chart-helm/templates/pvc.yaml#L1-L13)
- [custom-objects.yaml:1-6](file://examples/online_serving/chart-helm/templates/custom-objects.yaml#L1-L6)

## 性能考虑
- 资源规划：根据模型规模与并发需求合理设置 requests/limits；GPU 场景务必匹配节点 GPU 型号与驱动。
- 探针参数：初次加载模型耗时较长，适当提高 readinessProbe/livenessProbe 的 initialDelaySeconds 与 failureThreshold，避免误杀。
- 存储与共享内存：GPU 推理通常需要较大的共享内存（/dev/shm），请确保容器挂载足够大小的内存盘或使用 hostIPC/hostNetwork（视平台而定）。
- 扩缩容策略：HPA 基于 CPU 利用率；在高并发场景可结合自定义指标（如 QPS、队列长度）优化扩缩容阈值。

## 故障排除指南
- 探针失败与“KeyboardInterrupt: terminated”：若探针失败阈值过低导致容器被重启，应增大 failureThreshold 或临时移除探针观察启动时间。
- GPU 设备不可用：确认节点具备对应 GPU 型号与驱动，runtimeClassName 与节点亲和已正确设置。
- 模型下载卡住：检查 Init 容器的 S3 端点、凭证与路径配置；确保 PVC 可用且挂载成功。
- 访问异常：核对 Service 端口与选择器、Ingress 路由规则与证书；使用 curl 或浏览器验证 /health 与 /v1/completions 端点。

章节来源
- [k8s.md:390-400](file://docs/deployment/k8s.md#L390-L400)
- [deployment.yaml:118-131](file://examples/online_serving/chart-helm/templates/deployment.yaml#L118-L131)
- [values.yaml:77-136](file://examples/online_serving/chart-helm/values.yaml#L77-L136)

## 结论
通过 Helm Chart 可快速在 Kubernetes 上部署 vLLM，配合 Service、HPA、PDB、ConfigMap/Secret、PVC 与可选 Ingress，形成完整的生产级部署方案。建议结合官方文档与本指南逐步实施，并依据实际负载调优探针、资源与扩缩容策略。

## 附录

### 部署流程（Helm Chart）
- 准备：准备 values.yaml（或在安装时覆写），确保镜像仓库与标签可用。
- 安装：使用 helm install 指定 release 名称与 values。
- 验证：检查 Pod 就绪、Service 可访问、HPA/PDB 状态正常。
- 升级：修改 values 后使用 helm upgrade 应用变更。

章节来源
- [README.md（Helm Chart）:23-33](file://examples/online_serving/chart-helm/README.md#L23-L33)

### 部署流程（原生命名空间清单）
- 准备 PVC 与 Secret（用于模型缓存与访问令牌）。
- 应用 Deployment 与 Service，验证日志输出“Uvicorn running on http://...”。
- 如需外部访问，结合 Ingress 控制器配置 TLS 与路由。

章节来源
- [k8s.md:32-135](file://docs/deployment/k8s.md#L32-L135)
- [k8s.md:140-388](file://docs/deployment/k8s.md#L140-L388)