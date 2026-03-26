# Kubernetes 部署

<cite>
**本文引用的文件**   
- [docs/部署/kubernetes.md](file://docs/部署/kubernetes.md)
- [docs/部署/frameworks/helm.md](file://docs/部署/frameworks/helm.md)
- [docker/Dockerfile](file://docker/Dockerfile)
- [docker/docker-bake.hcl](file://docker/docker-bake.hcl)
- [examples/online_serving/chart-helm/values.yaml](file://examples/online_serving/chart-helm/values.yaml)
- [examples/online_serving/chart-helm/templates/deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)
- [examples/online_serving/chart-helm/templates/service.yaml](file://examples/online_serving/chart-helm/templates/service.yaml)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考量](#性能考量)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本技术文档面向在 Kubernetes 集群中部署 vLLM 的工程实践，覆盖从原生 Deployment 到 Helm Chart 的多种方式，重点说明以下方面：
- 原生 Kubernetes 资源：Deployment、Service、ConfigMap、Secret、PVC、HPA 等
- GPU 资源调度与设备插件（NVIDIA/AMD）配置
- 水平与垂直扩展策略（副本数、资源请求/限制）
- 服务发现与负载均衡
- Ingress 配置（TLS 终止、路径路由）
- 监控与日志集成建议
- 完整部署清单与 Helm 配置模板

## 项目结构
围绕 Kubernetes 部署的相关资料主要分布在以下位置：
- 文档：docs/部署/kubernetes.md、docs/部署/frameworks/helm.md
- 容器镜像：docker/Dockerfile、docker/docker-bake.hcl
- Helm Chart 示例：examples/online_serving/chart-helm 下的 values.yaml 与 templates/*

```mermaid
graph TB
subgraph "文档"
K8sDoc["docs/部署/kubernetes.md"]
HelmDoc["docs/部署/frameworks/helm.md"]
end
subgraph "容器镜像"
Dockerfile["docker/Dockerfile"]
Bake["docker/docker-bake.hcl"]
end
subgraph "Helm Chart 示例"
Values["examples/online_serving/chart-helm/values.yaml"]
TmplDep["examples/online_serving/chart-helm/templates/deployment.yaml"]
TmplSvc["examples/online_serving/chart-helm/templates/service.yaml"]
end
K8sDoc --> TmplDep
K8sDoc --> TmplSvc
HelmDoc --> Values
HelmDoc --> TmplDep
HelmDoc --> TmplSvc
Dockerfile --> TmplDep
Bake --> Dockerfile
```

**图表来源**
- [docs/部署/kubernetes.md](file://docs/部署/kubernetes.md)
- [docs/部署/frameworks/helm.md](file://docs/部署/frameworks/helm.md)
- [docker/Dockerfile](file://docker/Dockerfile)
- [docker/docker-bake.hcl](file://docker/docker-bake.hcl)
- [examples/online_serving/chart-helm/values.yaml](file://examples/online_serving/chart-helm/values.yaml)
- [examples/online_serving/chart-helm/templates/deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)
- [examples/online_serving/chart-helm/templates/service.yaml](file://examples/online_serving/chart-helm/templates/service.yaml)

**章节来源**
- [docs/部署/kubernetes.md](file://docs/部署/kubernetes.md)
- [docs/部署/frameworks/helm.md](file://docs/部署/frameworks/helm.md)
- [docker/Dockerfile](file://docker/Dockerfile)
- [docker/docker-bake.hcl](file://docker/docker-bake.hcl)
- [examples/online_serving/chart-helm/values.yaml](file://examples/online_serving/chart-helm/values.yaml)
- [examples/online_serving/chart-helm/templates/deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)
- [examples/online_serving/chart-helm/templates/service.yaml](file://examples/online_serving/chart-helm/templates/service.yaml)

## 核心组件
- vLLM 服务容器：通过 Dockerfile 构建，支持 CUDA 运行时与预编译内核缓存，适配 GPU 推理
- Helm Chart：提供可复用的部署模板，包含 Deployment、Service、PVC、HPA、探针、资源与初始化容器等
- 原生资源：Deployment（含探针、资源、GPU 调度）、Service（ClusterIP/NodePort/LoadBalancer）、PVC（模型缓存）、Secret（Hugging Face Token）

**章节来源**
- [docker/Dockerfile](file://docker/Dockerfile)
- [examples/online_serving/chart-helm/values.yaml](file://examples/online_serving/chart-helm/values.yaml)
- [examples/online_serving/chart-helm/templates/deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)
- [examples/online_serving/chart-helm/templates/service.yaml](file://examples/online_serving/chart-helm/templates/service.yaml)
- [docs/部署/kubernetes.md](file://docs/部署/kubernetes.md)

## 架构总览
下图展示 vLLM 在 Kubernetes 中的典型部署架构，涵盖 Pod、Service、PVC、HPA 以及可选的 Ingress。

```mermaid
graph TB
subgraph "客户端"
C1["应用/SDK/CLI"]
Ingress["Ingress 控制器"]
end
subgraph "Kubernetes"
SVC["Service(ClusterIP)"]
HPA["HorizontalPodAutoscaler"]
POD1["Pod(vLLM)"]
PODN["Pod(vLLM)"]
PVC["PersistentVolumeClaim(/data)"]
SECRET["Secret(HF_TOKEN)"]
CM["ConfigMap(可选)"]
end
subgraph "存储"
S3["S3/对象存储(可选)"]
end
C1 --> Ingress --> SVC
Ingress --> SVC
SVC --> POD1
SVC --> PODN
POD1 --> PVC
POD1 --> SECRET
POD1 --> CM
PODN --> PVC
PODN --> SECRET
PODN --> CM
POD1 -. 可选 .-> S3
PODN -. 可选 .-> S3
POD1 --> HPA
PODN --> HPA
```

**图表来源**
- [examples/online_serving/chart-helm/templates/deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)
- [examples/online_serving/chart-helm/templates/service.yaml](file://examples/online_serving/chart-helm/templates/service.yaml)
- [examples/online_serving/chart-helm/values.yaml](file://examples/online_serving/chart-helm/values.yaml)
- [docs/部署/kubernetes.md](file://docs/部署/kubernetes.md)

## 详细组件分析

### 原生 Kubernetes 部署（CPU/GPU）
- PVC 与 Secret：用于模型缓存与访问受限模型所需的 Hugging Face Token
- Deployment：容器端口、命令参数、环境变量、卷挂载、探针、资源请求/限制、GPU 调度
- Service：ClusterIP 暴露 8000 端口，便于集群内部访问或配合 Ingress 外部暴露
- GPU 调度：通过资源键名区分不同厂商 GPU；NVIDIA 使用 nvidia.com/gpu，AMD 使用 amd.com/gpu
- 共享内存：推理时需访问 /dev/shm，可通过 emptyDir(memory) 提供

```mermaid
flowchart TD
Start(["开始"]) --> PVC["创建 PVC<br/>用于模型缓存"]
PVC --> Secret["创建 Secret<br/>HF_TOKEN"]
Secret --> Dep["创建 Deployment<br/>vLLM 容器<br/>端口/命令/探针/资源/GPU"]
Dep --> Vol["挂载 PVC 到 /root/.cache/huggingface<br/>或 /data"]
Dep --> Probe["健康检查探针 /health"]
Dep --> GPU["资源请求/限制<br/>nvidia.com/gpu 或 amd.com/gpu"]
Dep --> SHM["emptyDir(memory) 挂载 /dev/shm"]
Dep --> Svc["创建 Service(ClusterIP:8000)"]
Svc --> End(["完成"])
```

**图表来源**
- [docs/部署/kubernetes.md](file://docs/部署/kubernetes.md)

**章节来源**
- [docs/部署/kubernetes.md](file://docs/部署/kubernetes.md)

### Helm Chart 部署
- Chart 结构：values.yaml 定义镜像、副本数、资源、探针、初始化容器、HPA、PVC 等
- 模板：deployment.yaml、service.yaml、hpa.yaml、pvc.yaml、secrets.yaml、configmap.yaml 等
- 初始化容器：可选的模型下载与等待容器，结合 PVC 存储模型权重
- GPU 调度：当检测到 GPU 请求/限制大于 0 时自动设置 runtimeClassName 与节点亲和

```mermaid
sequenceDiagram
participant U as "用户"
participant Helm as "Helm CLI"
participant K as "Kubernetes API"
participant T as "Helm 模板引擎"
participant D as "Deployment"
participant S as "Service"
participant P as "PVC"
U->>Helm : "helm upgrade --install -f values.yaml"
Helm->>T : "渲染模板"
T-->>Helm : "生成 YAML 清单"
Helm->>K : "apply 清单"
K-->>D : "创建 Deployment"
K-->>S : "创建 Service"
K-->>P : "创建 PVC"
D->>P : "挂载 /data"
D-->>U : "Pod 就绪后对外提供服务"
```

**图表来源**
- [docs/部署/frameworks/helm.md](file://docs/部署/frameworks/helm.md)
- [examples/online_serving/chart-helm/values.yaml](file://examples/online_serving/chart-helm/values.yaml)
- [examples/online_serving/chart-helm/templates/deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)
- [examples/online_serving/chart-helm/templates/service.yaml](file://examples/online_serving/chart-helm/templates/service.yaml)

**章节来源**
- [docs/部署/frameworks/helm.md](file://docs/部署/frameworks/helm.md)
- [examples/online_serving/chart-helm/values.yaml](file://examples/online_serving/chart-helm/values.yaml)
- [examples/online_serving/chart-helm/templates/deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)
- [examples/online_serving/chart-helm/templates/service.yaml](file://examples/online_serving/chart-helm/templates/service.yaml)

### GPU 资源调度与设备插件
- NVIDIA：使用 nvidia.com/gpu 作为资源键名；需要安装 NVIDIA Kubernetes 设备插件
- AMD：使用 amd.com/gpu 作为资源键名；示例中启用 hostNetwork/hostIPC 并配置安全上下文
- Helm Chart：当检测到 GPU 资源请求/限制大于 0 时，自动设置 runtimeClassName 与节点亲和

```mermaid
flowchart TD
A["设置 resources.limits/requests<br/>nvidia.com/gpu 或 amd.com/gpu"] --> B{"是否大于 0？"}
B -- 否 --> C["普通 CPU Pod"]
B -- 是 --> D["设置 runtimeClassName<br/>nvidia 或其他"]
D --> E["节点亲和：匹配 GPU 产品"]
E --> F["调度到具备对应 GPU 的节点"]
```

**图表来源**
- [examples/online_serving/chart-helm/templates/deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)
- [docs/部署/frameworks/helm.md](file://docs/部署/frameworks/helm.md)
- [docs/部署/kubernetes.md](file://docs/部署/kubernetes.md)

**章节来源**
- [examples/online_serving/chart-helm/templates/deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)
- [docs/部署/frameworks/helm.md](file://docs/部署/frameworks/helm.md)
- [docs/部署/kubernetes.md](file://docs/部署/kubernetes.md)

### 水平与垂直扩展
- 垂直扩展：通过调整 resources.requests/limits 中的 CPU、内存与 GPU 数量实现
- 水平扩展：通过 replicaCount 增加副本数；结合 HPA 实现基于 CPU 利用率的自动扩缩容
- Helm 参数：autoscaling.enabled/minReplicas/maxReplicas/targetCPUUtilizationPercentage

```mermaid
flowchart TD
Start(["开始"]) --> V["调整 resources.limits/requests<br/>提升单副本资源"]
V --> H["设置 replicaCount > 1"]
H --> HPAAuto{"启用 HPA？"}
HPAAuto -- 否 --> Done(["完成"])
HPAAuto -- 是 --> HPAConf["配置 HPA<br/>目标 CPU 利用率"]
HPAConf --> Done
```

**图表来源**
- [examples/online_serving/chart-helm/values.yaml](file://examples/online_serving/chart-helm/values.yaml)
- [examples/online_serving/chart-helm/templates/hpa.yaml](file://examples/online_serving/chart-helm/templates/hpa.yaml)

**章节来源**
- [examples/online_serving/chart-helm/values.yaml](file://examples/online_serving/chart-helm/values.yaml)

### 服务发现与负载均衡
- Service 类型：ClusterIP 暴露 8000 端口；如需外部访问，可配合 Ingress 或将 Service 类型改为 LoadBalancer/NodePort
- 标签选择器：确保 Service 选择器与 Deployment 标签一致
- 探针：/health 路径用于就绪/存活探针，保障滚动更新与健康检查

```mermaid
sequenceDiagram
participant Client as "客户端"
participant Ingress as "Ingress"
participant Svc as "Service(ClusterIP)"
participant Pod as "vLLM Pod"
Client->>Ingress : "HTTP 请求"
Ingress->>Svc : "转发到目标端口"
Svc->>Pod : "按标签选择 Pod"
Pod-->>Client : "返回响应"
```

**图表来源**
- [examples/online_serving/chart-helm/templates/service.yaml](file://examples/online_serving/chart-helm/templates/service.yaml)
- [examples/online_serving/chart-helm/templates/deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)

**章节来源**
- [examples/online_serving/chart-helm/templates/service.yaml](file://examples/online_serving/chart-helm/templates/service.yaml)
- [examples/online_serving/chart-helm/templates/deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)

### Ingress 配置（TLS 终止与路径路由）
- 路由规则：将 /v1/* 路径转发至 Service
- TLS 终止：在 Ingress 上配置证书与密钥，实现 HTTPS 访问
- 注意：确保 Service 暴露 8000 端口并正确选择 vLLM Pod

```mermaid
flowchart TD
A["Ingress 规则"] --> B["路径前缀 /v1/*"]
B --> C["转发到 Service:8000"]
C --> D["TLS 终止(证书/密钥)"]
D --> E["客户端 HTTPS 访问"]
```

**图表来源**
- [docs/部署/kubernetes.md](file://docs/部署/kubernetes.md)

**章节来源**
- [docs/部署/kubernetes.md](file://docs/部署/kubernetes.md)

### 监控与日志集成
- 日志采集：建议使用 DaemonSet 方式在节点上收集容器 stdout/stderr
- 指标采集：Prometheus 抓取 /metrics（若 vLLM 暴露指标端点），或使用 Kubernetes 指标
- 建议：结合 Prometheus Operator 与 Grafana，建立统一监控面板

[本节为通用实践建议，不直接分析具体文件]

### 完整部署清单与配置模板
- 原生清单参考：Deployment、Service、PVC、Secret、HPA（可选）
- Helm 清单参考：values.yaml、deployment.yaml、service.yaml、hpa.yaml、pvc.yaml、secrets.yaml、configmap.yaml

**章节来源**
- [docs/部署/kubernetes.md](file://docs/部署/kubernetes.md)
- [docs/部署/frameworks/helm.md](file://docs/部署/frameworks/helm.md)
- [examples/online_serving/chart-helm/values.yaml](file://examples/online_serving/chart-helm/values.yaml)
- [examples/online_serving/chart-helm/templates/deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)
- [examples/online_serving/chart-helm/templates/service.yaml](file://examples/online_serving/chart-helm/templates/service.yaml)

## 依赖关系分析
- 镜像构建：Dockerfile 与 docker-bake.hcl 定义了 CUDA 版本、Python 版本、PyTorch 依赖、预编译内核缓存等
- 运行时：容器镜像内置 vLLM 服务启动命令与端口；Helm Chart 通过 values.yaml 注入命令参数
- 调度：GPU 资源键名与 runtimeClassName、节点亲和共同决定调度行为

```mermaid
graph LR
DF["docker/Dockerfile"] --> IMG["vLLM 镜像"]
DB["docker/docker-bake.hcl"] --> DF
VAL["examples/online_serving/chart-helm/values.yaml"] --> TPL["templates/*"]
TPL --> K8S["Kubernetes 资源"]
IMG --> K8S
```

**图表来源**
- [docker/Dockerfile](file://docker/Dockerfile)
- [docker/docker-bake.hcl](file://docker/docker-bake.hcl)
- [examples/online_serving/chart-helm/values.yaml](file://examples/online_serving/chart-helm/values.yaml)
- [examples/online_serving/chart-helm/templates/deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)

**章节来源**
- [docker/Dockerfile](file://docker/Dockerfile)
- [docker/docker-bake.hcl](file://docker/docker-bake.hcl)
- [examples/online_serving/chart-helm/values.yaml](file://examples/online_serving/chart-helm/values.yaml)
- [examples/online_serving/chart-helm/templates/deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)

## 性能考量
- CUDA 前向兼容：可通过环境变量开启以适配较旧驱动
- 共享内存：推理时访问 /dev/shm，建议使用 emptyDir(memory) 并设置合理大小
- 批处理与分片：根据模型与硬件能力调整 max_num_batched_tokens、enable-chunked-prefill 等参数
- 资源预留：为 GPU 与 CPU/内存设置合理的 requests/limits，避免抢占与 OOM

**章节来源**
- [docker/Dockerfile](file://docker/Dockerfile)
- [docs/部署/kubernetes.md](file://docs/部署/kubernetes.md)
- [examples/online_serving/chart-helm/values.yaml](file://examples/online_serving/chart-helm/values.yaml)

## 故障排查指南
- 启动/就绪探针失败且日志出现“KeyboardInterrupt: terminated”：通常因启动时间过长导致探针失败阈值过低，应适当提高 failureThreshold 或移除探针进行基准测试后再恢复
- GPU 调度失败：确认已安装对应厂商设备插件，并检查节点标签与亲和配置
- 模型下载慢：使用 PVC + 初始化容器从 S3 同步模型，或提前将模型缓存到共享存储

**章节来源**
- [docs/部署/kubernetes.md](file://docs/部署/kubernetes.md)
- [examples/online_serving/chart-helm/values.yaml](file://examples/online_serving/chart-helm/values.yaml)

## 结论
通过原生资源与 Helm Chart 两种方式，vLLM 可在 Kubernetes 中高效地进行 GPU 推理服务部署。结合合适的资源规划、探针配置、Ingress 与监控体系，可以实现稳定、可观测、可扩展的生产级服务。

## 附录
- 原生部署清单参考路径
  - [Deployment 清单](file://docs/部署/kubernetes.md)
  - [Service 清单](file://docs/部署/kubernetes.md)
  - [PVC/Secret 清单](file://docs/部署/kubernetes.md)
- Helm Chart 清单参考路径
  - [values.yaml](file://examples/online_serving/chart-helm/values.yaml)
  - [deployment.yaml](file://examples/online_serving/chart-helm/templates/deployment.yaml)
  - [service.yaml](file://examples/online_serving/chart-helm/templates/service.yaml)
  - [hpa.yaml](file://examples/online_serving/chart-helm/templates/hpa.yaml)
  - [pvc.yaml](file://examples/online_serving/chart-helm/templates/pvc.yaml)
  - [secrets.yaml](file://examples/online_serving/chart-helm/templates/secrets.yaml)
  - [configmap.yaml](file://examples/online_serving/chart-helm/templates/configmap.yaml)