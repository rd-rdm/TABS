# MPP-GNN: GCN Optimizer Benchmark on OGBG-molpcba (Ascend NPU)

[← 返回 AI 训练算法测试基准首页](../README.md)

## 1. 任务简介

本任务聚焦于使用图卷积神经网络（GCN）在 **OGBG-molpcba** 数据集上进行多标签二分类任务，比较不同优化器（AdamW、NAdamW、Nesterov、Heavy Ball）在多 NPU 并行环境下的性能差异。

[GCN 配置](configs/gcn/adamW.yaml)将任务设为多标签分类。[损失函数](GNNPlus/loss/multilabel_classification_loss.py)过滤缺失标签后，使用 `BCEWithLogitsLoss` 计算二元交叉熵。评估时比较平均精度（AP，越高越好）随训练轮数的变化和最终表现。

## 2. 数据集

**ogbg-molpcba** 来自 Open Graph Benchmark (OGB)，由 PubChem BioAssay 中抽样得到。

- 每个图表示一个分子，节点 = 原子，边 = 化学键
- 节点特征：9 维（原子序数、手性、形式电荷等）
- 边特征：3 维（键类型、立体化学、共轭性）
- 数据集在首次运行时自动下载（约 2GB）

![](./images/1.png)
![](./images/2.png)

## 3. 模型架构

GCN 信息传递公式：

$$h_v^l=\sigma\left(\sum_{u \in \mathcal{N}(v) \cup\{v\}} \frac{1}{\sqrt{\hat{d}_u \hat{d}_v}} h_u^{l-1} W^l\right)$$

- 10 层 GCN，隐藏维度 512，mean pooling
- Batch size 512，100 epochs，cosine warmup scheduler
- 分布式训练（HCCL 后端，SyncBatchNorm）

## 4. 优化器参数

| Optimizer | weight_decay | lr | momentum | beta1 | beta2 |
|-----------|-------------|------|----------|-------|-------|
| AdamW | 1e-5 | 0.0005 | N/A | 0.9 | 0.999 |
| NAdamW | 1e-5 | 0.001 | N/A | 0.9 | 0.999 |
| Nesterov | 1.29e-7 | 2.5 | 0.9449 | N/A | N/A |
| Heavy Ball（SGDM） | 1e-5 | 0.5 | 0.9 | N/A | N/A |

## 5. 一键运行

### 环境要求

- **硬件**：昇腾 Ascend 910 NPU（至少 2 卡）
- **软件**：Docker、Ascend Driver + CANN（主机已安装）、Ascend Docker Runtime
- **网络**：首次运行需要互联网（下载数据集）；若使用 Dockerfile 构建方式，还需下载依赖包

### 快速开始

```bash
# 克隆仓库
git clone https://openi.pcl.ac.cn/TABS/algorithm_benchmark.git
cd algorithm_benchmark/MPP-GNN

# 一键运行（默认使用 NPU 4,5，运行全部 4 个优化器）
bash run_all.sh

# 自定义 NPU 和优化器
bash run_all.sh 0,1 adamW,ball,nadamW,nesterov
```

### 两种部署方式

#### 方式 A：预构建镜像（推荐，开箱即用）

将预构建的 Docker 镜像文件 `zlg-gnnplus-v1.tar.gz` 放入 `docker-env/` 目录：

```
MPP-GNN/docker-env/zlg-gnnplus-v1.tar.gz
```

`run_all.sh` 会自动检测并加载该镜像。镜像内已预装全部 Python 依赖（PyTorch、torch_npu、PyG 及其扩展），**无需编译，启动即用**。

#### 方式 B：从 Dockerfile 构建（需联网，首次约 15 分钟）

如果 `docker-env/` 下没有镜像文件，脚本会自动从 `Dockerfile` 构建基础镜像，然后在首次运行时安装所有 Python 依赖并从源码编译 PyG 扩展。后续运行会复用已安装的环境。

### 运行流程

`run_all.sh` 自动完成以下步骤：

1. **Docker 镜像**：加载预构建镜像 或 从 Dockerfile 构建
2. **启动容器**：挂载主机 Ascend 驱动和 CANN 工具包
3. **Python 环境**：检测镜像内是否已有依赖，若无则自动安装
4. **下载数据集**：自动下载 ogbg-molpcba（首次约 2-3 分钟）
5. **训练实验**：依次运行 4 个优化器配置，生成结果和对比图

### 输出

- `results_adamW/`, `results_ball/`, `results_nadamW/`, `results_nesterov/` — 训练结果
- `log_*.txt` — 训练日志
- `optimizer_train_ap_comparison.png` — AP 对比图

## 6. 项目结构

```
MPP-GNN/
├── run_all.sh              # 一键运行脚本
├── main.py                 # 训练入口
├── draw_test_ap.py         # 结果可视化
├── setup.py                # 包安装配置
├── docker-env/
│   ├── Dockerfile          # Docker 镜像定义（方式 B）
│   └── zlg-gnnplus-v1.tar.gz  # 预构建镜像（方式 A，需自行放入）
├── configs/gcn/            # 优化器配置文件
│   ├── adamW.yaml
│   ├── ball.yaml
│   ├── nadamW.yaml
│   └── nesterov.yaml
├── GNNPlus/                # 核心模型代码
│   ├── encoder/            # 节点/边编码器
│   ├── layer/              # GCN 层实现
│   ├── optimizer/          # 自定义优化器
│   ├── train/              # 训练循环
│   └── ...
├── images/                 # 文档图片
└── unittests/              # 单元测试
```

## 7. 测试结果

![四种优化器的 AP 对比](./images/4.png)

- **AdamW**：表现最好，AP 稳定在 ~0.27，收敛平稳
- **Heavy Ball**：早期波动较大，后期稳定在 ~0.26
- **Nesterov**：收敛速度快，表现接近 AdamW
- **NAdamW**：提升速度最慢，最终 AP 值较低

## 8. 技术细节

- 基于 [GraphGym](https://github.com/snap-stanford/GraphGym) 框架（PyG 集成版）
- 分布式训练使用 `torchrun` + HCCL 后端
- NPU 适配通过 `torch_npu` + `transfer_to_npu` 实现
- PyG 扩展（torch_scatter/sparse/cluster）从源码编译以支持 aarch64
- 仅 rank 0 保存结果，避免多卡输出冲突

### 依赖版本

| 包 | 版本 |
|---|---|
| torch | 2.1.0 |
| torchvision | 0.16.0 |
| torch_npu | 2.1.0.post8 |
| torch_geometric | 2.3.1 |
| scikit-learn | 1.4.0 |
| CANN | 8.x |
