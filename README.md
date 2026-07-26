# GNN-WTCDL：基于图神经网络的带距离约束加权目标覆盖求解器

基于 GNN（图神经网络）+ PPO + 自适应大邻域搜索（ALNS）的最大加权传感器-目标覆盖优化系统。

## 架构

```
数据 → GATv2 编码器（双向二分图）→ 策略头 → ALNS 算子 → SA 接受准则
```

- **GATv2Conv**：4 头注意力 + 高斯 RBF 边特征
- **传感器↔目标双向消息传递**，z-score 坐标归一化
- **PPO-CLIP 训练**，基于种群的 ALNS memetic 环境
- **推理侧双后补优化**：每步破坏-修复后，依次执行（1）**旋转后补**：按私有贡献升序对最低的 50% 传感器沿圆周搜索最佳方位角；（2）**链路滑动后补**：沿传感器初始位置→当前位置的链路方向滑动搜索更优位置。共 20 ALNS 步。

## 问题定义

在 $[0, 1000]^2$ 的二维平面上：放置 **m** 个传感器以覆盖 **n** 个带权重的目标点，覆盖半径 **r=50**，受限于单体移动预算 **b=250** 与总移动预算 **B=2000**。最大化被覆盖的目标权重之和。

## 实验结果（m10_n50，20 ALNS 步，双后补，GreedyCov 注入，CP-SAT 30s）

| 方法 | 平均权重 | 覆盖率 | 说明 |
|------|---------|--------|------|
| Greedy | 63.4 | 22.6% | 目标中心贪心 |
| GreedyCov | 121.6 | 43.4% | 传感器中心边际增益贪心，(1-1/e) 近似比 |
| CP-SAT Candidate | 126.1 | 45.0% | 候选位置枚举（沿传感器→目标方向 1% 步长采样），全部 OPTIMAL |
| **CP-SAT Subarea (SOTA)** | **129.7** | **46.3%** | 子区域离散化（Liang et al., 2021），圆盘交点枚举，全部 OPTIMAL |
| **RL（20步双后补）** | **135.6** | **48.4%** | GNN+PPO+ALNS+旋转后补+链路滑动后补，GreedyCov 注入 |

逐实例对比：

| 实例 | Greedy | GreedyCov | CP-SAT | Subarea(SOTA) | RL |
|------|--------|-----------|--------|---------------|-----|
| 000 | 60.3 | 149.3 | 158.3 | 142.1 | **159.3** |
| 001 | 64.1 | 92.5 | 92.5 | 105.9 | **123.2** |
| 002 | 76.7 | 120.2 | 125.6 | 130.6 | **141.9** |
| 003 | 67.4 | 131.5 | 133.3 | 131.2 | **135.4** |
| 004 | 86.3 | 147.4 | 156.3 | 158.7 | **163.0** |
| 005 | 40.3 | 95.7 | 95.7 | 85.9 | **102.3** |
| 006 | 52.0 | 115.7 | 125.3 | 135.0 | **136.9** |
| 007 | 77.3 | 141.4 | 149.4 | **163.8** | 148.9 |
| 008 | 65.6 | 116.1 | 114.0 | 122.3 | **129.1** |
| 009 | 44.1 | 106.4 | 110.6 | 121.4 | **115.4** |
| **平均** | **63.4** | **121.6** | **126.1** | **129.7** | **135.6** |

**关键发现**：
1. **CP-SAT Subarea (129.7) > CP-SAT Candidate (126.1)**：子区域离散化比候选位置枚举多覆盖 +3.6 权重，因为圆盘交点覆盖了候选采样遗漏的连续子区域。全部 10 个实例均为 **OPTIMAL**（<0.2s）
2. **Subarea 在 inst_007 (163.8) 超越 RL (148.9)**：说明 RL 在该实例的连续位置搜索未找到最优子区域
3. **RL (135.6) 整体仍领先 Subarea (129.7)**：连续搜索 + 后补的全局优化能力在多数实例上优于离散子区域枚举。best_ever 追踪修复使 inst_008 从 123.0 提升至 129.1（+6.1）
4. **RL vs Subarea = 104.5%**：RL 均值超过 SOTA 离散精确解法 4.5%

## 泛化实验：跨规模迁移（m10_n50 模型 → 5 个目标规模）

**配置**：20 ALNS 步，双后补，GreedyCov 注入，种子 42。CP-SAT 时间限制 30s/实例。
RL 推理使用 `--rl_max_steps 20`（默认 20），`benchmark.py` 已修复参数传递。

### 同分布推理

| 规模 | Greedy | GreedyCov | RL | CP-SAT | Subarea (SOTA) |
|------|--------|-----------|-----|--------|-----------------|
| m10_n50 | 63.4 | 121.6 | **135.6** | 126.1 | 129.7 |

### 跨规模迁移（5 个目标规模）

| 规模 | Greedy | GreedyCov | RL | CP-SAT Subarea | RL vs SOTA |
|------|--------|-----------|-----|----------------|------------|
| m20_n100 | 156.8 | 307.5 | **319.1** | 324.8 | 98.2% |
| m30_n150 | 279.5 | 492.4 | **505.4** | 548.1 | 92.2% |
| m10_n100 | 85.7 | 186.4 | **191.9** | 197.6 | 97.2% |
| m20_n200 | 251.7 | 494.9 | **501.1** | 541.4 | 92.6% |
| m30_n300 | 460.0 | 810.5 | **837.2** | 926.5 | 90.4% |

**所有 50 个跨规模实例 RL > GreedyCov，best_ever 追踪 + 精确预算修复保证 RL 始终优于暖启动基线。**

### 关键发现

1. **小规模同分布 (m10_n50)**：RL 104.5% 超越 SOTA
2. **小规模跨分布 (m20_n100, m10_n100)**：RL 97-98% 逼近 SOTA
3. **大规模跨分布 (m30_n150, m20_n200, m30_n300)**：RL 90-93% SOTA，分布偏移随规模增大
4. **GreedyCov 成本截断修复**：[environment.py#151](env/environment.py#L151) 中 `int(move*10)/10` → `np.linalg.norm`，解决了 GreedyCov init 低估预算导致超预算解的问题。修复前部分实例 RL 低于 GreedyCov（最大差 -41.1），修复后全部反超

## 项目结构

```
GNN-WTCDL/
├── model/                      # 核心模型层
│   ├── encoder.py              # GATv2Conv 编码器（3 层，4 注意力头）
│   ├── policy.py               # 策略调度网络（destroy/repair 选择 + critic 价值估计）
│   ├── agent.py                # PPO 智能体（批量图构建 + 采样 + 梯度回传）
│   └── inference.py            # 推理引擎（双后补默认开启）
├── env/                        # ALNS 环境
│   ├── environment.py          # MaxWTCDLMemeticEnv（GreedyCov 初始化 + SA + 后补调度）
│   └── operators.py            # 4 破坏 + 2 修复 + 2 后补算子（旋转+滑动）
├── scripts/
│   ├── train.py                # 训练入口（双后补可选开启）
│   ├── benchmark.py            # 完整基准测试（RL + Greedy + CP-SAT + Subarea）
│   ├── visualize.py            # 五面板方法对比可视化（支持跨规模）
│   ├── test_train.py           # 快速训练测试（不保存模型）
│   ├── test_post_opt_order.py  # 后补排序方向消融测试
│   └── test_pop1.py            # 种群大小消融测试
├── checkpoints/
│   └── m10_n50/                # 已训练模型（80 epochs, 默认配置）
├── data/wtcdl/                 # 300 个实例（6 种规模 / 2 种比例）
│   ├── baseline_cache.json     # 基线缓存（SHA256 校验，240 条）
│   └── visualization/          # 可视化输出（6 个规模目录）
└── docs/
    └── architecture_operators.md  # 模型架构 + 三类算子详解 + ALNS 流程
```

## 快速开始

### 依赖安装

```bash
pip install -r requirements.txt
```

### 推理

```bash
# 默认 12 步，双后补开启（旋转 + 滑动）
python model/inference.py --scale m10_n50 --ratio 1_5 --subset test

# 增加 ALNS 步数以获得更优解
python model/inference.py --scale m10_n50 --ratio 1_5 --subset test --max_steps 20

# 调整后补旋转比例（0.0=关闭，1.0=全部传感器）
python model/inference.py --scale m10_n50 --ratio 1_5 --subset test --post_optimize_fraction 0.3

# 禁用某个后补算子
python model/inference.py --scale m10_n50 --ratio 1_5 --subset test --no_post_optimize_2

# 跨规模推理（用 m10_n50 模型推理 m20_n100 数据）
python model/inference.py --scale m20_n100 --ratio 1_5 --subset test
```

### 训练

```bash
# 默认配置（12 ALNS 步，无后补，~162s/epoch）
python scripts/train.py --scales m10_n50 --ratios 1_5 --epochs 80

# 启用双后补（与推理侧一致，但 ~3800s/epoch，速度约 23x 慢）
python scripts/train.py --scales m10_n50 --ratios 1_5 --epochs 80 \
    --max_steps 20 --post_optimize --post_optimize_2 --save_suffix gcov_pos2

# 更多训练选项
python scripts/train.py --help
```

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--max_steps` | 12 | ALNS 迭代步数（训练时推荐 12，推理时可增至 20） |
| `--post_optimize` | False | 启用传感器旋转后补优化（显著降低训练速度） |
| `--post_optimize_2` | False | 启用链路滑动后补优化（进一步降低训练速度） |
| `--save_suffix` | "" | checkpoint 目录后缀，如 `gcov_pos2` → `checkpoints/m10_n50_gcov_pos2/` |
| `--epochs` | 80 | 训练轮数 |
| `--pop_size` | 4 | 种群大小 |
| `--batch_size` | 4 | PPO 批量图数量 |

### 基准测试

```bash
python scripts/benchmark.py \
    --scale m10_n50 --ratio 1_5 \
    --methods greedy cpsat rl \
    --checkpoint checkpoints/m10_n50/best_model.pth
```

### Python API

```python
from model import WTCDLEncoder, WTCDLSchedulerNet, PPOAgent, InferenceEngine

engine = InferenceEngine("checkpoints/m10_n50/best_model.pth")
results, summary = engine.run_batch(data_list)
```

### 训练 vs 推理默认配置

| 参数 | 训练默认 | 推理默认 |
|------|---------|---------|
| `max_steps` | 12 | 12（推荐 20） |
| `post_optimize`（旋转后补） | **False** | **True** |
| `post_optimize_2`（滑动后补） | **False** | **True** |
| `pop_size` | 4 | 4（1 确定 + 3 噪声 GreedyCov） |
| 算子选择 | 随机采样 `Categorical(prob)` | 贪心解码 `argmax(prob)` |

### 消融实验

**m10_n50 测试集（max_steps=12，双后补开启）：**

| 消融项 | 配置 A | 配置 B | A → B 位移 |
|--------|--------|--------|------------|
| 种群大小 | **Pop4 (134.9)** | Pop1 (131.4) | -3.5 (-2.6%) |
| 后补排序方向 | **低→高 (134.6)** | 高→低 (128.3) | -6.4 (-4.7%) |
| 后补算子 | **双后补 (134.1)** | 无后补 (123.5) | -10.6 (-7.9%) |

- Pop4 的噪声种群 + `crossover_blend` 交叉混合提供了有效多样性
- 后补算子按私有贡献"低→高"优先处理的贪心策略通过 10/10 实例验证

## ALNS 算子

### 种群初始化（GreedyCov 注入）

训练和推理时，种群初始化采用 GreedyCov 策略：
- **1 个确定性 GreedyCov**：每次迭代选最大边际增益的传感器-位置对
- **3 个噪声 GreedyCov**：从前 3 候选增益中随机选择，引入多样性

GreedyCov 的暖启动（平均 121.6）远超旧有贪心注入（63.4），为 ALNS 搜索提供了接近 CP-SAT 的高质量起点。

### 破坏算子（4 个）

| 算子 | 功能 |
|------|------|
| `random_displace` | 随机选取 k = max(1, m//5) 个传感器，施加随机偏移 Δ ∈ [-b/4, b/4] |
| `worst_sensor_drop` | 丢弃私有贡献最小的 k 个传感器，移回初始位置 |
| `crossover_blend` | 以随机权重 λ ∈ [0.3, 0.7] 对当前解与精英解进行线性插值 |
| `cluster_perturb` | 按 x 坐标分桶聚类，随机选一个桶施加高斯噪声（σ = b/8） |

### 修复算子（2 个）

| 算子 | 功能 |
|------|------|
| `greedy_weighted_repair` | 随机顺序遍历传感器，将每个传感器移动到能覆盖最多未覆盖目标权重的合法位置 |
| `hub_target_repair` | 识别权重前 3 的枢纽目标，分配最近传感器覆盖，剩余传感器用贪心修复 |

### 推理侧后补算子（2 个）

| 算子 | 功能 |
|------|------|
| `rotate_sensor_optimize` | 按私有贡献升序排列传感器，取贡献最低的 `post_optimize_fraction` 比例（默认 0.5），依次对每个传感器保持移动距离不变，在圆周上采样 36 个角度搜索最佳方位 |
| `slide_sensor_optimize` | 沿传感器初始位置→当前位置的链路方向双向滑动搜索（采样 41 个点），寻找使全局权重最大化的位置。通过 `--post_optimize_2` 启用 |

### 基线算法

| 基线 | 功能 |
|------|------|
| Greedy（权重优先） | 目标中心贪心，每个目标独占一个最近传感器 |
| **GreedyCov（边际增益贪心）** | 传感器中心贪心，迭代选择边际权重增益最大的传感器-位置对，有 (1-1/e) 近似保证 |

## 数据集

| 比例 | 规模 | 训练/测试 |
|------|------|----------|
| 1:5 | m10_n50, m20_n100, m30_n150 | 各 40/10 |
| 1:10 | m10_n100, m20_n200, m30_n300 | 各 40/10 |
| **合计** | **6 种规模** | **300 个实例** |

## 关键参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| pop_size | 4 | 种群大小 |
| batch_size | 4 | PPO 批量图数量 |
| max_steps (训练) | 12 | ALNS 迭代步数（训练时推荐 12 以保持速度，推理时可用 `--max_steps 20`） |
| max_steps (推理) | 12 | 推理时可增至 20 以获得更优解 |
| GAT 注意力头数 | 4 | |
| GNN 层数 | 3 | |
| 隐藏层维度 | 128 | |
| 学习率 | 3e-4 | |
| post_optimize_fraction | 0.5 | 后补算子覆盖的传感器比例 |
| post_optimize (训练) | **False** | 训练时关闭后补以保持速度（可手动 `--post_optimize` 开启） |
| post_optimize_2 (训练) | **False** | 训练时关闭滑动后补（可手动 `--post_optimize_2` 开启） |
| post_optimize_2 (推理) | False | 推理时默认仅启用旋转后补，加 `--post_optimize_2` 启用滑动后补 |
