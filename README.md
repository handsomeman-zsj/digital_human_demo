新提出来的一个微调损失函数脚本，我把它命名为基于 Loss 状态感知的非对称双向梯度调节算法，简称LSA-BiGR

> 基于 Epoch 平均 Loss 状态的三阶段、逐样本非对称双向梯度调节插件（PyTorch）。

该插件在训练早期自动进入 **Stage 2**，根据上一 Epoch 的平均原始 BCE Loss 生成动态阈值，
对同一个 Batch 内的样本分别施加两种不同方向的梯度调节：

- **低 Loss 样本**：逐样本**梯度反转**，抑制“过于容易”的样本继续被过度优化；
- **高 Loss 样本**：保持正常优化方向，并以指数饱和的方式增强其权重。

训练稳定后自动进入 **Stage 3**，关闭插件，恢复标准 BCE。

---

## 目录

- [核心思想](#核心思想)
- [数学定义](#数学定义)
- [三阶段状态机](#三阶段状态机)
- [安装](#安装)
- [快速开始](#快速开始)
- [配置参数](#配置参数)
- [诊断指标](#诊断指标)
- [断点续训](#断点续训)
- [与旧版本的差异](#与旧版本的差异)
- [注意事项](#注意事项)
- [License](#license)

---

## 核心思想

传统 BCE 训练中，Batch 内的所有样本以相同的损失函数被优化。
当训练进入后期、多数样本 Loss 已经很低时，继续对“容易样本”施加强梯度容易导致：

- 易样本过度优化、过拟合；
- 难样本被平均梯度稀释，学习信号不足。

本插件通过一个**逐样本、双向、非对称**的代理 Loss 来缓解这一问题：

| 样本类型 | 权重方向 | 梯度方向 | 目的 |
|---------|---------|---------|------|
| 低 Loss（`L_i < T_e`） | 线性、随差距增长 | **反转**（增大 `L_i`） | 抑制易样本被过度优化 |
| 高 Loss（`L_i > T_e`） | 指数饱和、上限 2 | 正常（减小 `L_i`） | 增强难样本学习信号 |

阈值 `T_e` 由上一 Epoch 的平均原始 BCE 动态给出，无需人工设定。

---

## 数学定义

### 动态阈值

每个 Epoch 结束时，插件统计该 Epoch **所有样本的原始 BCE 均值**，并按

```math
T_e = \frac{\overline{L}_{e-1}}{2}
```

生成下一 Epoch 使用的阈值。

> 注意：统计的始终是**原始 BCE**，不是加权后的代理 Loss。

### 低 Loss 分支（`L_i < T_e`）

权重：

```math
w_{\mathrm{low}} = \frac{T_e - L_i}{T_e}
```

代理 Loss：

```math
\mathcal{L}_{\mathrm{low}} = w_{\mathrm{low}} \cdot (T_e - L_i)
```

梯度：

```math
\nabla_\theta \mathcal{L}_{\mathrm{low}} = -\,w_{\mathrm{low}} \cdot \nabla_\theta L_i
```

即：**逐样本梯度反转**，离阈值越远、反转强度越大，且**不做权重裁剪**。

### 高 Loss 分支（`L_i > T_e`）

令

```math
x = \frac{L_i - T_e}{T_e}
```

权重：

```math
w_{\mathrm{high}} = 2 \left(1 - e^{-k x}\right)
```

代理 Loss：

```math
\mathcal{L}_{\mathrm{high}} = w_{\mathrm{high}} \cdot L_i
```

梯度方向保持正常（减小 `L_i`），权重随差距指数增长并渐近于 2，**不做权重裁剪**。

### 梯度裁剪

**完全关闭**。插件不提供 `clip_gradients()` 接口，也不做任何权重 clamp。

---

## 三阶段状态机

| 阶段 | 名称 | 行为 | 进入条件 |
|------|------|------|----------|
| Stage 1 | 正常训练 | 标准 BCE，同时监测 Epoch 均值 | 初始状态 |
| Stage 2 | 双向调节 | 逐样本代理 Loss（见上） | `mean_loss <= l_on` 且变化 `<= delta_on`，连续 `k_on` 个 Epoch |
| Stage 3 | 关闭插件 | 恢复标准 BCE | `mean_loss <= l_off` 且 `variance <= v_off`，连续 `k_off` 个 Epoch |

状态机、阈值与连续计数都会随 `state_dict` 保存，支持断点续训。

---

## 安装

仅依赖 PyTorch：

```bash
pip install torch
```

将插件文件放到项目中：

```text
your_project/
├── loss_function_plugin.py   # 本插件
└── train.py
```

---

## 快速开始

### 1. 创建插件

```python
from loss_function_plugin import LossStateBidirectionalPlugin

plugin = LossStateBidirectionalPlugin(
    l_on=0.20,
    delta_on=0.005,
    k_on=2,
    l_off=0.05,
    v_off=0.002,
    k_off=2,
    k=5.0,
).to(device)
```

### 2. 训练循环

```python
for data, target in train_loader:
    data, target = data.to(device), target.to(device)
    optimizer.zero_grad()

    logits = model(data)          # 二分类 logits，形状 [B]
    loss = plugin(logits, target) # 返回标量代理 Loss

    loss.backward()
    optimizer.step()              # 不要调用任何梯度裁剪
```

### 3. Epoch 结束

```python
epoch_stats = plugin.end_epoch()
```

`end_epoch()` 返回的统计字段：

| 字段 | 说明 |
|------|------|
| `epoch` | Epoch 序号 |
| `stage_used_during_epoch` | 本 Epoch 实际使用的阶段 |
| `stage_for_next_epoch` | 下一 Epoch 使用的阶段 |
| `transition` | 本 Epoch 发生的阶段切换（或 `None`） |
| `raw_bce_mean` | 本 Epoch 原始 BCE 均值 |
| `raw_bce_variance` | 本 Epoch 原始 BCE 总体方差 |
| `next_epoch_threshold` | 下一 Epoch 使用的阈值 `T_e` |
| `on_streak` / `off_streak` | 连续满足触发/退出条件的计数 |
| `sample_count` / `batch_count` | 本 Epoch 的样本数和 Batch 数 |

### 4. 输入形状要求

- `logits` 与 `targets` 形状一致，或元素数相同（内部会 `reshape_as`）；
- 支持 `[B]`、`[B, 1]`、`[B, C]` 等，按样本维度取平均得到逐样本 Loss；
- 空 Batch 会抛出异常；
- 二分类场景下，通常将模型输出转换为 `[B]` 标量 logit（如 `output[:, 1] - output[:, 0]`）。

---

## 配置参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `l_on` | `float` | 必填 | Stage 1 → Stage 2 的 Loss 均值触发阈值 |
| `delta_on` | `float` | 必填 | Stage 1 中要求 Epoch 均值变化量上限（稳定性判断） |
| `k_on` | `int` | `1` | 连续满足触发条件的 Epoch 数 |
| `l_off` | `float` | 必填 | Stage 2 → Stage 3 的 Loss 均值退出阈值 |
| `v_off` | `float` | 必填 | Stage 2 → Stage 3 的方差退出阈值 |
| `k_off` | `int` | `1` | 连续满足退出条件的 Epoch 数 |
| `k` | `float` | `5.0` | 高 Loss 分支指数增长速率，必须 `> 0` |
| `pos_weight` | `Tensor` | `None` | 可选，透传给 `binary_cross_entropy_with_logits` |
| `eps` | `float` | `1e-12` | 阈值下界，防止除零 |

### YAML 配置示例

```yaml
plugin:
  l_on: 0.05
  delta_on: 0.001
  k_on: 3
  l_off: 0.01
  v_off: 0.001
  k_off: 3
  k: 5.0
```

> 以上数值仅示范格式，`l_on` / `l_off` 等触发参数请根据实际实验设定，不建议直接照搬。

---

## 诊断指标

Stage 2 中每个 Batch 会更新以下只读属性，可用于日志或 TensorBoard：

| 属性 | 说明 |
|------|------|
| `last_weight_min` | 当前 Batch 权重最小值 |
| `last_weight_max` | 当前 Batch 权重最大值 |
| `last_weight_mean` | 当前 Batch 权重均值 |
| `last_low_ratio` | 低 Loss 样本占比 |
| `last_high_ratio` | 高 Loss 样本占比 |

Stage 1 / Stage 3 中这些字段会被重置为 `None`。

---

## 断点续训

插件通过 `get_extra_state()` / `set_extra_state()` 将以下状态写入 `state_dict`：

- `stage`
- `epoch_index`
- `previous_epoch_mean`
- `threshold`
- `on_streak`
- `off_streak`

保存与加载示例：

```python
torch.save({
    "model": model.state_dict(),
    "plugin": plugin.state_dict(),
    "optimizer": optimizer.state_dict(),
}, "ckpt.pth")

ckpt = torch.load("ckpt.pth", map_location=device)
model.load_state_dict(ckpt["model"])
plugin.load_state_dict(ckpt["plugin"])
optimizer.load_state_dict(ckpt["optimizer"])
```

---

## 与旧版本的差异

| 项目 | 旧版 | 新版 |
|------|------|------|
| 低 Loss 权重 | `exp(T - L_i) - 1`，并封顶 `c_low` | `(T_e - L_i) / T_e`，无裁剪 |
| 高 Loss 权重 | `2·sigmoid(kx) - 1 + x`，并封顶 `c_high` | `2(1 - e^{-k x})`，无裁剪 |
| 动态阈值 | `mean_loss²` | `mean_loss / 2` |
| 权重裁剪 | 有 | **已删除** |
| 梯度裁剪 | `clip_gradients(model)` | **已删除** |
| 构造参数 | `c_low` / `c_high` / `max_grad_norm` | **不再接受** |
| `k` 约束 | `k >= 0` | `k > 0` |

> 新版高 Loss 分支中的 `k` 与旧版 Sigmoid 中的 `k` **含义不同**（指数饱和 vs Sigmoid 斜率），
> 迁移时建议重新做 `k` 的参数敏感性实验，初始值可从 `k = 5.0` 起步。

---

## 注意事项

- **仅支持二分类** BCE 场景；多分类请先聚合为二分类 logit 或改用其他方案。
- `end_epoch()` **每个 Epoch 必须且只能调用一次**；未调用会导致状态机与阈值不更新。
- 不要手动设置 `plugin.stage = "stage2"`，Stage 2 依赖 `threshold`，缺失会抛 `RuntimeError`。
- 插件统计的始终是**原始 BCE**，与当前阶段返回的代理 Loss 数值不同，日志记录时请注意区分。
- 使用 `num_classes=2` 时，推荐将输出转换为 `[B]` 标量 logit；`num_classes=1` 时需另行处理 `output[:, 1]` 越界问题。
- 权重是 `detach()` 后的梯度系数，不参与反向传播。

---

## License

MIT License（示例，请按实际需要替换）。
