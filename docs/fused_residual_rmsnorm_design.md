# Fused Residual RMSNorm 设计文档

## 1. 算子契约（Operator Contract）

Operator 名称：

```text
mini_kv::fused_residual_rmsnorm
```

Schema：

```text
fused_residual_rmsnorm(
    Tensor x,
    Tensor residual,
    Tensor weight,
    float eps
) -> Tensor
```

数学定义：

$$
u = x + residual
$$

$$
y = \frac{u}{\sqrt{\operatorname{mean}(u^2) + \epsilon}} \cdot weight
$$

归一化沿最后一维（last dimension）进行。

## 2. 输入约束（Input Constraints）

- `x` 形状：`[rows, hidden_size]`
- `residual` 形状：与 `x` 相同
- `weight` 形状：`[hidden_size]`
- 支持的 dtype：FP16 与 FP32
- 所有 tensor 必须具有相同的 dtype 与 device
- 所有 tensor 必须是 contiguous 的
- `eps` 必须为有限值且大于零
- `rows` 允许为零
- `hidden_size` 必须大于零

## 3. 数值策略（Numerical Policy）

- RMS reduction 使用 FP32 accumulation（FP32 累加）
- 输出 dtype 与 `x.dtype` 一致
- 该算子是 functional 的（纯函数）
- 输入不得被修改

## 4. 实现（Implementations）

### PyTorch Reference

```python
u = x.float() + residual.float()
inv_rms = torch.rsqrt(
    u.square().mean(dim=-1, keepdim=True) + eps
)
output = (u * inv_rms * weight.float()).to(x.dtype)
```

### v0_naive_cuda

- 一个 CUDA thread 处理一整行（one complete row）
- 该 thread 串行执行 RMS reduction
- 作为刻意保持简单的 baseline

### v1_optimized_cuda

- 一个 CUDA block 处理一行
- 多个 thread 协作计算 RMS reduction
- FP32 accumulation
- warp / shared-memory reduction
- 避免在 global memory 中物化（materialize）`x + residual`

### v2_triton

- 一个 Triton program 处理一行
- masked loads 支持非 2 的幂（non-power-of-two）的 hidden size
- reduction 与 normalization 保持在同一个 fused kernel 内

## 5. 正确性用例（Correctness Cases）

核心形状（Core shapes）：

```text
[1, 31]
[1, 32]
[1, 33]
[4, 127]
[4, 128]
[4, 129]
```

每个核心形状都分别使用 FP16 与 FP32 进行测试。

边缘用例（Edge cases）：

- 零行（zero rows）
- 零输入（zero input）
- 极小值（tiny values）
- 极大值（large values）
- 非 contiguous 输入（noncontiguous input）
- residual 形状不匹配（shape mismatch）
- weight 长度不匹配（length mismatch）
- weight 秩不匹配（rank mismatch）
- dtype 不匹配（dtype mismatch）
- 零 hidden 维度（zero hidden dimension）
- eps 为零、负数以及 NaN

## 6. 基准测试用例（Benchmark Cases）

```text
[256, 1024]  FP16
[256, 1024]  FP32
[1024, 4096] FP16
[1024, 4096] FP32
```

主要用例（Primary case）：

```text
[1024, 4096] FP16
```

上报指标（Reported metrics）：

- Candidate P50
- Candidate P95
- PyTorch Reference P50
- speedup（加速比）
- robust CV（稳健变异系数）
- achieved occupancy（实际占用率）
- DRAM throughput（DRAM 吞吐）

## 7. 性能假设（Performance Hypothesis）

未融合（unfused）的 PyTorch 路径必须产生中间张量：

```text
u = x + residual
```

融合实现应当避免将该中间张量写入 / 读出 global memory，并应减少 kernel-launch 开销。

optimized CUDA 实现预期将优于 naive CUDA 实现，其性能提升主要来自行级并行度（row-level parallelism）的增加以及 parallel reduction（并行归约）。

---

> RMSNorm 的数学定义与 PyTorch 官方接口一致。