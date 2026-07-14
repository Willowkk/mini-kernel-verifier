# 简历可用版本（2026-07-13 验收快照）

## 项目描述

**GPU 算子自动验证与性能回归平台｜个人项目　2026.07–至今**

Python / C++17 / CUDA C++ / PyTorch Custom Operator / CMake / Nsight Compute

- 面向 CUDA 候选算子构建自动化 Verifier，设计 YAML Task Card 驱动的“编译—动态加载—
  运行—正确性验证—性能评测—结果归档”流水线，支持 Vector Add、Fused Bias+ReLU、
  RMSNorm 3 类算子及 4 个独立候选实现。

- 建立基于 PyTorch Reference 的数值与合法性测试，覆盖 FP32/FP16、随机与边界 Shape、
  非对齐尺寸、空/非连续 Tensor 和非法输入；完成核心矩阵 36/36、全量契约 63/63，记录
  最大绝对/相对误差，并通过 `torch.library.opcheck` 与 CPU FP64 `gradcheck` 验证
  Dispatcher、FakeTensor/AOT 与 Autograd 兼容性。

- 实现可复现的 CUDA Event Benchmark 与性能回归机制，通过 Warm-up、5×100 样本统计
  P50/P95 延迟、吞吐和相对 PyTorch Reference Speedup；设计 append-only Attempt、Artifact
  Index、环境分榜 Leaderboard 和显式 Baseline promotion，以 5% P50 双批确认阈值检测回退。

- 使用 Nsight Compute 定位 RMSNorm naive Kernel 的小网格欠利用与访存依赖瓶颈，将线程
  布局由“每行 1 线程”优化为“每行 1 个 256-thread block + shared-memory reduction”；在
  `[1024,4096]` FP16 下将 CUDA Event P50 由 1956.096 μs 降至 18.016 μs，实现
  108.58× 加速，并将 achieved occupancy 从 16.66% 提升至 89.44%、DRAM bandwidth 从
  4.11 GB/s 提升至 186.73 GB/s。

## 可核验指标

| 指标 | 验收值 |
| --- | --- |
| 算子 / 候选数量 | 3 类 / 4 个 CUDA 候选 |
| 测试用例 | 核心 shape × dtype 36 组；含边界/非法契约 63 组 |
| 正确性通过率 | core 36/36；全量 63/63 |
| Vector Add 主 case | P50/P95 7.744/58.608 μs；相对 Reference 0.48× |
| Fused Bias+ReLU 主 case | P50/P95 28.224/34.147 μs；相对 Reference 1.16× |
| RMSNorm v1 主 case | P50/P95 20.000/32.160 μs；相对 Reference 8.22× |
| RMSNorm 同输入 A/B | 1956.096 → 18.016 μs；108.58×；下降 99.08% |
| 性能回归规则 | P50 超过 5% 触发独立确认批；P95 超过 10% 告警 |
| 硬件与软件 | RTX 5070 Ti Laptop / PyTorch 2.11.0+cu128 / CUDA Toolkit 12.9 |

## 证据口径

- 简历延迟和 `108.58×` 使用同进程、同输入、交替顺序的 CUDA Event A/B Comparison，
  两边各保存 500 个样本并在计时前重新通过 24/24 correctness/contract gate。
- Nsight Compute 负责解释瓶颈，不替代 CUDA Event 延迟；多 section replay 中记录的 Kernel
  duration 不用于简历性能数字。
- Profile 报告、源码、`.so`、build key、Task Card 和环境均由 SHA-256 绑定；结构化摘要见
  [`rmsnorm_profile_comparison.json`](evidence/rmsnorm_profile_comparison.json)，完整分析见
  [`rmsnorm_optimization.md`](rmsnorm_optimization.md)。
- Vector Add 相对 PyTorch Reference 为 `0.48×`，仓库如实保留；不要把三个算子都描述成
  “快于 PyTorch”。
