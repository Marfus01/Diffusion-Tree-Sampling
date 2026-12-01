# Diffusion-Tree-Sampling fork

研究项目的文档与状态见外层仓库的 `文档索引.md`（本仓库在其 `experiments/DTS baseline/code/` 下）；代码分层见 `experiments/DTS baseline/代码分层.md`。

## 实现依据

- `src/`、`scripts/`、`eval/`（project 层，阶段 A）：`experiments/DTS baseline/DTS_复现路线.md` 的统一 NFE 规则、仓库与论文的口径差异、阶段 1 的代码修改清单。
- `experimental/2026-11/d1-soft-value/`（方向1 阶段 1）：估计量按 `proposals/方向1_历史样本的 soft value 估计/00 大纲.md` 第 4–7 节，推导与一维核算按同目录 `02 理想权重的近似与 x 层梯度估计量.md`；指标与诊断按 `experiments/方向1/实验设定.md` §5.1、§5.3；实验块按 `experiments/方向1/refine-logs/EXPERIMENT_PLAN.md`。
