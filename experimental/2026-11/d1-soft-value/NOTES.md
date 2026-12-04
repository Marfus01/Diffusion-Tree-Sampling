# 方向1 阶段 1 的估计量实现

运行结果在研究文档仓库 `experiments/方向1/results/`：块 1 在 `S1-B1/<run_id>/`，块 2–7 在 `S1-run/<run_id>/`（`l2/analysis/`、`l3/analysis1/`、`gate_l3.json`、`classes_*.json`、各 `eval_c*.pt` 的逐轨迹标量）；远程原件在 n46 `~/run/dts/experiments/d1/`。块 1 的设定见 `block1.py` 文首，块 2–7 的规模与门槛见 `plan.py`，统计设计见 `analyze.py` 文首。

## 用 FK-SMC 构造 tilt 池（20261204-smcpool，commit `3bb7259`）

- `smc_pool.py`：以 $\pi^*_0$ 为目标的 FK-SMC，$K=N$ 个粒子、同一 $N$ 子集上的 A–b。代码步 $i\le39$（timestep $>200$）twist 为 $\log\widehat M^A$（`estimate_core` 的 `log_m_lidar`，精确比值），proposal 漂移 $s\nabla\log\widehat M^A$；其后 twist 为 $\lambda r(\hat x^c_{0|t})$，漂移为其梯度（系数 1）；末步 $\sigma=0$，终点 twist 沿用 $x_1$ 处的值（$G_0\equiv1$）。增量 $\log f_{\rm new}-\log f+\log p/q$，$\log p/q=-\langle x'-\mu,\Delta\rangle/\sigma^2+\lVert\Delta\rVert^2/(2\sigma^2)$，ESS $<K/2$ 时 systematic 重采样（独立 CPU generator），状态 1–48 之外不重采样。噪声按 `generate.py` 的批次顺序预抽（seed $401+r$、shard $N$），`--kind ctl` 关闭重采样即无 SMC 对照，`--no-tail` 去掉 Tweedie 漂移后与旧池逐位相同。池文件含 `z`、`logp`、`log_w`（终点对数权重）与 `diag`（逐步 ESS、$\log\hat c$、增量方差、$\sigma^2\lVert g\rVert^2$、切换诊断、祖先编号、路径核对）。$N=10^4$ 每个池约 3 分钟，24 个单元（类、$r$、$s_{\rm build}$、smc/ctl）分 8 个数组任务共 1.76 卡时。
- 原子质量：`downstream.py --tilt-mass smc` 读取 `log_w`，`kappa_mix` 的两套 B–c 权重乘 $m_i$（`estimators.kappa_mix(..., log_mass_tilt)`），`bar_mixture` 用合并池质量 $1/(2N)$、$m_i/2$ 进入权重与不动点（`estimators.union_log_mass`、`bar_log_z_mass`）；`concatenated` 始终等权。修正 $\kappa=0.75$ (b) 用 `--eta-key ..._w`（带质量的幂族拟合）加 `--tilt-mass smc`。
- 核对：`smcpool_check.py path` 在存储轨迹的对照（类 1、$N=50$、$s=1$）上用完整 Gaussian 密度重算路径权重，无 Tweedie 漂移时相差 5.4e-7，含时 2.1e-3；`smcpool_check.py mass`（登录节点）质量取 $1/N$ 时 B–c、$\kappa=0.75$、BAR 与等权路径在 float64 下 ≤1e-11，float32 下 $N=10^3$ ≤1.7e-6（$N=50$ 的 B–c 梯度本身约 1e-4，float32 相对差到 2e-2），拆分原子不变，加权拟合 $\eta=1$ 的 $\log Z$ 与带质量 BAR 相差 ≤2.1e-7；72 个池的 telescoping ≤4.5e-13。`smc_toy.py`（登录节点单线程约 70 分钟）：4 维 Gaussian 链上 SMC 加权终点的均值误差随 $K=10^2,10^3,10^4$ 为 0.171、0.070、0.014（$s=1$）与 0.209、0.103、0.045（$s=4$），等权对照在 $s=4$ 停在 0.40–0.47。
- `smcpool_fit.py`（登录节点）：每池的不加权幂族拟合 (a) 与带质量拟合 (b)、等权与带质量的 BAR $\log\widehat Z$、SMC 诊断，写 `fit/eta_fit.json`、`fit/pool_diag.json`；`smcpool_pooleval.py`：带质量的池级 FID→π*、log p 偏差、留出准确率与近重复（float32、无 TF32）。`e2e_smcpool_plan.py` 的 sample 阶段在同一任务内采样并 eval，1188 次采样 8 个任务共 19.5 卡时；`D1_EXTRA` 补点 70 组 × 3 次 3.8 卡时；`e2e_smcpool_analyze.py` 汇总。
- 结果：SMC 池 log p 偏差 −0.21 至 +0.16、BAR $\log\widehat Z$ 偏差 ≤0.28，但 $t=40$ 的祖先家族有效数 1.6–33，$s_A^*$ 的 A 段权重方差为一阶预测的 18–680 倍；下游各配置在 SMC 池上普遍劣于旧池、新池与对照，BAR 仍不优于拼接池，B–c 对 A–b 的差距在类 1 为 +55 至 +90。
- 结果汇报：研究文档仓库 `experiments/方向1/阶段1_端到端采样.md`「用 FK-SMC 构造 tilt 池」与 `results/S1-smcpool/20261204-smcpool/analysis/summary.md`。

## 幂族来源修正的零 GPU 诊断（20261203-diag，commit `3719a6d`）

- `diag_source.py ess`：两类 × 新旧池 × $N\in\{50,10^3,10^4\}$ × 3 次建池，tilt 池上 $R^{-\hat\eta}$ 的 ESS，留出轨迹测试半前 512 条（第 16–36 步）与 `base_s201_shard4` 前向加噪查询（第 9、19、39 步）上 $K$、$KR^{-\hat\eta}$、$KR^{1-\hat\eta}$ 的 ESS 中位数与两套权重最大权重同一原子的比例，A–b 的 $K$、$KR$ 作对照。
- `diag_source.py residual`：$N=10^4$，2000 个 tilt 终点冻结幂族，其余分为 $Q_A,Q_B$（各 4000），独立参考 $P_A,P_B$ 为 `base_s201` shard 0–1、2–3，shard 4 按 $R^{\hat\eta}$ 加权分位点定 8、16 箱；混池（$\alpha=1/2$）与 B 项两种变体的 $\Delta_j=G(\nu(Q_j))-G(\nu(Q_j^R))$，第 16、19 步，另有 base 池按 $R^{\hat\eta}$ 加权的 null 对照。`diag_summary.py` 出表，ESS 门槛只计进入 $\Delta$ 的测度。
- n46 登录节点的 `killtask` 守护进程约 2 分钟后 SIGTERM 多线程 python 进程；本批用 `--threads 1` 与 `OMP_NUM_THREADS=1`，(a) 5 分钟，(b) 18 分钟，峰值 RSS 3.9 GB。
- 结果：来源权重 ESS 为池大小的 13.5%–90%（$N\ge10^3$）；查询核在第 22 步起 ESS ≤8，第 30 步起约 1，$KR^{-\hat\eta}$ 相对 $K$ 的 ESS 损失只在第 19 步及以前明显，且集中在类 1 新池。残差诊断 16 组都不过继续条件（$S/N_{\rm split}$ 最高 1.78）；类 1 新池两半 $\Delta$ 的 cos 为 0.49–0.52（第 16 步）、0.21–0.26（第 19 步），null 不超过 0.03。
- 结果汇报：研究文档仓库 `experiments/方向1/results/S1-diag/20261203-diag/summary.md`。

## 按混合族 (η̂, Ẑ) 修正 B–c 后的常数 κ 加权平均（20261203-bcmix，commit `19e727e`）

- `estimators.kappa_mix(..., eta, family='mixture', log_z)`：$\widehat g_{\rm B}$ 把 tilt 池当作来自 $q_1=(1-\eta)p_{\theta,0}+\eta\pi^*_0$，两套权重为 $K/d$ 与 $KR/d$，$d=1-\eta+\eta R/Z$；$d$ 是 $R$ 的仿射函数，$0<\eta<1$ 时 $Z$ 不消去，取 20261203-etafit 的联合 MLE $\widehat\zeta$，$\log d$ 用 `mixture_log_prior(log_r, 0, eta, log_z)`（logaddexp）计算。$\eta=1$ 时 $Z$ 消去，直接用 $-\log R$，与 B–c 逐位相同；$\eta=0$ 不加先验。`downstream.py --eta-family mixture` 读取 `mix` 的 $(\eta,\log Z)$，`--force-log-z bar` 取 base 子集与 tilt 池上的 BAR $\log\widehat Z$。
- 核对：`kappa_check.py --eta-family mixture --eta-fit --eta-key` 在 c1 r0 旧池 $N=50$、新池 $N=10^4$，c3 r1 旧池 $N=50$、r0 新池 $N=10^3$ 上，$\eta=1$（BAR $\widehat Z$）与 B–c、$\eta=0$ 与 tilt 池 `pool_gradient`、$\eta=0$ 的 $\kappa=0.75$ 与 $0.75\,g_A+0.25\,g_{\rm tilt}$ 都逐位相同，拟合值处对 float64 显式权重与线性组合最大相对差 5.7e-6（幂族同时复核，≤4.9e-6）。调试作业中两族强制 $\eta=0$、$\kappa=0.75$ 的样本逐像素相同（类 1，旧池，$N=50$，$s=4$，r0），单个 2560 样本的采样 45 s。
- `e2e_bcmix_plan.py` 调用 `e2e_bceta_plan.main('mixture')`，网格、seed、eval 与幂族相同，文件 tag 以 `_me_old` / `_me_tb` 结尾。上端点 16 组（与幂族相同）经 `D1_EXTRA` 补一格后最优 $s$ 都在网格内部。`e2e_bcmix_analyze.py` 汇总时把幂族修正（S1-bceta）、两族合并池（S1-etafit）一起列出。
- 各自最优 $s$ 下（FID→π*，逐次建池差的均值）：修正 $\kappa=0.75$（混合族）减原 $\kappa=0.75$ 在类 1 为 −10.2、−3.0、−2.2（旧池）与 −5.3、−2.0、−0.2（新池），类 3 为 −0.5 至 −0.7；减同一组参数的合并池混合族在类 1 为 −10.9、−2.5、−1.0 与 −6.4、−6.7、−4.1，类 3 为 −0.7 至 +0.6；减幂族修正 $\kappa=0.75$ 的 12 组均值在 −0.2 至 +0.3。修正 B–c（混合族）减原 B–c 在类 1 新池 $N\ge10^3$ 为 +4.0、+10.4（幂族 +2.7、+5.2），其余 10 组为负。
- 结果汇报：研究文档仓库 `experiments/方向1/阶段1_端到端采样.md`「按估出的 η 修正 B–c 后的加权平均」与 `results/S1-bcmix/20261203-bcmix/analysis/summary.md`。

## 按幂族 η̂ 修正 B–c 后的常数 κ 加权平均（20261203-bceta，commit `f3227fa`）

- `estimators.kappa_mix(..., eta)`：$\widehat g_{\rm B}$ 把 tilt 池当作来自 $q_1\propto p_{\theta,0}R^\eta$，两套权重为 $K R^{-\eta}$ 与 $K R^{1-\eta}$，$\eta=1$ 即 B–c，$\eta=0$ 即 tilt 池上的 `pool_gradient`。`downstream.py --config kappa_mix --eta-fit --eta-key` 读取 20261203-etafit 的幂族 $\widehat\eta$（`--force-eta` 覆盖）。`kappa_check.py --eta`：$\eta=1$、$\eta=0$ 两端与 B–c、tilt 池 `pool_gradient` 逐位相同，$\widehat\eta$ 处对显式权重与 $\kappa=0.75$ 的线性组合最大相对差 ≤2.3e-5；强制 $\eta=1$、$\kappa=0.75$ 的样本与 20261203-kappa 的同设置样本逐像素相同（类 1，$N=50$，$s=4$，r0）。
- `e2e_bceta_plan.py`：$\kappa\in\{0,0.75\}$ × 旧池与新池 × $N\in\{50,10^3,10^4\}$ × 3 次建池 × 两类，$s$ 在类 1 取 {2, 4, 8}、类 3 取 {1, 2, 4}，文件 tag 以 `_pe_old` / `_pe_tb` 结尾。上端点 16 组经 `D1_EXTRA` 补一格（类 1 $s=12.5$，类 3 $s=8$）；类 1 $\kappa=0$、新池、$N=10^4$ 的最优仍在 $s=12.5$，卡时用尽未再补。`D1_EXTRA` 含逗号，须在环境中 export 后用 `--export=ALL` 提交，写进 `--export=` 的列表会在第一个逗号处截断。
- 各自最优 $s$ 下（FID→π*，逐次建池差的均值）：修正 $\kappa=0.75$ 减原 $\kappa=0.75$ 在类 1 为 −10.2、−3.3、−2.3（旧池）与 −5.7、−1.8、−0.1（新池），类 3 为 −0.4 至 −0.8；减同一 $\widehat\eta$ 的合并池幂族在类 1 为 −10.0、−2.5、−1.0（旧池）与 −6.3、−7.0、−4.4（新池），类 3 为 −0.7 至 +0.6。类 1 上修正 $\kappa=0.75$ 在 6 组都最低（$N=50$ 旧池 33.8，其余配置不低于 43.8）。修正 B–c 减原 B–c 在类 1 旧池与 $N=50$ 新池为 −9.0 至 −14.5，类 1 新池 $N\ge10^3$ 为 +2.7、+5.2，类 3 为 −2.6 至 −5.8。
- 结果汇报：研究文档仓库 `experiments/方向1/阶段1_端到端采样.md`「按估出的 η 修正 B–c 后的加权平均」与 `results/S1-bceta/20261203-bceta/analysis/summary.md`（`e2e_bceta_analyze.py`）。

## 由两池数据估计 tilt 池来源的参数族（20261203-etafit，commit `67eb1e0`）

- `eta_fit.py`：合并池（$N$ 个 base 子集样本与 $N$ 个 tilt 样本）上的 logistic 似然 $\mathrm{logit}\,P(y=1\mid z)=\log d(z)+\log\frac{1-\alpha}{\alpha}$ 估计 tilt 池来源 $q_1=p_{\theta,0}d$。混合族 $d=1-\eta+\eta R/Z$ 用 profile likelihood（201 点 $\eta$ 网格、有界 Brent 求 $\widehat\zeta(\eta)$、相邻两点间 Brent 加密），幂族 $d\propto R^\eta$ 用 Newton 法。36 个池（类 1、3，$N\in\{50,10^3,10^4\}$，3 次建池，旧池与 tilt-best 新池）在登录节点约 6 分钟。核对：混合族 $\eta=1$ 的 $\widehat\zeta$ 与 `bar_log_z` 相差 ≤1.1e-7，先验在 $\eta=1$ 与 BAR 逐位相同，两族在 $\eta=0$ 返回零向量。
- `downstream.py --config bar_mix_eta / bar_pow_eta`：权重中的密度比换成 `estimators.mixture_log_prior` / `power_log_prior`，参数由 `--eta-fit` 按 `--eta-key` 读取；`--force-eta 1 --force-log-z bar` 与 `--force-eta 0` 的样本与 20261202-scale 的 BAR、拼接池（类 1，$N=50$，$s=4$，r0）逐像素相同。`e2e_etafit_plan.py` 的网格为两族 × 两池 × 3 个 $N$ × 3 次建池 × 两类，$s$ 在类 1 取 {2, 4, 8}、类 3 取 {1, 2, 4}，端点 10 组经 `D1_EXTRA` 补一格后最优 $s$ 都在网格内部。
- 拟合：$\widehat\eta$ 混合族 0.14–0.77、幂族 0.06–0.38，新池都大于旧池；幂族似然在 $N\ge10^3$ 上高 8.8–689，分箱 log-odds 对 $\lambda r$ 近似线性，混合族的拟合曲线在 $\lambda r<-5$ 时近于常数。混合族 $\widehat\zeta$ 与 8×10⁴ 个 base 样本上的 $\log\overline R$（−2.86、−1.84）相差 ≤0.34，BAR 的 $\log\widehat Z$ 低 4.0–7.6。
- 端到端（各自最优 $s$）：两族与同池拼接池的 FID→π* 相差 −0.6 至 +1.1，对 BAR 的优劣跟随拼接池（类 1 旧池 −18.1、−5.5、−3.9，类 3 $N=50$ +2.5、+1.6）；对 $\kappa=0.75$ 旧池持平或略好，新池类 1 $N\ge10^3$ 差 3.9–5.2。两族之间相差 ≤1.0、方向不一，似然高得多的幂族端到端不占优。
- 结果汇报：研究文档仓库 `experiments/方向1/阶段1_端到端采样.md`「由两池数据估计 tilt 池来源的参数族」与 `results/S1-etafit/20261203-etafit/analysis/summary.md`。
- `eta_fit_fixedz.py`（commit `a2a754a`）：混合族固定 $Z$，只对 $\eta$ 做一维 profile，$\widehat Z$ 取 $N$ 个 base 子集样本或 8×10⁴ 个 base 样本上 $R$ 的均值，与联合拟合并列，登录节点约 2 分钟。核对：固定 $\zeta$ 为联合 $\widehat\zeta$ 时 $\widehat\eta$ 与联合 MLE 相差 ≤2.6e-8。$N=50$ 时 95% 区间宽度 0.24–0.52（联合 0.35–0.63），对 $\eta=0$ 的似然比检验三种做法在同样 7 个池上拒绝。联合区间在 $\eta\to0^+$ 的下端由 $\zeta$ 的下界决定（见文首）。结果在 `results/S1-etafit/20261203-etafit/fit/eta_fit_fixedZ.json` 与 `fixedZ_summary.md`。

## 新 tilt 池上的常数 κ 加权平均（20261203-kappatb，commit `c8b40a0`）

- `e2e_kappatb_plan.py`：`kappa_mix` 的 $\widehat g_{\rm B}$ 改用 20261203-tiltbest 的新 tilt 池，$\kappa\in\{0,0.25,0.5,0.75\}$，$s$ 在类 1 取 {2, 4, 8}、类 3 取 {1, 2, 4}，base 子集与噪声 seed 同 20261203-kappa，文件 tag 以 `_tb` 结尾。采样命令按 $N$ 排序后轮流分给 8 个数组任务。端点组经 `D1_EXTRA` 补类 1 $\kappa=0$、$N=50$ 的 $s=1$ 与 $\kappa=0.75$、$N=50$ 的 $s=12.5$，类 3 $\kappa=0$、$N=50$ 的 $s=0.5$，补后最优 $s$ 都在网格内部。$\kappa=1$ 的样本与 20261202-scale 的 A–b 逐像素相同。
- 各自最优 $s$ 下：FID→π* 从 $\kappa=0$ 到 0.75 在 6 组中单调下降，$\kappa=0.75$ 在 6 组都最小（类 3 $N=10^4$ 与 A–b 并列）。$\kappa=0$ 对 A–b 的差距比旧池大：类 1 为 +39.0、+11.6、+14.1（旧池 +27.1、+9.6、+11.4），类 3 为 +6.4、+4.7、+6.6（旧池 +5.0、+4.2、+4.8）。$\kappa=0.75$ 对新池 BAR 为 −3.7、−5.6、−3.5（类 1）与 +2.7、−1.0、−0.8（类 3），新减旧池在 −0.6 至 +1.8 之间。
- 解读：新池更接近目标而 B–c 变差，单凭 tilt 池偏离 $\pi^*_0$ 解释不了 B–c 劣于 A–b；可能的原因是新池集中在高 reward 区域，按 $K_t/R$ 还原 base 时可用的低 reward 样本更少，未检验。
- 结果汇报：研究文档仓库 `experiments/方向1/阶段1_端到端采样.md`「新 tilt 池上的加权平均」与 `results/S1-kappatb/20261203-kappatb/analysis/summary.md`。

## tilt 池按 A–b 最优 s 生成（20261203-tiltbest，commit `301dabb`）

- `e2e_tiltbest_plan.py`：tilt 池由 A–b 以它在该 (类, $N$) 上的最优 $s$ 生成（类 1：8、4、8；类 3：2、2、4），base 子集与噪声 seed 同 20261202-e2e，新旧 tilt 池逐样本配对；`generate.py --scale 1` 与旧池逐位相同。在新池上跑拼接池与 BAR，$s$ 在类 1 取 {2, 4, 8}、类 3 取 {1, 2, 4}，端点组经 `D1_EXTRA` 补一格后最优 $s$ 都在网格内部。
- 新池 log p 均值：类 1 为 −5.4、−4.5、−2.2（旧池 −8.6、−7.1、−6.5），类 3 为 −5.9、−5.1、−4.0（旧池 −6.3、−5.9、−5.7）。
- 各自最优 $s$ 下 BAR 减拼接池的 FID→π*：类 1 由旧池的 +18.6、+5.8、+3.7 变为 +3.2、+1.5、−0.4；$N=50$ 来自 BAR 变好（新减旧 −13.3），$N\ge10^3$ 来自拼接池变差（+6.0、+4.4，最优 $s$ 由 8 降为 4）。BAR 在 $N\ge10^3$ 上新减旧的均值不超过 1.7。类 3 的变化在 ±2 以内。
- 结果汇报：研究文档仓库 `experiments/方向1/阶段1_端到端采样.md`「tilt 池按最优 s 生成」与 `results/S1-tiltbest/20261203-tiltbest/analysis/summary.md`。

## 两个单池估计量的常数加权平均（20261203-kappa，commit `fca9a4c`）

- `downstream.py --config kappa_mix`：$\kappa\widehat g_{\rm A}+(1-\kappa)\widehat g_{\rm B}$，$\widehat g_{\rm A}$ 为 base 子集上的 A–b，$\widehat g_{\rm B}$ 为 tilt 池上的 B–c。`kappa_check.py`：$\kappa=0$ 对 `estimate_all` 的 tilt_mirror 最大相对差 ≤2e-5，$\kappa=1$ 与 `pool_gradient` 逐位相同；$\kappa=1$ 的样本与 20261202-scale 的 A–b 逐像素相同。
- `e2e_kappa_plan.py`：$\kappa\in\{0,0.25,0.5,0.75\}$，$s$ 在类 1 取 {4, 8, 12.5}、类 3 取 {2, 4, 8}，下端点组经 `D1_EXTRA` 补类 1 的 $s=2$、类 3 的 $s=1$（类 3 的 $\kappa=0.25$ 未补，最优仍在 $s=2$）。tilt 池沿用 20261202-e2e（A–b，$s=1$）。
- 各自最优 $s$ 下，$\kappa=0.75$ 对 BAR 的 FID→π* 差在类 1 为 −18.9、−4.9、−2.6（三次建池同号），类 3 为 +3.3、−1.2、−0.9；对 A–b 为 −4.7、−6.3、−2.3 与 −2.0、−1.1、−0.3。FID→π* 从 $\kappa=0$ 到 0.75 单调下降，$\kappa=0$ 在 6 组中最差；拼接池在 $N\ge10^3$ 上仍最小。
- 解读：BAR 相对最优常数加权的一阶方差优势没有转成端到端收益；$\kappa$ 越小越差与 B–c 的来源失配一致（旧 tilt 池 log p 比目标低 5.5–8.5），未检验。
- 结果汇报：研究文档仓库 `experiments/方向1/阶段1_端到端采样.md`「两个单池估计量的加权平均」与 `results/S1-kappa/20261203-kappa/analysis/summary.md`。

## 按传递加权的离线损失（20261202-transfer，commit `5a0a6c3`）

- `transfer_check.py`：第 2 级留出轨迹（8192 条，第 16–36 步）上，用 20261202-e2e 的池（A–b、拼接池、BAR，$N\in\{50,10^3,10^4\}$，3 次建池）与 plug-in，同时算 $c^*$ 与把误差换成 $J_t(\widehat g-g)$ 后的 $c^*_J$，$J_t=\partial\hat x_0/\partial x_t$ 由 $\epsilon_\theta$ 的中心差分给出（fp32、关 TF32，对 VJP 的伴随检验相对误差 $\le8\times10^{-4}$）。
- $N=10^4$ 时 $c^*_J$ 是 $c^*$ 的 1.2–9 倍，但只在第 16 步达到 1 左右；按 $\sigma_t^4$ 合并各档后池估计量为 −0.02–0.41，plug-in 为 0.05（类 1）与 0.14（类 3），都远低于端到端最优系数（池估计量 2–8，plug-in 1–2）。传递比 $\lVert J\widehat g\rVert^2/\lVert\widehat g\rVert^2$ 对池估计量为 1.4–20、随噪声降低而减小，plug-in 为 5–53。
- 按传递加权的收缩后收益在 $N=50$ 上的排序与端到端相反（类 1：BAR > A–b > 拼接池），$N\ge10^3$ 上三次建池间的波动大于配置间的差别。
- 解读：单步扰动接 base 续跑的一阶传递解释不了大于 1 的最优系数。未检验的解释：$L$ 按 $\pi^*_t$ 加权，而引导采样访问的状态离目标很远（log p 偏差约 −5）；多步之间的相互作用不在一阶单步传递中。

## 引导系数扫描（20261202-scale，commit `5fd132b`）

- 复用 20261202-e2e 的 tilt 池与 $s=1$ 样本，$s\in\{1,2,4,8,12.5,20\}$，$N\in\{50,10^3,10^4\}$，前 80% 时间引导。$\pi^*_0$ 由 $8\times10^4$ 个 base 样本按 $R$ 加权表示（ESS 4779 与 14711，目标留出准确率 93.5% 与 61.7%），主指标为 FID→π*。
- 池估计量的最优 $s$ 在类 1 上为 4–8，在类 3 上为 2–4；plug-in 在 $s>2$ 后迅速变差。各自最优 $s$ 下，拼接池在 6 组中有 5 组 FID→π* 最小（类 1 $N=10^4$ 为 15.3，A–b 18.7，BAR 19.0），BAR 与 A–b 在 $N\ge10^3$ 时相差在 2 以内；$N=50$ 时 BAR 在类 3 上最好（24.4），在类 1 上最差（62.8）。
- 结果汇报：研究文档仓库 `experiments/方向1/阶段1_端到端采样.md`。

## 端到端引导采样（20261202-e2e，commit `0b6b307`）

- 设定与完整结果见研究文档仓库 `experiments/方向1/阶段1_端到端采样.md` 与 `results/S1-e2e/20261202-e2e/analysis/summary.md`。CIFAR 类 1、3，$N\in\{10,50,100,10^3,10^4\}$，引导作用于 timestep>200（前 80%）或 >600，原样使用估计量，同一 seed 内各配置共用噪声。
- 前 80% 时间引导时，各池估计量都显著提高留出准确率并降低 FID，随 $N$ 单调改善。$N=10^4$ 时类 1 A–b 为 35.5%（不引导 6.1%，plug-in 29.7%），类 3 BAR 为 29.9%（不引导 15.7%，plug-in 29.6%）。只在前 40% 引导时增益只有 +1 至 +7 个百分点，即引导主要在离线单步损失劣于零梯度的 timestep 600–200 段起作用。
- 类 1 上 BAR 在每个 $N$ 都显著劣于 A–b（−6 至 −8 个百分点），类 3 上 $N\ge50$ 时优于 A–b（+1 至 +3）。所有配置的 $\log p(y\mid x_0)$ 都远低于目标分布（−0.08、−0.24），$c=1$ 下的比较主要反映引导强度。最近邻比不低于 0.95，样本不向池中图像收拢。

## 池规模扫描与高噪声段（20261202-sweep，commit `31ebf87`）

- 第 2 级的池按每池 $N\in\{10,10^2,10^3,10^4\}$ 无放回抽取子集，$N<10^4$ 时取 10 组；新留出轨迹 8192 条，噪声档为 50 步中的第 0、3、6、9、12、14、16、19、22 步。结果表在研究文档仓库 `results/S1-sweep/20261202-sweep/analysis/`，汇报见 `experiments/方向1/阶段1_补充实验_池规模与高噪声段.md`。
- $c=1$ 下池越小，各估计量差别越大。$N\le10^2$ 时，在类 1 上 BAR 对 A–b、对同粒子数的 A–b（$2N$）与对拼接池都显著占优，三次建池全部一致；对加权平均则在高噪声段占优、低噪声段劣于它。这些差别主要来自幅度失配：收缩后（损失只剩与 $g$ 的对齐程度 $\rho^2$），A–b（$2N$）、拼接池与加权平均的收益是 BAR 的 0.2–1.2 倍，A–b 为 0.16–0.65 倍（$N=10^2$–$10^3$），差的绝对值不超过 0.005，单次建池上大多不显著；BAR 的 $c^*$ 最大或与拼接池相当。
- BAR 在 $c=1$ 下优于零梯度的档，由 base 核权重的 ESS 划界，与 $N$ 无关：类 1 区间整体优于零梯度的档 ESS 都在 120 以上，ESS 低于约 30 时劣于零梯度；类 3 的两个界限约为 260 与 120。第 0–9 步上，各估计量相对零梯度的损失绝对值都在 0.004 以内。
- 未解释的读数：第 6 步标定集与测试集不一致；第 0–14 步上 $N\ge10^3$ 时 $c^*$ 为 1.0–3.2；无失配池在小池下与 tilt 池结论相反。

## 当前判断（块 2–6，20261201-0109-full，commit `16e7a98`）

### 观察

- 设定：第 2 级 CIFAR-10，TFG 的 U-Net，50 步 DDIM（eta=1），引导分类器 `edadaltocg/resnet18_cifar10`，$\lambda=1$；按 base 池上 1+χ² 取类 1（17.3）与类 3（5.42）；base 池与 LiDAR 引导的 tilt 池各 $10^4$、独立建池 3 次，另有按 $R$ 重采样额外 base 样本的无失配 tilt 池；8192 条留出轨迹，奇偶划分标定集与测试集。主终点噪声档按标定集上 base 核权重 ESS 中位数 $\ge5$ 选出 ᾱ = 0.010、0.022、0.046（ESS 约 300、45、9.4）。
- 主门槛（$c=1$，三档等权，测试集 95% 区间对 $-\delta$）：类 1 三次建池上 BAR 对 A–b 都通过（差 −0.047、−0.057、−0.069），对拼接池为 fail / insufficient / fail，对加权平均为 fail / insufficient / insufficient；类 3 上 BAR 对 A–b 为 insufficient / fail / insufficient，对另两者全部 fail。无失配对照池上结论相同（类 1、3 对 A–b 通过，对拼接池都 fail）。
- 相对不引导：所有池估计量在主终点上都劣于零梯度（如类 1 r0：A–b − 0 = 0.105，BAR − 0 = 0.057）。逐档看，只有 ᾱ=0.010 一档各池估计量都略优于零（−0.011 至 −0.020），ᾱ=0.022 起都劣于零，且劣势随 ᾱ 增大而迅速增大；BAR 的 $c^*$ 在三档为约 0.9、0.2–0.3、0.04–0.2。
- plug-in 梯度（$\lambda\nabla r(\hat x_{0|t})$，无系数）在各档的损失都远高于池估计量；一步去噪代理的 MC（$m=8$）高两个数量级。
- 块 4：标定集上最优 $\beta$ 为 0.3–0.9，bootstrap $\widehat\beta^*$ 中位数 0.1–0.6；块 5：Bellman 在 ᾱ=0.010 与直接版相差在 0.005 以内，在更低噪声档普遍降低损失（A–b 加 Bellman 降得更多）。
- 池上来源诊断量的均方根在 $10^2$–$10^7$，而拼接池与 BAR 之差约为 1：在 $d=3072$ 上该诊断量数值上不可用。
- 第 3 级（ImageNet-256，4096 条 base 池，1024 条轨迹）：base 核权重 ESS 中位数在 ᾱ = 1e-4、5e-4、2e-3、1e-2、5e-2 为 148、8.6、1.9、1.0、1.0，即池估计量只在 100 步中的前十余步有信息。按 1+χ² 选出类 333、207。
- 按预定规则（第 2 级每次建池三条主门槛全过），块 7 与第 3 级第二步跳过。卡时：正式运行 7.05，调试与彩排 0.88。

### 解读

- 在这一设定下，复用 tilt 池相对只用 base 池（BAR 对 A–b）在稀疏类上稳定有收益，但来源校正（BAR 对拼接池）与联合混池（BAR 对加权平均）的收益没有出现；无失配对照池上同样如此，因此失败不来自 tilt 池的来源失配。较可能的解释是方差主导：ESS 降到几十以下后各池估计量的误差超过 $\lVert g\rVert$ 本身（$c^*\ll1$、劣于零梯度），此时拼接池（不乘 balance 权重）与逆方差加权平均方差更小而占优。未排除的解释：主终点包含 ESS≈9 的 ᾱ=0.046 档（按预定规则选入），它在三档等权平均中占主导；$\lambda=1$ 下 CIFAR 类别引导的稀疏程度（1+χ² 约 5–17）不够大，BAR 的优势区间（块 1 中 1+χ²=50 时明显）未被覆盖。
- 第 3 级在像素空间中，池估计量只在最初十余步有效（大纲 §7 第 4 条的高维核权重集中），在 ImageNet-256 像素空间做块 6 的比较意义有限。

### 尚未做的检查

- 只取 ᾱ=0.010 一档（ESS≈300）时三条主比较的结果，以及 $\widehat g$ 乘标定集上的 $c^*$ 后的比较（判读用，不改门槛）；均可由已存的逐轨迹标量离线算出，不需重跑。
- 更稀疏的目标（更大的 1+χ²）上的同一比较。

### 下一步

- 由用户决定方向1 是否按上面的解读调整（只在高噪声段引导、按 ESS 收缩、换更稀疏的目标或潜空间模型），或按实验路线停止推进阶段 2。

## 块 1 的判断（20261201-1455-full）

### 观察（20261201-1455-full，commit `72dc898`，n46 登录节点单核，25 分钟，峰值 RSS 1.4 GB）

- **零检验**：$R\equiv1$ 时五个同池估计量（A–b、B–c、BAR 混池、逐查询逆方差加权平均、拼接池）在 7 个问题、4 个噪声档上 $\max|\widehat g|=0$；以模型 score 作第二项（$\beta=0$）时最大为 115。
- **均方误差随粒子数**（每池 $n\in\{10^2,10^3,10^4\}$，400 次重复，64 个查询取自 $\pi^*_t$）：BAR 混池在全部 8 个高噪声格（$\bar\alpha\in\{0.1,0.5\}$）上 $n=10^4$ 处实测/线性化预测为 0.93–1.09、末两点斜率 −0.99 至 −1.04；$\bar\alpha=0.9$ 也全部在误差内，$\bar\alpha=0.99$ 只有 2d-gmm-b1 偏离（1.34，同格四个估计量都在 1.3–1.5）。门槛在 32 个高噪声格中有 3 格不过，全在最稀疏的 2d-gmm-b2（$1+\chi^2=50$）：$\bar\alpha=0.1$ 的 B–c（比值 0.52，末两点斜率 −0.36）与加权平均（2.14），$\bar\alpha=0.5$ 的 A–b（0.58，−0.86）。拼接池的 MSE 不随 $n$ 下降（例如 2d-gmm-b2、$\bar\alpha=0.1$ 时停在 0.35）。
- **推导文档 02 的一维核算**（4000 次重复）：19 项中 15 项与文档值相差不超过 2 个标准误；其余四项：$\beta=3$、$\bar\alpha=0.1$ 的混池为 $9.52\times10^{-4}$（文档 0.0010，差 2.3 个标准误），B–c 在 $\bar\alpha=0.999$ 为 $114\pm37$（文档 200）；$\beta=0.5$、$\bar\alpha=0.5$ 时纯 base 400 为 $3.76\times10^{-4}$、混池为 $3.46\times10^{-4}$（文档 $3.56$、$3.63\times10^{-4}$，即文档中纯 base 略好，这里混池略好，差约 2.7 个标准误）。
- **来源失配**（$q_{\rm hist}=\pi^*_0e^{-\epsilon h}/c$，三种 $h$：温度失配、向目标均值收缩、与 reward 正交的线性方向；KL$(q_{\rm hist}\Vert\pi^*_0)$ 从 $10^{-4}$ 到 1，问题 1d-gmm-b2.5 与 2d-gmm-b1）：
  - 一阶式 $-\epsilon\,\mathcal C_x(\rho[h-\mathbb E_\nu h])$ 在全部 15 组上是正确的导数：最小 KL 处相对误差 0.004–0.067，KL 增大 10 倍时误差增大 3.1–3.6 倍（$\sqrt{10}$）。
  - 相对误差不超过 0.2 的范围：1d-gmm-b2.5 为 KL $\le10^{-4}$–$10^{-2}$，2d-gmm-b1 为 KL $\le10^{-2}$–$0.2$。
  - 估计量在 $n=10^4$、50 次重复下的偏差与求积真值一致（偏离均在 1.9 个标准误内）。
  - 线性泛函 $\int H\,d(p_{\rm eff}-p_{\theta,0})$（池上诊断量的估计目标）在收缩型失配上比一阶式稳健得多（1d、$\bar\alpha\le0.5$ 到 KL=1 仍在 0.15 内），温度型失配上与一阶式相当。
  - 池上诊断量（主池与留出池各 $10^4$）：$\bar\alpha\le0.5$ 时相对真实偏差的误差在 KL 为 $10^{-2}$–0.2 时为 0.01–1.4、KL=1 时最大 6.8，温度型失配最差；2d、$\bar\alpha=0.9$ 时偏差为 $\lVert g\rVert$ 的 0.1%–11%（KL$\le0.2$ 时不超过 2.7%），诊断量的标准差是偏差的 2.3–250 倍。
  - B–c 偏差与混池偏差之比：1d 为 1.6–49，2d 在 $\bar\alpha\le0.5$ 为 1.2–3.0，2d 在 $\bar\alpha=0.9$、KL$\le0.2$ 时为 0.36–0.91（此时混池偏差不超过 $\lVert g\rVert$ 的 2.7%）。拼接池与混池之差在 KL$\le10^{-2}$ 时是混池偏差的 1.1–270 倍。
- **配对留出损失恒等式**（实验设定 §5.1，每格 20000 条精确 base 轨迹，$s=t-20$）：12 个比较的 $|z|\le1.14$；由 $R$、$S$ 估出的 $c^*$ 与闭式值相差 0.08 以内。

### 解读

- 估计量、BAR 不动点、线性化方差公式（含 $\widehat Z$ 项）与配对损失的实现正确：BAR 混池的 $n\cdot$MSE 落在线性化预测的误差内，且同一代码路径的单池估计量在其余 14 个高噪声格上同样落在误差内。
- 门槛不过的 3 格解释为单池估计量的重尾权重（A–b 的 $R$、B–c 的 $1/R$）在 $1+\chi^2=50$ 时 $n=10^4$ 尚未进入渐近区：斜率远浅于 −1，比值小于 1 说明主导方差的稀有区域尚未被抽到；加权平均的 plug-in 方差随之低估 $V_B$，比值大于 1。未排除的解释：该问题上单池代码路径特有的实现错误（可能性低，代码与其他格共用）。
- 一阶预测的适用范围由 $h$ 在 base 池覆盖区域中的变化决定，而不由 KL$(q_{\rm hist}\Vert\pi^*_0)$ 决定：1d-gmm-b2.5 的 base 质量集中在 $\pi^*_0$ 几乎没有质量的分量上，KL 很小时 $\epsilon h$ 在那里已经不小。
- 混池对来源失配的衰减（大纲 §7 第 2 条）在高噪声段成立，在 2d、$\bar\alpha=0.9$、KL$\le0.2$ 时不成立：窗口窄时 $P$ 与 $Q$ 的协方差接近，B–c 的偏差 $-\epsilon\,\mathcal C_x(h)$ 近乎抵消，混池的 $\rho$ 加权使抵消不完全；此时混池偏差不超过 $\lVert g\rVert$ 的 2.7%。
- 拼接池与 BAR 之差不能代替 BAR 的来源偏差，与实验计划块 3 的说法一致。

### 尚未做的检查

- 2d-gmm-b2 上 A–b、B–c 在更大 $n$ 下是否收敛到预测值（会改变上面的解读，但不影响块 2 的放行：主估计量 BAR 混池已通过）。

### 下一步

- 块 2 起的工作量与卡时估计交用户决定规模与提交方式（见当轮汇报）；块 2 的实现在本目录新增 CIFAR-10 的 GPU 入口，复用 `estimators.py`。

## 记录

- 2026-11-30 代码评审（GPT-6-Astra xhigh，两轮）：采纳 BAR 改为 float64 求解、delta-method 方差改为分块直接累加、渐近门槛改为最大 $n$ 处比值与其标准误、失配各档共用查询、`Pools` 缓存与共用 logits；第二轮补正比值标准误的归一化后收敛。
- 2026-12-01 第 2、3 级代码评审（GPT-6-Astra xhigh）：采纳 driver 的重试按最新一次提交判定、δ 取跨档平均后的绝对值、第 3 级按允许劣化量判定、第 2 级门槛改为每次建池全过并在块 6–7 之前判定、补常数 κ 强对照与 tilt 池独立随机数、块 7 补拼接池与逐样本正确与否；修正在 `16e7a98`。
