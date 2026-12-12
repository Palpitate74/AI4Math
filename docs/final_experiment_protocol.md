# 结项实验协议、数学方法与证据审计

本协议记录项目结项版本（`capstone-v1`）的数学建模边界、零泄露 LangGraph 研究智能体协议、四套零碰撞数据切分、统计验证口径与等预算对照规则。所有既有中期源码与中期证据（`artifacts/midterm/deepseek-midterm-20261116/`）保持完全原样，不作修改，也不复用已公开的 `midterm_holdout`（seeds `51001–51006`）进行任何新调参或新评测。

本文档数值严格绑定以下实测产物：
- 真实 DeepSeek 结项主运行：`artifacts/final/deepseek-final-20261212/`（`summary.json`、`protocol/manifest.json`、`iterations/agent_iterations.jsonl`、`experiments/*.json`）；
- 同预算四策略对照（修复轮询循环坐标搜索后的正式版）：`artifacts/final/benchmarks/final-benchmark-20261212-v2/benchmark_summary.json`（保留旧 `final-benchmark-20261212` 为历史对照记录）。

---

## 一、研究的数学问题

选题源自《HarmonyOS 难题发布-第七期》难题 1 中的众包离线位置聚合子问题：在静态二维场景中，给定 $m$ 个帮助设备的报告坐标 $l_i \in \mathbb{R}^2$、BLE RSSI 观测 $r_i$、重复时间窗口测距与可观测元数据（严格限定于 7 字段 `SolverObservations`，求解器不接触目标真值、离群/漂移掩码或场景配置），估计静态目标坐标 $x \in \mathbb{R}^2$ 与其经过覆盖率校准的 90% 置信半径。

在路径损耗模型 $r_i = A - 10 n \log_{10}(d_i) + b$ 下，未知系统性 RSSI 校准偏移 $b \in [-15, +15]\,\text{dBm}$ 导致反演测距出现全局乘性失真 $d_i^{\text{obs}} = d_i^{\text{true}} \cdot 10^{-b/(10n)}$。叠加高斯测距噪声、非对称指数型 NLOS 正偏离群点、帮助设备坐标漂移以及共线/聚簇退化几何，该问题具有四类核心数学难点：
1. **重尾非对称观测污染**：NLOS 正偏使残差 $e_i = \|x - l_i\|_2 - d_i^{\text{obs}}$ 呈现强负偏态与重尾，普通二次损失和线性截断损失均易受拖拽；
2. **退化几何引发的非凸双峰镜像极小值**：当帮助设备近似共线时，距离目标函数关于锚点 PCA 主轴存在近似对称的镜像局部极小值，单一质心起跑极易陷入错误分支（中期 `Huber+temporal` 在共线场景 CEP90 仍接近 50 m）；
3. **全局乘性测距偏差耦合**：未知校准偏移 $b$ 使全部观测一致缩放，单一位置 M-估计无法抵消，但在退化几何下 $(x, b)$ 存在强共线性，需要正则化稳定；
4. **不确定度量化与有限样本保证**：未校准的局部渐近置信半径在重尾非凸问题下严重欠覆盖，需通过独立校准集给出分布无关的有限样本覆盖率保证。

---

## 二、结项用到的数学方法（`src/ble_agent/final_solvers.py`, `calibration_uq.py`）

### 2.1 统一外加权 Tikhonov 正则化 M-估计
将参数记为 $\theta = (x, b) \in \mathbb{R}^2 \times [-15, 15]$（`bias_mode="fixed_zero"` 时固定 $b \equiv 0, \lambda \equiv 0$），定义残差与统一目标：
$$e_i(x, b) = \|x - l_i\|_2 - d_i^{\text{obs}} \cdot 10^{+b/(10n)}, \qquad J(x, b) = \sum_{i=1}^m \alpha_i s^2 \rho\!\left(\frac{e_i(x, b)}{s}\right) + \frac{\lambda}{2} b^2.$$
六种损失家族均归一化满足 $\rho(0)=0, \rho'(0)=0, \rho''(0)=1$，确保尺度 $s \in \{4, 6, 8, 10, 12\}\,\text{m}$ 与正则强度 $\lambda \in \{0.5, 2, 8, 25\}\,\text{m}^2/\text{dBm}^2$ 跨损失家族量纲一致：
- **凸 / 近凸家族**：`nls` ($\frac{1}{2}u^2$)、`huber`、平滑 `soft_l1` ($\sqrt{1+u^2}-1$)；
- **重降（Redescending）家族**：`cauchy` ($\frac{1}{2}\ln(1+u^2)$)、`welsch` ($\frac{1}{2}(1 - e^{-u^2})$)、`tukey` 双权截断（$c_T=2.5$，当有效权重 $>10^{-6}$ 的锚点不足 3 个时，将残差最小的 3 个锚点权重保底至 $\ge 10^{-3}$ 以防秩亏，见 `src/ble_agent/final_solvers.py:285-289`）。

### 2.2 单调外加权 MM/IRLS 数值求解
- 消除中期将 $\sqrt{w_i}$ 置于 SciPy 损失内部导致的内加权失配：利用凹复合上界以精确权重 $w_i^{(k)} = \alpha_i \rho'(u_i^{(k)})/u_i^{(k)}$ 构造二次代理目标，通过解析雅可比调用 `scipy.optimize.least_squares(..., loss="linear", max_nfev=250)`（采用平移不变的增量参数化 $\delta = \theta - \theta^{(k)}$ 以避免初值接近原点时信任域半径过早退化），并以回溯线搜索保障 $J(\theta^{(k+1)}) \le J(\theta^{(k)})$ 单调下降；
- 重降损失统一先经过 5 步凸 Huber 预热；
- 先验权重 `weight_mode` 支持 `uniform`、`temporal`（按重复测距标准差倒数）、`metadata_temporal` 与平滑下界 `soft_adaptive`（$w_{\min} \in \{0.02, 0.05, 0.15\}$，替代中期 `0.01` 硬截断并与元数据解耦；注：`soft_adaptive` 采用动态残差迭代加权加末步固定权重求解，多起点择优时仍按静态先验权重目标 `_objective_value` 比较，本次冻结方案采用 `temporal` 未启用该分支）。

### 2.3 PCA 主轴镜像多起点初始化（`multistart_pca_reflect`）
针对共线/聚簇几何的多峰非凸性，联合起跑几何中位数（Vardi-Zhang 稳定 Weiszfeld）、反距离加权质心、闭式阻尼线性化三边定位与锚点 PCA 法向双侧初值 $\mu \pm h_\perp v_2$；取得初步最优解 $\hat{x}^*$ 后，显式构造关于锚点 PCA 主轴的**精确几何镜像点**
$$x_{\text{mirror}} = \hat{x}^* - 2\langle \hat{x}^* - \mu, v_2 \rangle v_2$$
再次执行 MM/IRLS 精修，并按严格相同的目标函数值 $J(x, b)$ 择优。求解器同步输出可观测多峰分歧度 `multistart_spread_m` 与是否选中镜像分支 `reflection_selected`。

### 2.4 Gauss-Newton 三明治协方差与 Split Conformal 不确定度校准
在解 $\hat{\theta}$ 处由解析雅可比与最终有效权重 $W = \operatorname{diag}(w_1, \dots, w_m)$ 构造局部加权法矩阵 $H = J^T W J + R$（其中 $R = \operatorname{diag}(10^{-4}, 10^{-4}, \max(\lambda, 10^{-4}))$，当 `fixed_zero` 时为 $2\times 2$ 的 $10^{-4}I$），并采用同方差加权标量残差方差构造局部三明治协方差（见 `src/ble_agent/final_solvers.py:473-481`）：
$$\widehat{\Sigma} = \hat{\sigma}_r^2\, H^{-1}\!\left(J^T W^2 J + 10^{-4}I\right)H^{-1}, \qquad \hat{\sigma}_r = \max\!\left(\sqrt{\frac{\sum_{i=1}^m w_i e_i^2}{\max(\sum_{i=1}^m w_i - d,\, 1)}},\; 0.25\right).$$
提取位置块 $\widehat{\Sigma}_{xx}$（联合估计 $b$ 时通过 $H^{-1}$ 的 Schur 补自动计入几何-偏差耦合方差膨胀），定义局部不确定度尺度 $s_{\text{UQ}} = \sqrt{\operatorname{tr}(\widehat{\Sigma}_{xx})}$ 与几何精度因子 GDOP。

在搜索阶段**完全未触碰**的独立校准集 `final_calibration`（$n_{\text{cal}}=288$）上，分别拟合名义 $1-\alpha=90\%$ 置信半径：
1. **未校准 Fisher 半径**：$R_{\text{raw}} = \sqrt{\chi^2_{2, 0.9}/2} \cdot s_{\text{UQ}} \approx 1.5174 \cdot s_{\text{UQ}}$；
2. **常数 Split Conformal**：$R_{\text{const}} = \hat{q}_{\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil / n_{\text{cal}}}(e^{\text{cal}})$；
3. **Fisher 归一化自适应 Split Conformal**：$R_{\text{norm}}(x) = \hat{q}_{1-\alpha}\!\left(\frac{e^{\text{cal}}}{\max(s_{\text{UQ}}^{\text{cal}}, s_{\min})}\right) \cdot \max(s_{\text{UQ}}(x), s_{\min})$。

在交换性同分布集上，Split Conformal 享有有限样本分布无关**边际覆盖界** $[1-\alpha, 1-\alpha + \frac{1}{n_{\text{cal}}+1}] = [90.00\%, 90.35\%]$（注：理论保证针对混合分布上的边际覆盖率，而非单个极端场景的条件覆盖率）；在 OOD 偏移集上则通过 Wilson 95% CI 诚实量化分布漂移导致的覆盖率变化。

---

## 三、四套零碰撞隔离数据切分与事前登记

`deepseek-final-20261212` 在任何实验执行前原子落盘了 `protocol/manifest.json`（`provenance="pre_run_snapshot"`，`created_at_utc="2026-12-12T11:01:52.184580+00:00"`），完整固化了四套场景配置 SHA-256 摘要、未修改生成器哈希（`simulator.py`、`calibration.py`、`models.py`，NumPy `2.4.6`）与结项求解/智能体模块源码哈希（SciPy `1.17.1`）。四套切分 seed 彼此互斥，与历史/中期（`41001–41006`, `51001–51006`）互斥，且全部通过 `mod 10007` 零 RNG 碰撞校验：

| Split | Seed 范围 | 样本量 | 场景构成与用途 |
| --- | --- | ---: | --- |
| `final_validation` | `61001–61006` | 6 × 48 = 288 | 同分布六场景（`clean_15`, `nlos_10`, `helper_drift_15`, `clustered_20`, `collinear_15`, `calibration_15` [+3.0 dBm]），供 Agent 与各搜索策略调参 |
| `final_calibration` | `65001–65006` | 6 × 48 = 288 | 同分布六场景独立实例，调参零接触；冻结后专用于 Split Conformal 校准 |
| `final_holdout_id` | `71001–71006` | 6 × 64 = 384 | 同分布六场景独立测试集；冻结后一次性评测 |
| `final_holdout_ood` | `81001–81006` | 6 × 64 = 384 | 六个未见 OOD 压力场景（8 锚点极端 NLOS、-4.0 dBm 反向负偏差、苛刻共线、共线+3.5 dBm 耦合、极端聚簇、全污染复合），冻结后一次性评测 |

方案冻结时间为 `2026-12-12T11:04:17.679525+00:00`，经离线审计器验证，全部 `calibration`、`holdout_id` 与 `holdout_ood` 实验的时间戳均严格晚于冻结时间。

**冻结后源码哈希留痕说明**：与 `deepseek-final-20261212/protocol/manifest.json` 相比，生成器 3 个模块及求解器/诊断/Prompt/Graph/Runtime 等 9 个结项执行模块的 SHA-256 均保持 100% 字节一致；仅 `src/ble_agent/final_agent.py` 在主运行冻结后因修复本地对照基线 `final_coordinate_proposal` 为轮询式循环坐标搜索而由 `2cde8631376e...` 变更为 `856b6bfd76c1...`（用于离线生成 `final-benchmark-20261212-v2`，未触碰 `policy="api"` 执行路径，且严禁回改主运行 `manifest.json`）。

---

## 四、零泄露 LangGraph 数学研究智能体协议与真实运行审计

### 4.1 架构与零泄露边界
- **编排框架**：LangGraph `StateGraph`（6 节点闭环：`diagnose → propose → validate → evaluate → decide → persist`）；
- **推理模型**：真实外部 DeepSeek `deepseek-chat`（OpenAI 兼容接口，`temperature=0`，API 失败或重试耗尽时立即报错停止，绝不暗切本地脚本）；
- **零泄露可观测诊断层（`src/ble_agent/diagnostics.py`）**：彻底剥离 `outlier_rate`、`mobile_rate`、`calibration_bias`、`layout` 及具名场景标签，将切片匿名化为 `slice_1..slice_6`（仅保留中性洁净护栏标记 `is_guardrail_slice`），由单元测试与运行时 `assert_zero_leakage()` 强制校验。Prompt 仅携带残差偏度/峰度、残差中位数/MAD、重尾比 `q90/q50`、锚点 PCA 纵横比、GDOP、多峰分歧率、时间方差比与原始 Fisher 覆盖率；平均 Prompt 体积压缩至 **11,255 字符（11.0 KiB）**，较中期 60.9 KiB（62,361 字符）缩减 **82.0%**；
- **研究控制机制**：架构与单元测试均支持 `parent_experiment_id` 树状分支回溯（可从历史档案任意节点分叉）、1–2 个数学耦合字段协同提案、`canonical_method_key` 规范化去重、针对 `INVALID_SCHEMA`/`INACTIVE_FIELD`/`NO_OP`/`DUPLICATE_CANONICAL` 的脱敏精准纠错重试，以及满足 `min_stop_evaluations=4` 后的主动早停 `action="stop"`；**需要如实说明**：在本次真实运行 `deepseek-final-20261212` 中，全部 9 轮有效提案均以当前全局最优作为 `parent_experiment_id`（非最优分叉实际触发 `0` 次），因此树状回溯属架构能力而非本次轨迹的实证收益来源；
- **接受护栏（始终相对全局最优 `best_experiment_id`）**：验证 CEP90 严格下降、总体中位误差 $\le 1.10\times$ 当前最优、>30m 失败率不增加、数值收敛率下降不超过 5 个百分点、洁净切片（`slice_1`）CEP90 恶化不超过 $\max(0.10 \cdot \text{clean\_cep90}, 0.25\,\text{m})$。

### 4.2 真实运行记账与逐轮研究轨迹（`deepseek-final-20261212`）
本次真实 API 运行预算 $B=10$，共完成 **10 轮记录、9 轮有效候选评估、5 轮采纳、0 轮错误、第 10 轮主动早停**；累计 **11 次真实 DeepSeek API 调用**，仅在第 9 轮出现 1 次 `NO_OP` 校验重试并当轮自纠正（**首试有效率 90.0%**）；总计消耗 `59,646` tokens（prompt `56,884`，其中 cached `12,672`；completion `2,762`），累计 API 耗时 `30.77 s`。

| 轮次 | 协同改动（相对父节点） | 匿名可观测诊断信号（节录） | 验证 CEP90 (m) | >30m 失败 | 判决 |
| ---: | --- | --- | ---: | ---: | --- |
| 基线 | Capstone NLS（centroid, fixed_zero, uniform） | — | `27.5952` | `8.68%` | 起点 |
| 1 | `loss_family=cauchy`, `loss_scale_m=8.0` | 全局残差偏度 `-1.102`，`slice_5` `-1.443`、`slice_4` `-2.001` | `21.4563` | `6.60%` | **采纳** |
| 2 | `bias_mode=joint_tikhonov`, `bias_reg_lambda=8.0` | `slice_6` 残差中位数 `7.98m`、`|med|/MAD=1.34`、原始 Fisher 覆盖 `6.25%` | `13.1228` | `5.56%` | **采纳** |
| 3 | `init_strategy=multistart_pca_reflect`, `loss_scale_m=6.0` | `slice_5` 锚点 PCA 纵横比 Q90=`14.4`、CEP90=`46.5m`、失败率 `29.2%` | `7.2074` | `2.78%` | **采纳** |
| 4 | `weight_mode=temporal`, `soft_weight_floor=0.05` | `slice_3` 时间标准差比 `2.73`、`slice_5` `2.08` | `6.2025` | `2.43%` | **采纳** |
| 5 | `loss_scale_m=4.0`, `irls_iterations=14` | 残余负偏度 `-1.68`、`q90/q50=4.11` | **`6.0658`** | **`1.74%`** | **采纳（最终冻结）** |
| 6 | `loss_family=tukey`, `loss_scale_m=6.0` | 尝试更强双权硬截断压制 `slice_5` 重尾 | `6.3519` | `2.78%` | 拒绝 |
| 7 | `weight_mode=soft_adaptive`, `soft_weight_floor=0.15` | 尝试迭代平滑残差加权 | `7.2215` | `1.74%` | 拒绝 |
| 8 | `loss_scale_m=6.0`, `bias_reg_lambda=2.0` | 尝试放松尺度与偏置正则 | `8.4673` | `2.78%` | 拒绝 |
| 9 | `loss_scale_m=6.0`, `bias_reg_lambda=25.0`（1 次重试） | 尝试放宽尺度并收紧偏置正则 | `6.2343` | `2.43%` | 拒绝 |
| 10 | `action="stop"` | 连续 4 轮邻域假设证伪，确认局部平台主动结题 | — | — | **早停** |

---

## 五、冻结 ID / OOD 数学结果、分层 Bootstrap 与 Split Conformal UQ

### 5.1 同场主表（ID `n=384` 与 OOD `n=384`）

| 方法 | ID CEP90 (m) | ID CEP50 (m) | ID >30m | OOD CEP90 (m) | OOD CEP50 (m) | OOD >30m | ID 单次耗时 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Midterm NLS（未修改旧基线） | `21.5368` | `6.0847` | `5.73%` | `56.7707` | `18.7996` | `35.16%` | `0.81` |
| Midterm Winner（Huber+T） | `16.9728` | `3.4430` | `5.47%` | `46.5873` | `12.7888` | `28.39%` | `1.27` |
| 消融：外加权 Huber+T | `17.0452` | `3.3483` | `5.73%` | `46.1350` | `11.6409` | `26.82%` | `2.87` |
| 消融：外加权 Welsch+T | `22.3225` | `2.2102` | `4.69%` | `44.0295` | `14.1544` | `29.95%` | `5.07` |
| 消融：Huber+T+PCA 镜像 | `14.0584` | `3.0894` | `2.86%` | `44.5983` | `11.6774` | `27.08%` | `16.51` |
| 消融：+联合校准偏差 ($\lambda=8$) | `14.3680` | `3.0272` | `2.08%` | **`29.4268`** | `6.8828` | **`8.85%`** | `25.22` |
| **Capstone Selected（Agent 冻结）** | **`5.6665`** | **`2.2863`** | **`1.30%`** | `31.3468` | **`6.6329`** | `11.46%` | `50.59` |

**深层数学机理与诚实科学发现（$s$–$\lambda$ 梯度平衡耦合）**：
- 在同分布 ID 上，`Capstone Selected`（Cauchy $s=4\text{m}$ + PCA 镜像 + 联合偏差 $\lambda=8$ + Temporal）全面领先（`5.6665 m` 对比消融 `ablation_joint_bias` 的 `14.3680 m`，单 `collinear_15` 降至 `16.55 m`、`calibration_15` 降至 `4.55 m`）；
- 但在未见极端 OOD 压力集上，较宽的凸 Huber 消融（`ablation_joint_bias`, $s=8\text{m}, \lambda=8$）取得了更低的整体 OOD CEP90（`29.43 m` vs `31.35 m`）与失败率（`8.85%` vs `11.46%`），差异主要集中在反向大偏置场景 `ood_neg_bias_12`（$-4.0\,\text{dBm}$）：`ablation_joint_bias` 仅 **`7.04 m` / 失败率 `1.56%`**，而 `selected` 为 `41.43 m` / `29.69%`（虽仍比 `midterm_winner` 的 `51.52 m` / `100.00%` 失败率大降 `-70.31 pp`）。
- **数学根因**：$-4.0\,\text{dBm}$ 偏移令全部测距整体乘性放大 $10^{+4/(10\times 2.15)} \approx 1.535\times$，$b=0$ 处初始残差普遍达 `20–30 m`，对 `cauchy(s=4m)` 处于 $5s\text{–}7.5s$ 重尾衰减区，导致全部锚点权重整体坍缩；即便有 5 步凸 Huber 预热，$s=4\text{m}$ 的影响函数梯度上界只有 $s=8\text{m}$ 的一半，数据梯度难以拉动未随 $s$ 缩放的 Tikhonov 正则项 $\lambda b = 8b$。这清晰揭示了**重降损失尺度 $s$ 与联合偏差正则 $\lambda$ 的耦合机理**，也指明了后续将正则项改为按尺度归一化或两阶段粗估计 $b$ 的明确改进方向。

### 5.2 按场景分层配对 Bootstrap（2000 次重采样，负值表示结项方案更优）

| 配对比较 | $\Delta$ CEP90 (95% CI) | $\Delta$ CEP50 (95% CI) | $\Delta$ >30m 失败率 (95% CI) |
| --- | ---: | ---: | ---: |
| ID: Selected − Midterm NLS | **`-15.8704 m [-20.0820, -11.5537]`** | `-3.7984 m [-4.5387, -2.8955]` | **`-4.43 pp [-6.51, -2.34]`** |
| ID: Selected − Midterm Winner | **`-11.3063 m [-13.4638, -9.0315]`** | `-1.1567 m [-1.5184, -0.7682]` | **`-4.17 pp [-5.99, -2.34]`** |
| OOD: Selected − Midterm NLS | **`-25.4239 m [-31.2578, -20.7950]`** | `-12.1667 m [-15.3496, -10.3549]` | **`-23.70 pp [-28.12, -19.27]`** |
| OOD: Selected − Midterm Winner | **`-15.2406 m [-20.2012, -10.8376]`** | `-6.1560 m [-8.1941, -4.2240]` | **`-16.93 pp [-21.09, -13.02]`** |

与中期“>30m 失败率差 CI 跨零”不同，结项方案在 ID 与 OOD 上对 Midterm NLS 与 Midterm Winner 的 CEP90、CEP50 及 >30m 失败率改善区间均**严格不跨零**。逐场景上，`collinear_15` 较中期胜出者降低 `-31.85 m`（失败率 `-21.88 pp`），`calibration_15` 降低 `-12.88 m`，未见反向负偏差 `ood_neg_bias_12`（`-4.0 dBm`）>30m 失败率骤降 **`-70.31 pp [-81.25, -59.38]`**；同时洁净场景 `clean_15` 存在 `+0.69 m` 的小幅护栏代价（`1.73 → 2.42 m`，仍在护栏容差内）。

### 5.3 Split Conformal 不确定度校准（名义 90%，校准集 $n=288$）
在 `final_calibration` 上拟合得到常数半径 $\hat{q}_{\text{const}} = 7.4421\,\text{m}$，Fisher 归一化乘子 $\hat{q}_{\text{norm}} = 2.3645$（未校准 $\sqrt{\chi^2_{2,0.9}/2} = 1.5174$）。

| 评测集与方法（Capstone Selected） | 实测覆盖率 | Wilson 95% CI | 平均半径 (m) | 中位半径 (m) | P90 半径 (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ID \| 未校准 Fisher 半径 | `77.60%` | `[73.17%, 81.49%]` | `4.27` | `3.85` | `7.24` |
| ID \| 常数 Split Conformal | `92.97%` | `[89.96%, 95.12%]` | `7.44` | `7.44` | `7.44` |
| **ID \| Fisher 归一化 Split Conformal** | **`93.75%`** | `[90.87%, 95.76%]` | **`6.65`** | `5.99` | `11.28` |
| OOD \| 未校准 Fisher 半径 | `58.85%` | `[53.87%, 63.66%]` | `8.79` | `8.37` | `14.16` |
| OOD \| 常数 Split Conformal | `54.95%` | `[49.95%, 59.85%]` | `7.44` | `7.44` | `7.44` |
| **OOD \| Fisher 归一化 Split Conformal** | **`73.44%`** | `[68.80%, 77.61%]` | **`13.70`** | `13.04` | `22.06` |

结果表明：（1）未校准局部 Fisher 半径严重欠覆盖（ID 仅 `77.60%`）；（2）在同分布 ID 上，Fisher 归一化 Split Conformal 同时实现了**更高边际覆盖率（`93.75%`）与更尖锐半径（均值 `6.65 m`，较常数 Conformal 收窄 `10.6%`，在 `clean_15` 仅 `3.12 m` 却达 `96.88%` 覆盖）**；需明确区分的是，Split Conformal 保证的是混合分布上的**边际覆盖率**而非逐场景条件覆盖率（例如最困难的 `collinear_15` 条件覆盖率为 `85.94%`）；（3）在 OOD 偏移下，常数 Conformal 因无法随几何恶化扩张半径而塌陷至 `54.95%`，Fisher 归一化 Conformal 自动将平均半径由 `6.65 m` 扩张至 `13.70 m` 挽回 `+18.49 pp` 覆盖，但因交换性被打破仍低于名义 `90%`（尤其在 `ood_collinear_bias_15` `53.13%` 与 `ood_neg_bias_12` `54.69%`）。

---

## 六、等预算搜索对照（`final-benchmark-20261212-v2`）

在同一验证集、同一规范化搜索空间（`12,390` 个有效配置）、同一评估预算 $B=10$ 与同一接受护栏下对比四类策略（`coordinate` 采用按步轮询的循环坐标搜索 round-robin，确保首轮覆盖全部活跃坐标家族）：

| 搜索策略 | 评估/采纳 | 验证 CEP90 (m) | ID CEP90 (m) | ID >30m | OOD CEP90 (m) | OOD >30m |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **LangGraph LLM Agent (`api`)** | `9/10` (采纳 5) | **`6.0658`** | **`5.6665`** | **`1.30%`** | **`31.3468`** | **`11.46%`** |
| 零泄露规则诊断 (`diagnostic`) | `10/10` (采纳 3) | `15.2855` | `14.7005` | `2.86%` | `44.9971` | `26.56%` |
| 循环坐标搜索 (`coordinate`, round-robin) | `10/10` (采纳 5) | `15.2836` | `14.7011` | `2.86%` | `44.9971` | `26.56%` |
| 10 种子随机搜索 (`random`, 中位 `[最小, 最大]`) | `10/10` | `7.8991 [5.94, 22.43]` | `9.2991 [5.26, 22.45]` | `2.60%`(均值) | `32.3933 [27.97, 43.34]` | `14.22%`(均值) |

分层配对 Bootstrap（`API − 对照策略`）：
- `API − Diagnostic`：ID **`-9.0341 m [-11.2339, -7.1182]`**，OOD **`-13.6504 m [-16.8900, -10.1154]`**（失败率 `-15.10 pp [-18.23, -11.98]`）；实查逐轮日志可见，`diagnostic` 并非漏检偏差——它在第 4 步已按各切片最大值检出 `|residual_median|/MAD = 2.27` 并提出了 `joint_tikhonov (lambda=8.0)`（验证 CEP90 `15.29 → 12.49 m`），但因其第 1 步先选 `huber`，叠加偏置时总体中位误差由 `2.5245 m` 升至 `2.8201 m`（`+11.7%`）触发了 `+10%` 护栏被拒绝，且单路径贪心规则无法回溯切换 `cauchy`；
- `API − Coordinate (round-robin)`：ID **`-9.0347 m [-11.0707, -7.0992]`**，OOD **`-13.6503 m [-16.9145, -9.8651]`**（失败率 `-15.10 pp [-18.49, -11.98]`）；公允轮询下的循环坐标搜索在前 5 步依次遍历了 `loss_family(huber)`、`init_strategy(multistart_pca_reflect)`、`bias_mode(joint_tikhonov)`、`weight_mode(temporal)`、`loss_scale_m(6.0)`，最终与 `diagnostic` 收敛到几乎完全相同的局部盆地（`huber + s=6m + multistart_pca_reflect + fixed_zero + temporal`）。这深刻揭示了 **`(loss_family, bias_mode)` 之间的非可分耦合势垒**：在 `huber + fixed_zero` 处，单独开启 `joint_tikhonov` 会因凸 Huber 无法充分压制 NLOS 正偏而使 CEP90 退化（第 3 步 `15.86 → 16.65 m`）或中位误差超护栏，而单独切换 `cauchy` 又会因 `calibration_15` 偏差未消而退化（第 9 步 `15.28 → 18.20 m`）；唯独 LLM Agent 在第 1 步依据强负偏度直接选择重降 `cauchy`、第 2 步协同激活 `joint_tikhonov`，一举穿越该非可分势垒；
- `API − Random(中位种子 88006)`：ID **`-2.9428 m [-4.8138, -1.7905]`**（严格优于中位随机种子），OOD **`-0.6474 m [-3.8128, +2.8068]`**（**跨零**，无显著差异）。LLM Agent 在验证集上胜过 **9/10** 个随机种子、ID 上胜过 **8/10** 个、OOD 上胜过 **6/10** 个；随机搜索虽有极少数幸运种子（如 `88004/88007`）能一次跳到完整高维组合取得略低 ID CEP90（`5.26–5.41 m`），但跨种子方差巨大（ID `5.26–22.45 m`，波动超 4 倍）且缺乏可解释的数学因果链。

---

## 七、复现命令与安全红线

```bash
# 1. 运行全套离线单元测试（153 项中期零回归 + 28 项结项测试）
.venv/bin/python -m pytest

# 2. 从已有真实产物离线重建 5 张高 DPI 学术图与结项中文 PDF（不联网、不读取 .env.local）
.venv/bin/python scripts/build_final_report.py \
  --run-id deepseek-final-20261212 \
  --benchmark-id final-benchmark-20261212-v2

# 3. 发起新的真实 DeepSeek API 结项实验（须使用全新 run-id；需 .env.local）
.venv/bin/python scripts/run_final.py --run-id my-new-final --policy api --budget 10 --min-stop 4 --finalize

# 4. 发起新的等预算四策略对照（可 --import-api-run 复用已完成 API run）
.venv/bin/python scripts/run_final_benchmark.py --benchmark-id my-new-bench --import-api-run my-new-final --budget 10 --random-seeds 10
```

**严守研究边界与已知局限**：
1. **物理与建模边界**：本工作为固定物理模型下的合成二维静态定位研究，求解器直接复用固定已知路径损耗指数 $n=2.15$（数学上 $10^{b/(10n)}=e^\gamma$ 仅等价于单参数全局缩放、不泄露单次试次真值，但决定了正则项 $\frac{\lambda}{2}b^2$ 的物理量纲）；不宣称达成 Huawei 真实生产环境 KPI，未覆盖真实多径信道标定、楼层拓扑地图、异构终端独立偏置或移动目标轨迹跟踪；
2. **计算时延代价**：`Capstone Selected` 单次平均求解耗时 `50.59 ms`（对比 Midterm Winner `1.27 ms` 约 `40×`），源于当前对所有试次无条件跑满 5 起点 + 镜像精修；后续可按可观测锚点 PCA 纵横比条件触发镜像多起点，在环绕几何下大幅降本；
3. **统计与运行方差**：真实 LLM API 仅运行单次（`temperature=0`），尚未跨随机种子/多模型统计轨迹方差；`soft_adaptive` 分支（未被冻结方案选中）存在迭代动态权重与多起点静态先验目标的轻微不一致；
4. **证据卫生**：严禁提交 `.env.local`、`.run.lock`、`deliverables/`、`integration-setup/` 或修改已冻结的中期/结项证据目录。
