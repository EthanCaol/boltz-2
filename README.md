# Boltz-2 自适应构象采样引擎与 LLM Agent 系统

本仓库基于官方 **[Boltz-2](https://github.com/jwohlwend/boltz)**（`boltz 2.2.1`）派生，并参考 **[ConforMix](https://github.com/drorlab/conformix)**（Twisted Diffusion Sampling / Feynman-Kac SMC）思想，面向单蛋白构象探索与隐秘口袋（Cryptic Pockets）发现构建**完全零泄漏、由 LLM 从第一性原理自主设计蛋白专属可微势函数**的自适应采样系统。

详细架构设计见 [AGENT_DESIGN.md](AGENT_DESIGN.md)，实现细节与显存/调参基线见 [ARCH.md](ARCH.md)，Boltz-2 集成 ConforMix 方案见 [CONFORMIX_INTEGRATION_PLAN.md](CONFORMIX_INTEGRATION_PLAN.md)，开发规范见 [AGENTS.md](AGENTS.md)。

---

## 目录结构

```text
boltz-2/
├── src/boltz/               # 官方 Boltz-2 源码（仅 2 个文件、共 +22/-1 行最小侵入补丁）
├── engine/                  # Boltz-2 引导采样引擎（TDS / Direct-x0 / Hybrid + FK-SMC + 默认 RMSD + CustomCVWrapper）
├── perception/              # [Input]  无泄漏结构解剖（DSSP/PAE/Fiedler 谱叶瓣/集体 ANM/口袋几何）与系综诊断
├── actions/                 # [Output] JSON Schema 动作协议、参数与窗口校验、AST + SE(3) + Autograd 沙盒与执行器
├── knowledge/               # [Context] 第一性原理引导物理、无偏置 Playbook、工作记忆与案例库
├── custom_cvs/              # LLM 针对各蛋白独立设计的可微集合变量源码仓库（按 <target_id>/round_XX_*.py 归档）
├── agent/                   # OpenAI/DeepSeek 兼容 LLM 编排主循环（诊断 → 设计 CV → 沙盒自愈 → 采样 → 迭代）
├── benchmarks/              # 独立事后评估与对比基准（全局/核壳口袋 RMSD、距离矩阵 PCA、基线公平对比）
└── tests/                   # 各模块单元测试（43 项 CPU 自动化测试）与上游回归测试
```

---

## 核心特性

### 1. 极简内置 CV + 蛋白专属 `custom_cv` 自主设计（`engine/` + `custom_cvs/`）
- **最小侵入上游改动**：仅在 `src/boltz/model/modules/transformersv2.py` 开启推理期非重入激活检查点（`use_reentrant=False`），并在 `src/boltz/model/models/boltz2.py` 增加 `compute_trunk_and_conditioning()` 单次 Trunk 缓存入口。
- **仅保留默认 RMSD 内置势**：`engine/cv.py` 移除了所有预置专用启发式 CV（不向模型泄漏 `lining_contact` 等先验公式），仅保留 `RMSDCollectiveVariable` 与 `CustomCVWrapper`，强制让 LLM 根据具体蛋白解剖结构从第一性原理编写可微 PyTorch 集合变量 `def custom_cv(coords, ref_coords, ctx) -> Float[B]`；`ProteinContext` 同时暴露主链 `n_idx`、`ca_idx`、`c_idx`、`o_idx`、`cb_idx` 与 `residue_backbone_indices()`，支持自定义氢键/二级结构/二面角/铰链/空腔几何势函数。
- **蛋白专属 CV 仓库**（`custom_cvs/`）：每轮通过沙盒审计的 LLM 势函数自动归档至 `custom_cvs/<target_id>/round_XX_<cv_name>.py` 与 `index.json`，附带完整 Rationale、校验指标与采样诊断摘要，可直接重载复用。
- **16 GB 显存友好引擎**：`TrunkCache` 跨多组 $\beta$ 与多轮复用，并支持 `rebuild_trunk_for_method()` 在 **`~3.1 s`** 内动态切换 X-ray / Solution NMR / MD 条件先验（按方法缓存复用，并自动在新方法下重算基准 `ref_plddt` 以避免 NMR/MD 先验天然较低 pLDDT 触发误报）；Trunk / Diffusion / Confidence 四阶段显存驻留卸载；微批切分与非重入检查点（`N=600` 反传激活显存压缩 **10.4×**）；提供单次加载 `boltz2_aff.ckpt` 串行批量打分的 `score_affinity()` / `score_affinity_batch()`（自动为 FASTA 蛋白-配体输入补齐 `AffinityInfo` 与 RDKit 分子量）。

### 2. 无泄漏感知诊断（`perception/` — Input）
- **静态与动力学解剖**（`perception/anatomy.py`、`perception/anm.py`、`perception/pocket.py`）：
  - 纯 Python Kabsch-Sander DSSP 二级结构分段、Boltz-2 内生置信度（pLDDT、PAE、PDE、ipTM）与 Affinity 基线；
  - **PAE 层次聚类 + Fiedler 谱二分几何叶瓣检测**：基于 Cα 接触图归一化拉普拉斯算子（`lambda2 < 0.030, ncut < 0.12`），即使在 Boltz-2 高置信闭合态下也能精准识别双叶结构域（含不连续多段叶瓣）与跨叶裂隙配体（`inter_lobe_cleft`），同时避免误判单域球蛋白；
  - **集体 ANM 过滤**：自动降权末端/单点尖峰伪模态（`collectivity < 0.05`），使真正的集体空腔呼吸与结构域铰链模态上浮，并注入 `ctx.anm_modes` 与 `ctx.geometric_lobes`；
  - 配体周围 `0–5 / 5–10 / 10–15 Å` 多圈层画像（含精确内壁残基号）、Fibonacci 球面射线投射（`ray_cast`）、纯 NumPy Shrake-Rupley SASA 与临界 `6–9 Å` `Cβ-Cβ` 对；**无配体纯 Apo 蛋白自动启用 `detect_apo_cavities()` 三维网格 + 32 射线包埋度聚类空腔探测**（~0.7s 检出 Top-3 潜在结合腔并自动回填 `ctx.lining_idx`）。
- **系综诊断**（`perception/ensemble.py`、`perception/report.py`）：
  - 逐残基 Cα RMSF 热点与口袋占比、距离矩阵 PCA 与 $\beta$-PC1 单调性（Spearman）、PC1-ANM 重合度、目标达成率、物理体检（断链/肽键/clash/pLDDT 降幅）、SMC ESS、口袋演化，以及**逐 $\beta$ 细粒度诊断表**（每个 $\beta$ 对应的通过率、`complex_plddt`、`ligand_iptm`/`iptm`、射线投射口袋开放度 `openness_by_beta`，开启 `--score_affinity` 时自动扩展 `Aff Prob` 与 `Aff Val` 亲和力演化列），内置**断裂/数值爆炸离群粒子自动隔离**（RMSF/PCA/ANM/口袋演化不被个别断裂粒子污染，同时在 `physical_health` 如实汇总全样本健康度），方便 LLM 在次轮精准聚焦高质量构象分支。
- **温和 SMC 权重截断与单步漂移保护**（`engine/smc.py`、`engine/sampler.py`、`engine/config.py`）：
  - `fk_log_g_clip`（默认 `2.5`）对去中心化 `log_G` 增量做对称截断，消除高噪声早期步能量尖峰引起的 `min_ess≈1.0` 单分支克隆退化；
  - `max_step_drift_rms`（默认 `25.0 Å`，每步动态限幅 `min(0.5 * t_hat + 2.0, max_step_drift_rms)`）在保持精确梯度方向的前提下彻底杜绝高噪声步 `dt_pos * alpha * grad` 引发的千埃级数值爆炸。

### 3. 安全沙盒与 LLM 闭环编排（`actions/` + `knowledge/` + `agent/`）
- **四重自定义 CV 沙盒**（`actions/sandbox.py` + `engine/cv.py`）：
  1. AST 静态安全审计（禁 `import`、危险内置函数、`__dunder__` 属性访问）；
  2. 输出形状 `(B,)`、有限值与 `autograd.grad` 端到端可微性校验；
  3. **自动 SE(3) 刚体旋转/平移不变性检测**（拦截因 Boltz-2 逐步 SE(3) 增强导致的坐标系错位/符号翻转）；
  4. 单步延迟与参考态 `ref_cv_value` 自动计算。
- **引导窗口与参数校验**（`actions/validator.py`）：校验强制 `Rationale`、超参安全范围、有效引导窗口宽度（`tstart - tstop >= 5`）及 `beta_values` 与势能形式一致性。
- **LLM 闭环与自愈重试**（`agent/llm_client.py`、`agent/orchestrator.py`、`agent/prompts.py`）：
  - 默认兼容本地 OpenAI 网关（如 `http://127.0.0.1:3425/v1`，自动绕过本地 `HTTP_PROXY`，宽容解析 Tool Calling JSON，支持字符串布尔安全解析、`429/5xx` 传输层指数退避重试、推理模型 `max_tokens=16384` 与 `finish_reason == "length"` 自动降档防截断，以及次轮异常时的已完成轮次优雅保留）；
  - 校验/沙盒报错自动回喂 LLM 修正；首轮隐藏 `stop` 字段并内置无泄漏**双向探索原则**（同时扫闭合与张开 `beta_values`）；
  - **动态方法先验 + 接力采样 + 跨蛋白自动经验沉淀**：`ActionExecutor` 自动缓存并切换 `native_knobs.method`（`"x-ray diffraction"` / `"solution nmr"` / `"md"`）；`WorkingMemory` 自动向次轮暴露每档 $\beta$ 最高 pLDDT 且通过过滤的 `.cif` 路径支持 `relay_ref_cif` 接力；高质量零泄漏轮次（`pass_rate >= 0.85`、`PC1_beta_spearman >= 0.75`、无崩塌标志）经 `distill_case_from_round()` 自动沉淀至 `custom_cvs/case_base.json`（检索时按蛋白前缀严格自排除防泄漏）；
  - **可选结合亲和力闭环反馈（`--score_affinity`）**：针对蛋白-配体复合物，首轮前自动计算默认态 `affinity_baseline`，每轮结束按各 $\beta$ 挑选最优通过过滤的代表构象，经 `runner.score_affinity_for_cache()` 安全卸载结构模型并单次加载 `boltz2_aff.ckpt` 串行打分，将 `Aff Prob` / `Aff Val` 直接注入次轮提示词指导构象筛选。

- **独立事后评测与批量基准套件（`benchmarks/`）**
  - [benchmarks/plotting.py](benchmarks/plotting.py)：全局 Cα RMSD 散点图与距离矩阵 2D PCA 图（内置 mmCIF `auth_asym_id`/`label_asym_id` 错位自动序列校准）；
  - [benchmarks/evaluate_cryptic.py](benchmarks/evaluate_cryptic.py)：支持 **核壳口袋 Cα RMSD**（以 `DSSP(H/E) \ pocket` 刚性骨架对齐，仅度量实验配体 5 Å 内口袋残基 RMSD）三联图评测；
  - [benchmarks/compare_p19491_baselines.py](benchmarks/compare_p19491_baselines.py)、[benchmarks/run_cryptic_suite.py](benchmarks/run_cryptic_suite.py) 与 [benchmarks/aggregate_leaderboard.py](benchmarks/aggregate_leaderboard.py)：多蛋白全自动零泄漏批量评测与聚合统计套件，同 `TrunkCache` 下对比无引导 Boltz-2、默认 RMSD、参考 `lining_contact` 与 LLM 自主 CV 并自动输出跨体系均值/中位数/胜率与对比图；
  - [benchmarks/evaluate_conformations.py](benchmarks/evaluate_conformations.py) & [benchmarks/run_two_state_suite.py](benchmarks/run_two_state_suite.py)：面向膜转运蛋白（IF↔OF）、折叠转换（Fold-switching）与无配体两态体系的通用零泄漏批量对比与事后两态 RMSD / PCA 评测工具。

---

## 阶段性实测结果（RTX 4070 Ti SUPER 16 GB，完全零泄漏推理）

- **自动化测试**：`43/43` 项单元测试全部通过（CPU 3.9s）；`rebuild_trunk_for_method()` 在 GPU 上验证通过（`x-ray → solution nmr / md` 切换仅耗时 **`3.1 s`**，潜变量 `mean|Δs|=22.15 / 16.69`、`mean|Δz|=7.49`，自动重算 `ref_plddt` 并在 `P62593_apo_v2` 端到端实测通过）。
- **大蛋白结构域铰链 — Q27686（499 aa 丙酮酸激酶，`1pkl` ↔ `3hqp`）**：
  - 仅输入序列 + MSA，峰值显存 `2.45 GB`；默认 RMSD 沿斜率 `-1` 轨迹从 Apo（`0.71 Å`）直抵 Holo（`1.00 Å`），PC1 解释 `83.5%` 方差，与无泄漏 ANM Mode 1 重合度 **`0.870`**。
- **10 蛋白多元隐秘口袋零泄漏基准榜单（同 `TrunkCache` 对比：无引导 vs 默认 RMSD vs 参考 `lining_contact` vs LLM 自主 CV）**：

| 体系 | 类型 / 规模 | 实验间距（全局 / 口袋） | 需发现的替代态 | Unguided Boltz-2 | Default RMSD (SS) | Ref `lining_contact` | **LLM 自主设计 CV** | LLM 设计的专属 CV 源码 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **`P19491`** | GluR2 双叶蛤壳 (263 aa) | `1.92 / 1.73 Å` | Apo (`1my1_C`) | 全局均值 `1.19 Å` (`40%`) | `0.52 / 0.40 Å` (`93%`) | `0.78 / 0.66 Å` (`73%`) | **`0.36 / 0.27 Å` (`100%`, pass `100%`)** | [inter_lobe_cleft_gate.py](custom_cvs/P19491_v3/round_01_inter_lobe_cleft_gate.py) |
| **`P62593`** | TEM-1 单域变构口袋 (263 aa) | `0.92 / 1.76 Å` | Apo (`1jwp_A`) | 口袋最小 `0.29 Å` (`13%`) | `0.32 Å` (`33%`, 离路径畸变) | `0.84 Å` (`6.7%`, 失败) | **`0.23 / 0.27 Å` (`pass 100%`; `v1: 50%` 命中)** | [pocket_rim_gate_distance.py](custom_cvs/P62593_aff/round_01_pocket_rim_gate_distance.py) |
| **`P69441`** | 腺苷酸激酶 3 域 (214 aa) | `6.92 / 6.31 Å` | Apo (`4ake_B`) + Holo (`1ank_B`) | Apo `2.36 Å` / Holo `0.68 Å` | Apo `5.12 Å` / Holo `0.65 Å` | Apo `4.74 Å` / Holo `0.66 Å` | **3 轮接力：Apo `1.52 / 1.44 Å` & Holo `0.60 / 0.45 Å`（零 clash/断链，全面领先三基线）** | [core_anchored_lid_nmp_breathing.py](custom_cvs/P69441_relay/round_03_core_anchored_lid_nmp_breathing.py) |
| **`P0AEX9`** | MBP 双叶铰链 (370 aa) | `3.08 / 3.70 Å` | Holo (`1fqc_A`) | Holo 全局 `0.54 Å` | Holo 全局 `0.48 Å` | Holo 全局 `1.11 Å` (失败) | **Holo 全局 `0.60 Å` / 口袋 `0.48 Å` (`PC1=1.0`, pass `95%`)** | [inter_lobe_hinge_gape.py](custom_cvs/P0AEX9/round_01_inter_lobe_hinge_gape.py) |
| **`Q16539`** | p38α MAPK DFG-out (360 aa) | `1.50 / 1.48 Å` | Holo (`3hl7_A`) | `1.05 / 1.25 Å` (pass `87%`) | `1.06 / 1.07 Å` (pass `73%`) | `1.16 / 1.32 Å` (pass `80%`) | **`1.06 / 1.32 Å` (pass `100%`, 优于 `lining_contact`)** | [interlobe_cleft_gape_v2.py](custom_cvs/Q16539/round_02_interlobe_cleft_gape_v2.py) |
| **`P79345`** | NPC2 β-三明治空腔 (130 aa) | `1.12 / 1.56 Å` | Apo (`1nep_A`) | `1.04 / 1.39 Å` (pass `100%`) | `1.02 / 1.35 Å` (pass `100%`) | `1.02 / 1.37 Å` (pass `100%`) | **`1.00 / 1.28 Å` (pass `100%`, 全面领先三基线)** | [cleft_aperture_cb_pairmean.py](custom_cvs/P79345/round_01_cleft_aperture_cb_pairmean.py) |
| **`P26281`** | HPPK 催化环门控 (158 aa) | `1.85 / 3.24 Å` | Holo (`3ip0_A`) | `3.87 / 5.19 Å` (卡死) | `0.66 / 0.77 Å` (pass `67%`) | `0.87 / 0.71 Å` (pass `100%`) | **`0.50 / 0.52 Å` (pass `93%`, 误差缩减 10×)** | [pocket_shell_cb_ratio.py](custom_cvs/P26281/round_01_pocket_shell_cb_ratio.py) |
| **`P08581`** | c-Met 酪氨酸激酶 (314 aa) | `1.98 / 1.98 Å` | Apo (`1r1w_A`) | `1.74 / 1.80 Å` (pass `67%`) | `1.76 / 1.63 Å` (pass `93%`) | `1.73 / 1.78 Å` (pass `87%`) | **全局 `1.70 Å` (pass `85%`, 全局优于三基线)** | [interlobe_cleft_width_delta.py](custom_cvs/P08581/round_01_interlobe_cleft_width_delta.py) |
| **`P02787`** | 转铁蛋白 N-lobe 双叶 (327 aa) | `6.70 / 6.13 Å` | Holo (`1ryo_A`) | `0.68 / 0.39 Å` (`67%`, pass `73%`) | `0.68 / 0.37 Å` (`100%`, 均值 `0.76 Å`) | `0.62 / 0.37 Å` (`80%`, 均值 `1.02 Å`) | **`0.58 / 0.34 Å` (`100%`, 均值 `0.69 Å`, 全面领先三基线)** | [hinge_rotation_frame.py](custom_cvs/P02787/round_02_hinge_rotation_frame.py) |
| **`P0A8V6`** | FadR 四螺旋束口袋 (243 aa) | `1.66 / 1.61 Å` | Holo (`1h9g_A`) | `1.24 / 0.77 Å` (`7%`, pass `60%`) | `1.64 / 1.14 Å` (`0%`, pass `40%`) | `1.09 / 0.98 Å` (`0%`, pass `80%`) | **`1.03 / 0.74 Å` (`50%` 命中 `<1Å`, 全面领先三基线)** | [four_helix_pocket_gape_signed_a.py](custom_cvs/P0A8V6/round_02_four_helix_pocket_gape_signed_a.py) |

> **10 蛋白同 `TrunkCache` 聚合统计（`benchmarks/aggregate_leaderboard.py`）**：
>
> | 方法（10 个跨架构隐秘口袋体系） | 全局替代态最小 RMSD（均值 / 中位数） | 核壳口袋替代态最小 RMSD（均值 / 中位数） | 平均物理通过率 | LLM 胜率（全局） |
> | :--- | :---: | :---: | :---: | :---: |
> | Unguided Boltz-2 (`alpha=0`) | `1.310 / 1.040 Å` | `1.501 / 1.248 Å` | `88.0%` | `7/10` |
> | Default RMSD (`structured_only=True`) | `1.304 / 0.849 Å` | `1.304 / 1.074 Å` | `85.3%` | `8/10` |
> | Ref `lining_contact` (`conformix-ethan`) | `1.312 / 1.053 Å` | `1.368 / 0.977 Å` | `94.0%` | **`9/10`** |
> | **零泄漏 LLM 自主设计 CV** | **`0.859 / 0.799 Å`（−34.5%）** | **`0.881 / 0.743 Å`（−35.6%）** | **`92.3%`** | — |
>
> **核心结论**：在 10 个跨架构隐秘口袋体系（覆盖双叶蛤壳、单域变构口袋、三域大尺度开合、β-三明治空腔、催化环门控、四螺旋束脂肪酸结合腔与酪氨酸/MAPK 激酶）上，零泄漏 LLM Agent 将替代态平均全局 RMSD 与核壳口袋 RMSD 分别压缩至亚埃级 **`0.859 Å`**（较三基线均下降 **~34.5%**）与 **`0.881 Å`**（较 `Ref lining_contact` 下降 **35.6%**、较 Unguided 下降 **41.3%**），同时保持 **`92.3%`** 高物理通过率；高质量零泄漏轮次已自动蒸馏沉淀至 [custom_cvs/case_base.json](custom_cvs/case_base.json)。
>
> - **多轮接力采样实测亮点（`P69441_relay`，3 轮零重试）**：第 2 轮 [round_02_pocket_cleft_lid_nmp_open.py](custom_cvs/P69441_relay/round_02_pocket_cleft_lid_nmp_open.py) 在闭合端触达 Holo `0.602 Å` 全局 / `0.448 Å` 口袋；第 3 轮 LLM 诊断出 19 残基锚点梯度不均并主动改用全 CORE（133 残基）锚定 + `relay_ref_cif` 锚定第 2 轮 $\beta=4.5$ 构象，[round_03_core_anchored_lid_nmp_breathing.py](custom_cvs/P69441_relay/round_03_core_anchored_lid_nmp_breathing.py) 在 **0% clash、0% 断链** 下将 `6.92 Å` 大尺度开合的开放 Apo 误差一举推进至全局 **`1.519 Å`** / 口袋 **`1.435 Å`**（较 `Ref lining_contact` 的 `4.74 Å` 领先 **3.1×**，较 2 轮无接力的 `2.63 Å` 再降 `1.1 Å`）。

- **Binding Affinity 闭环反馈 GPU 实测（`P62593_aff`，`--score_affinity` 全自动 2 轮）**：
  - 基线态默认亲和力 `Aff Prob=0.254`（`Aff Val=1.684`）；第 1 轮 LLM 设计 [round_01_pocket_rim_gate_distance.py](custom_cvs/P62593_aff/round_01_pocket_rim_gate_distance.py) 达到 **`100%` 物理通过率**、`PC1_beta_monotonicity=1.0`，并在事后评估中将 TEM-1 Apo 发现精度刷新至全局 **`0.230 Å`**、核壳口袋 **`0.272 Å`**（领先固定 `lining_contact` 的 `0.841 Å` 达 **3.1×**）；
  - 第 2 轮 LLM 结合各 $\beta$ 亲和力演化与 `under_achieved_beta` 诊断，自主升级为盖板-侧壁卡尺 [round_02_pocket_lid_wall_caliper.py](custom_cvs/P62593_aff/round_02_pocket_lid_wall_caliper.py)，全 $\beta$ 达成率提升至 **`0.97–1.01`**、`PC1=69.4%`、`pass_rate=100%`，且 `Aff Prob` 清晰区分高亲和力 Holo 态（`β=-1.5: 0.255, ipTM=0.923`）与过度扩张态（`β=+1.5: 0.214`）。
- **纯 Apo（无配体）端到端闭环 + 动态 `solution nmr` 校准实测（`P62593_apo_v2`，纯序列 `1jwp.fasta`，3 轮零重试）**：
  - `detect_apo_cavities()` 在无配体条件下自动检出 376 Å³ 催化空腔并回填 `ctx.lining_idx`；第 1 轮（X-ray 先验）高置信 Apo 态僵硬（`rmsf=0.22 Å`）；
  - 第 2 轮 LLM 主动将 `native_knobs.method` 切换至 `"solution nmr"` 并设计 [round_02_anm_mode2_hinge_amplitude.py](custom_cvs/P62593_apo_v2/round_02_anm_mode2_hinge_amplitude.py)：借助校准后的 NMR `ref_plddt`，系统以 **`85%` 物理通过率、零告警** 突破僵硬 X-ray 势阱，将纯 Apo 全局 RMSF 提升 **7.3×**（`0.22 → 1.61 Å`）、`PC1=70.7%`（`Spearman=1.0`）、空腔开放度单调跨越 `0.041 → 0.303` 并自动蒸馏入 [custom_cvs/case_base.json](custom_cvs/case_base.json)（同时印证无配体 `1jwp` 中默认检出的是天然活性位点腔而非零体积疏水 H11/H12 纯隐秘变构位点）。
- **跨构象家族零泄漏泛化实测（纯蛋白一级序列、无配体、无实验构象，同 `TrunkCache` 对比）**：
  - **MFS 交替通道膜转运蛋白 — `mdfA`（387 aa 12 跨膜螺旋，实验 IF `6vs1_A` ↔ OF `6gv1_A` 间距 `4.58 Å`）**：
    - Boltz-2 默认预测完全锁死在 IF 态（对 IF `1.00 Å` / 对 OF `4.16 Å`），Unguided Boltz-2 同样卡死（OF 最小 `4.15 Å`）；
    - 零泄漏 LLM Agent（`mdfA_transporter_v2`）首轮自主设计 [round_01_anm1_rocker_switch_amplitude.py](custom_cvs/mdfA_transporter_v2/round_01_anm1_rocker_switch_amplitude.py)（`pass=96.7%`）将 OF 误差直降至 **`1.249 Å`**，次轮接力升级为无配体空腔内壁扩张势 [round_02_pocket_lining_spread.py](custom_cvs/mdfA_transporter_v2/round_02_pocket_lining_spread.py) 并双向扫描，将 OF 误差推进至亚埃级 **`0.754 Å`**（最优分支均值 **`1.153 Å`**，同时优于 Default RMSD 的 `0.765 Å` / `1.257 Å`），IF 端亦达 **`0.816 Å`**；且高质量轮次已自动蒸馏写入 [custom_cvs/case_base.json](custom_cvs/case_base.json)；
  - **变构折叠转换蛋白 — `fs_4zrb`（123 aa，`4zrb_C` ↔ `4zrb_H`，`5.05 Å`）**：
    - 该体系涉及跨拓扑二级结构重排（能垒远高于刚体铰链/口袋开合），Unguided（`5.12 Å`）、Default RMSD（`4.98 Å`）与 LLM R2 [round_02_pocket_cleft_width.py](custom_cvs/fs_4zrb/round_02_pocket_cleft_width.py)（`5.03 Å`, `pass=100%`）均未跨越二级结构折叠转换能垒；同时首轮实验暴露并促成修复了高噪声步单步漂移爆炸问题（`max_step_drift_rms=25.0`），为后续面向二级结构重排的专用势函数（如螺旋/折叠氢键接触图 CV）指明了方向。

---

## 快速开始

### 1. 激活环境并运行测试
```bash
source /home/ethan/boltz-2/.venv/bin/activate
/home/ethan/boltz-2/.venv/bin/python -m pytest -v tests/engine tests/perception tests/actions tests/knowledge tests/benchmarks tests/agent
```

### 2. 运行零泄漏 LLM 自适应采样 Agent（CLI）
```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=127.0.0.1,localhost

/home/ethan/boltz-2/.venv/bin/python -m agent.cli \
  /path/to/target.fasta \
  --target_id P62593 \
  --out_dir ./agent_runs/P62593 \
  --custom_cv_root ./custom_cvs \
  --base_url http://127.0.0.1:3425/v1 \
  --api_key magpie \
  --model group/deepseek-flash \
  --max_rounds 3 \
  --sampling_steps 40 \
  --num_particles 5 \
  --use_msa_server
```

### 3. 事后对照实验 Apo/Holo 评测
```bash
/home/ethan/boltz-2/.venv/bin/python -m benchmarks.evaluate_cryptic \
  --run_dir ./agent_runs/P62593 \
  --input_fasta /path/to/1pzo.fasta \
  --apo_cif /path/to/1jwp.cif --apo_chain A \
  --holo_cif /path/to/1pzo.cif --holo_chain A \
  --ligand_name CBT
```

---

## 持续迭代路线图

1. **二级结构重排（Fold-Switching）专用引导原语**：针对 `fs_4zrb` 等变构折叠转换蛋白，在 `ProteinContext` 中暴露残基骨架 `N/O` 氢键原子索引或 `ss_prob` 特征，帮助 LLM 设计可驱动 $\alpha\leftrightarrow\beta$ 局部二级结构重排的可微集合变量。
2. **多目标与亲和力联合优化闭环**：结合 `--score_affinity` 闭环亲和力打分与多蛋白自动化 `CaseBase` 蒸馏，在纯 Apo 盲开隐秘口袋后自动引入候选小分子对接/亲和力重排。
3. **大规模自动化基准扩展**：依托 [run_cryptic_suite.py](benchmarks/run_cryptic_suite.py) 与 [run_two_state_suite.py](benchmarks/run_two_state_suite.py) 继续扩展至全量 `crypticpockets`（34 体系）与 `membranetransporters`（15 体系）系统统计分析。

---

## 致谢与许可

- 本项目基于 [Boltz-2](https://github.com/jwohlwend/boltz)（MIT License）开发，核心引导采样方法参考 [ConforMix](https://github.com/drorlab/conformix) 与 [TDS](https://arxiv.org/abs/2306.17775)。
- 原始仓库许可证见 [LICENSE](LICENSE)。
