# Boltz-2 自适应构象采样引擎与 Agent 系统

本仓库基于官方 **[Boltz-2](https://github.com/jwohlwend/boltz)**（`boltz 2.2.1`）派生，并参考 **[ConforMix](https://github.com/drorlab/conformix)**（Twisted Diffusion Sampling / Feynman-Kac SMC）思想，面向单蛋白构象探索与隐秘口袋（Cryptic Pockets）发现构建自适应推理期采样系统。

详细架构设计见 [AGENT_DESIGN.md](AGENT_DESIGN.md)，Boltz-2 集成 ConforMix 采样引擎的技术细节见 [CONFORMIX_INTEGRATION_PLAN.md](CONFORMIX_INTEGRATION_PLAN.md)，开发环境与协作规范见 [AGENTS.md](AGENTS.md)。

---

## 目录结构

```text
boltz-2/
├── src/boltz/               # 官方 Boltz-2 源码（仅 2 个文件、共 +22/-1 行最小侵入补丁）
├── engine/                  # Boltz-2 引导采样引擎（TDS / Direct-x0 / Hybrid + FK-SMC + CLI）
├── perception/              # [Input]  无泄漏结构解剖（DSSP/PAE/pLDDT/ANM/口袋几何）与系综诊断（RMSF/PCA）
├── actions/                 # [Output] 标准化动作协议（JSON Schema）、参数校验、AST 沙盒自定义 CV 与执行器
├── knowledge/               # [Context] 引导物理原理、诊断-动作手册（Playbook）、工作记忆与跨蛋白案例库
├── benchmarks/              # 独立事后评估与可视化（与推理端严格隔离，仅在此处接触实验 Apo/Holo 结构）
├── tests/                   # 各模块单元测试与上游回归测试
└── agent/                   # [待实现] 大模型编排主循环（看懂 → 提出假设 → 调用采样 → 复盘迭代）
```

---

## 已实现功能

### 1. ConforMix 引导采样引擎（`engine/`）
- **最小侵入上游改动**：仅在 `src/boltz/model/modules/transformersv2.py` 开启推理期非重入激活检查点（`use_reentrant=False`），并在 `src/boltz/model/models/boltz2.py` 增加 `compute_trunk_and_conditioning()` 单次 Trunk 缓存入口；官方 `boltz predict` 默认行为保持不变。
- **三种引导模式**（`engine/sampler.py`）：
  - `tds_backprop`：梯度完整穿透 Boltz-2 FP32 去噪网络雅可比 $\frac{\partial \hat{x}_0}{\partial x_t}$；
  - `direct_x0`：仅在 $\hat{x}_0$ 空间自动微分梯度下降，不反传去噪网络（低显存高速初筛）；
  - `hybrid`：集合变量走 `tds_backprop`，同时叠加 Boltz-2 原生防碰撞/立体化学解析势（VDW、手性、共面、键连）。
- **Feynman-Kac SMC 与数值稳定性**（`engine/smc.py`、`engine/sampler.py`）：
  - 实现 ESS 自适应系统重采样（`systematic` / `stratified` / `multinomial`）与未重采样步权重累积；
  - 支持 `gamma_mode`（`boltz2_default` / `always_nonzero`）、`min_noise_var_for_fk` 与 `fk_ll_weight`，避免低噪声步 $1/(2\nu)$ 爆炸及大蛋白高维 `ll_diff` 淹没标量目标势。
- **16 GB 显存友好设计**（`engine/runner.py`）：
  - `TrunkCache` 单蛋白单次前向后跨多组 $\beta$ 与多轮调优复用；
  - Trunk / Diffusion / Confidence 分阶段 CPU-GPU 驻留卸载；
  - 微批切分（`micro_batch_size`）+ 引导窗口外自动 `torch.no_grad()` + 激活检查点（`N=600` 实测反传激活显存从 `1,253 MB` 压缩至 `120 MB`，约 **10.4×**）。
- **内置可微集合变量与物理体检**（`engine/alignment.py`、`engine/context.py`、`engine/cv.py`、`engine/filtering.py`）：
  - 可微加权 Kabsch 对齐 `differentiable_rigid_align`（支持核壳对齐域/度量域分离，通过 `float64` `gradcheck`）；
  - 纯 Python Kabsch-Sander DSSP 二级结构判定与基于 `gemmi` 的零错位外部 `.cif` 坐标加载；
  - 内置 `RMSDCollectiveVariable`、`DomainDistanceCV`、`PocketVolumeProxyCV`、`LiningSoftContactCV` 与 `CustomCVWrapper`；
  - 纯 PyTorch/NumPy 物理体检（CA-CA 断链、C-N 肽键、非键 clash、滑动窗口 pLDDT 降幅，不依赖 `mdtraj` / PyMOL）；
  - 提供命令行入口 `engine/cli.py` 及按需串行加载/卸载 `boltz2_aff.ckpt` 的 `score_affinity()` 工具函数。

### 2. 感知与诊断模块（`perception/` — Input）
严格遵守无泄漏原则，仅消费推理期可得信息：
- **静态与动力学解剖**（`perception/anatomy.py`、`perception/anm.py`、`perception/pocket.py`）：
  - DSSP 二级结构分段、Boltz-2 内生置信度（pLDDT、PAE、PDE、ipTM）与 Affinity 基线摘要；
  - 基于 PAE（无 PAE 时回退空间距离）的层次聚类结构域划分与高 PAE 非对角块识别，自动判断配体位于域内还是域间界面；
  - 纯 NumPy/SciPy 各向异性网络模型（ANM）提取前 `K` 个低频简正模式、协同性（collectivity）、反向耦合刚体块及运动类型分类（`domain_hinge` / `cavity_breathing` / `local_loop`），并注入 `ProteinContext.pae_blocks` 与 `anm_modes`；
  - 配体周围 `0–5 / 5–10 / 10–15 Å` 多圈层画像、Fibonacci 球面射线投射（`ray_cast_pocket`）、纯 NumPy Shrake-Rupley SASA 及 `6–9 Å` 临界 `Cβ-Cβ` 接触对。
- **系综诊断与报告**（`perception/ensemble.py`、`perception/report.py`）：
  - 逐残基 Cα RMSF 热点区间（附配体距离与口袋 RMSF 占比）、距离矩阵 PCA 与 $\beta$-PC1 单调性（Spearman）、PC1 与 ANM 简正模式余弦重合度、目标达成率、物理体检、SMC ESS、口袋演化及规则触发标签 `diagnostic_flags`；
  - 输出结构化 JSON 与面向 LLM 的紧凑 Markdown 报告。

### 3. 标准化动作与安全沙盒（`actions/` — Output）
- **标准化协议**（`actions/schema.py`）：定义强制思考记录 `Rationale(diagnosis, hypothesis, expected_effect)`、Boltz-2 原生旋钮 `BoltzNativeKnobs`、第一层 `SamplingAction`、第二层 `CustomCVPluginSpec` 及 OpenAI/DeepSeek 工具调用兼容的 `get_action_json_schema()`。
- **严格校验器**（`actions/validator.py`）：校验 Rationale 非空、超参安全边界、总样本预算上限、`method` 合法性、残基编号范围、接力 `.cif` 路径有效性及 16 GB 显存软告警。
- **自定义 CV 沙盒**（`actions/sandbox.py`）：AST 静态审计禁止 `import`、危险内置调用与 `__dunder__` 逃逸；在受限命名空间编译 `def custom_cv(coords, ref_coords, ctx):` 并自动校验输出形状、有限值、`autograd.grad` 可微性与单步延迟。
- **动作执行器**（`actions/executor.py`）：将校验后的 `SamplingAction` 编译并执行于 `Boltz2GuidedRunner`，支持复合势、$\beta$ 扫描与接力采样，默认将全原子与 Cα 三维坐标 `.npz`、`.cif` 及元数据完整落盘。

### 4. 领域知识与动态记忆（`knowledge/` — Context）
- **静态物理原理与插件索引**（`knowledge/domain_knowledge.py`）：沉淀 Boltz-2 扩散引导机理、大蛋白 $1/N_{\text{atoms}}$ 梯度缩放规律、5 类构象运动 CV 设计原则及本机 Google 官方科学插件路径索引。
- **诊断—动作决策手册**（`knowledge/playbook.py`）：内置 8 张可自动匹配的规则卡片（`PB01`–`PB08`，覆盖离口袋 RMSF 稀释、多结构域铰链遗漏、物理崩塌、大蛋白欠达标、SMC 退化、PCA 非单调、闭合口袋起手与接力采样时机）。
- **工作记忆与跨蛋白案例库**（`knowledge/memory.py`、`knowledge/case_base.py`、`knowledge/assembler.py`）：
  - `WorkingMemory` 维护单蛋白多轮轨迹表，自动检测重复配置、$\alpha$ 震荡与多轮停滞；
  - `CaseBase` 基于结构指纹余弦相似度召回 Top-K 历史案例（含已验证的 `Q27686` 丙酮酸激酶等种子案例）；
  - `ContextAssembler` 一键拼装发给大模型的完整上下文包。

### 5. 独立基准绘图工具（`benchmarks/`）
- [benchmarks/plotting.py](benchmarks/plotting.py)：参考 `conformix-ethan` 实现，支持直接读取落盘 `.npz` 或 `.cif` 目录，绘制对照实验 Apo/Holo 参考结构的 **Cα RMSD 散点图**（含斜率 `-1` 三角不等式下界与默认预测标记）及 **Cα 距离矩阵 2D PCA 图**，并附独立命令行入口。

---

## 阶段性验证结果

- **自动化测试**：`tests/engine/`、`tests/perception/`、`tests/actions/`、`tests/knowledge/`、`tests/benchmarks/` 与上游 `tests/model/` 共 **33 项测试全部通过**。
- **RTX 4070 Ti SUPER（16 GB VRAM）实测**：
  - 显存占用：117 aa 单蛋白 ~`1.18 GB`；384 aa 蛋白-配体复合物 ~`1.82 GB`；499 aa（3,808 原子，`micro_batch_size=2`）峰值仅 `2.45 GB`。
  - **Q27686（499 aa，丙酮酸激酶 `1pkl` ↔ `3hqp`）无泄漏验证**：仅输入纯序列与 MSA，Boltz-2 默认预测落在 apo 态（`to 1pkl = 0.71 Å`，`to 3hqp = 4.21 Å`）；以 `RMSDCollectiveVariable(structured_only=True)` 扫描 $\beta \in [0.0, 6.0]$ 后，采样轨迹沿斜率 `-1` 构象转变线直抵 holo 态（`beta=3.0–4.0` 最优构象 `to 3hqp = 1.00 Å`，几何通过率 `80%–100%`），距离矩阵 PCA 的 PC1 单轴解释 `83.5%` 方差，且采样 PC1 与 `perception` 仅凭默认预测算出的 ANM Mode 1 余弦重合度高达 **`0.870`**。

---

## 快速开始

### 1. 激活环境并运行测试
```bash
source /home/ethan/boltz-2/.venv/bin/activate
PYTHONPATH=/home/ethan/boltz-2 pytest -v tests/engine/ tests/perception/ tests/actions/ tests/knowledge/ tests/benchmarks/ tests/model/
```

### 2. 运行单蛋白引导采样（CLI）
```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890

PYTHONPATH=/home/ethan/boltz-2 python -m engine.cli examples/prot_no_msa.yaml \
  --out_dir ./guided_runs/prot_demo \
  --mode hybrid \
  --betas 0.0,2.0,4.0 \
  --num_particles 5 \
  --sampling_steps 100 \
  --alpha 15.0
```

### 3. 绘制对照实验结构的 RMSD 与 PCA 图
```bash
PYTHONPATH=/home/ethan/boltz-2 python -m benchmarks.plotting \
  --npz ./guided_runs/round_01/ensemble_coords.npz \
  --fasta ./input.fasta \
  --ref ./apo.cif:B \
  --ref ./holo.cif:P \
  --system_id Q27686 \
  --out_dir ./benchmark_plots
```

---

## 待完善的方向

1. **Agent 编排主循环（`agent/`）**：
   - 接入推理/文本模型接口（如 DeepSeek API），实现 `perception → knowledge.ContextAssembler → LLM (tool call / JSON) → actions.ActionExecutor → WorkingMemory` 的自动化多轮闭环；
   - 实现并对比两种停止判据：先在带事后评估反馈的对照调试模式下验证策略收敛，再过渡到完全无监督闭环（依据口袋体积/SASA 展开、ANM/PAE 主轴覆盖、物理通过率与 Affinity 变化自动收敛停止）。
2. **多体系系统化基准评测（`benchmarks/`）**：
   - 补齐 `crypticpockets`、`domainmotion`、`foldswitching`、`membranetransporters` 批量评测脚本与数据集清单；
   - 增加口袋核壳 RMSD（以二级结构骨架对齐、仅度量口袋残基 RMSD）、口袋体积/SASA 变化曲线及与基线无引导采样 / 固定参数 ConforMix 的定量对比报告。
3. **Binding Affinity 闭环集成与实测验收**：
   - 在真实蛋白-配体隐秘口袋体系上完成 `engine.score_affinity()`（串行加载/卸载 `boltz2_aff.ckpt`）的端到端 GPU 验收，并将 `affinity_pred_value` / `affinity_probability_binary` 随 $\beta$ 的演化接入 `perception` 诊断与 `knowledge` 决策规则。
4. **扩展 Boltz-2 原生条件旋钮与复杂体系支持**：
   - 支持在多轮调优中动态切换 Boltz-2 Method Conditioning（X-ray / NMR / MD）与 Contact/Pocket Constraints（触发轻量 `TrunkCache` 重建）；
   - 补充跨膜转运双门控、折叠切换等任务型复合 CV 模板，并开展多链复合物与核壳分离 RMSD 的真实 GPU 基准验证。
5. **可选多模态渲染辅助通道**：
   - 封装无头 PyMOL / Py3Dmol 固定视角渲染脚本（按 RMSF、PAE、配体距离着色），用于人工复盘或后续扩展多模态视觉模型输入。

---

## 致谢与许可

- 本项目基于 [Boltz-2](https://github.com/jwohlwend/boltz)（MIT License）开发，核心引导采样方法参考 [ConforMix](https://github.com/drorlab/conformix) 与 [TDS](https://arxiv.org/abs/2306.17775)。
- 原始仓库许可证见 [LICENSE](LICENSE)。
