# 基于 Boltz-2 的单蛋白自适应采样 Agent 设计方案（Input / Output / Context）

针对每个蛋白单独进行推理阶段自适应构象采样调优时，核心工程与科学问题在于：大模型无法直接读懂原始 `.cif` 三维原子坐标文件。本方案以 **Boltz-2** 为扩散基座，围绕 **Input（感知与诊断）**、**Output（标准化动作接口）** 和 **Context（领域知识与经验库）** 三个模块，将三维蛋白质结构与采样系综翻译为大模型可理解的结构化诊断信息，并通过受限、可校验的标准化接口完成闭环调优。

---

## 一、模型的 Input：让大模型“看懂”蛋白质模型与采样结果

所谓“看懂”，本质是提供一组感知与诊断工具（Perception Tools），将 3D 原子结构、Boltz-2 模型内生输出与采样系综压缩为结构化定量报告（如后续接入视觉模型，再配合多视角渲染图作为辅助）。Input 工具分为以下三部分。

### 1. 静态与动力学解剖（看懂初始 Boltz-2 默认预测）

在首轮采样前对初始预测结构进行“体检”，明确蛋白骨架、口袋状态与潜在运动自由度：

- **拓扑与结构域画像**：DSSP 二级结构分段（螺旋、折叠、环区的残基起止位置）、结构域划分，以及配体位于单个结构域内部还是结构域界面上。
- **Boltz-2 模型内生信号**：
  - 提取默认预测输出的 per-residue pLDDT、PAE（Predicted Aligned Error）矩阵、PDE 矩阵与 ipTM。PAE 矩阵的非对角高值块反映结构域之间的相对运动自由度（例如大尺度铰链闭合中的远端结构域）；低 pLDDT 区域标示局部柔性环区。将 PAE 聚成块摘要提供给模型，用于识别大尺度运动区域。
  - 利用 Boltz-2 原生的 **Binding Affinity 双头输出**（`affinity_pred_value` 与 `affinity_probability_binary`），建立蛋白-配体初始结合适配度基线。
- **低成本物理先验（弹性网络模型 ANM/ENM）**：对初始结构运行各向异性网络模型（Anisotropic Network Model），提取前 3–5 个最低频简正模式下位移幅度最大的残基区间和协同运动区块，直接反映该蛋白在力学结构上最容易发生的集体运动类型（局部环摆动、空腔呼吸或结构域铰链闭合）。
- **口袋多圈层环境画像**：
  - 汇总配体周围 `0–5 Å`（内壁）、`5–10 Å`（次级壳层）和 `10–15 Å` 的残基组成及二级结构类型；
  - 结合射线投射（`ray_cast`）命中距离分布、SASA（溶剂可及表面积）或 `fpocket` 等几何分析工具，量化默认预测中的口袋当前偏闭合还是偏打开，并列出处于临界距离（`6–9 Å`）的内壁 `Cβ-Cβ` 接触对。

### 2. 采样系综诊断（看懂上一轮采样的输出）

完成一轮引导采样后，将生成的构象系综转化为定量诊断报告，供模型判断当前策略是否有效及下一步调整方向：

- **空间响应图（RMSF 热点报告）**：统计采样系综相对参考结构的逐残基 RMSF，列出变化最大的 Top-K 残基区间，并标注各区间到配体的距离与二级结构属性（区分引导力是否真正作用在口袋区域，还是消耗在远端无序环区）。
- **构象分布与模态报告（PCA 摘要）**：前 2–3 个主成分的方差解释率（判断采样沿清晰主轴推进还是呈无序发散），以及不同目标值 $\beta$ 对应样本在 PC1/PC2 上的均值走向（判断是否单调推进、停滞或折返）。
- **偏置执行度与物理体检**：
  - 过滤通过率（沿用 ConforMix 规则：滑动 10 残基窗口平均 pLDDT 相对默认预测降幅超过 20% 的比例，以及原子 clash 比例）；
  - **目标达成率**：每个设定目标 $\beta_j$ 对应的实际集合变量 $\xi(x)$ 均值与方差（若设定目标与实际采样值差距显著，说明引导强度不足、梯度裁剪过严或对应方向存在高物理能垒）；
  - SMC/FK 有效样本数（ESS），用于诊断是否发生粒子退化。
- **口袋局部演化与结合适配度**：采样过程中口袋体积/散布度、内壁接触数、配体位移，以及 Boltz-2 置信度（ipTM / ligand pLDDT）与 Affinity 预测值随 $\beta$ 的变化趋势。

### 3. 可视化工具（可选辅助通道）

- 若使用纯文本/推理模型（如 DeepSeek 文本或推理接口），主力输入全部依托上述结构化 JSON 或紧凑 Markdown 表格；
- 若接入多模态视觉模型或用于人工复盘，可配合标准化无头渲染工具（PyMOL / Py3Dmol），输出固定视角的 3D 着色图（按 RMSF、PAE、配体距离着色）以及 2D 分布图（PCA 与 RMSD 散点）。

---

## 二、模型的 Output：标准化接口与动作描述

大模型在读懂 Input 后，输出落到严格受限、可自动校验、可执行的标准化接口上，分为三部分。

### 1. 结构化思维与假设记录（Mandatory Rationale）

每次调优调用前，强制模型按固定字段输出分析与意图，避免盲目试参：

- `diagnosis`：从当前 Input 报告中读出的关键现象（如“配体位于两结构域界面，PAE 显示残基 120–185 存在高相对不确定性，且上一轮局部接触引导下该区域 RMSF 仅 `0.2 Å`”）；
- `hypothesis`：物理机制判断（如“主导运动超出 `5 Å` 内壁截断，需要覆盖顶部结构域”）；
- `expected_effect`：预期下一轮哪些诊断指标会发生相应变化。

### 2. 标准化配置接口（第一层动作，安全可控）

将 Boltz-2 原生控制能力与自定义引导管线封装为标准 JSON Schema / Tool Call，模型可组合调控以下参数：

- **Boltz-2 原生条件旋钮**：
  - Method Conditioning（切换 X-ray / NMR / MD 等实验方法条件）；
  - Contact & Pocket Constraints 与 Multi-chain Template Steering（施加/放宽模板锚定与残基接触边界）；
  - 原生 Steering Potentials（`--use_potentials`，与自定义集合变量势叠加，维持立体化学与防碰撞合理性）。
- **集合变量势函数与组合权重**：选用单一势函数（如全链/二级结构 RMSD、配体加权 RMSD、口袋体积代理、内壁软接触 `lining_contact`、结构域间距离等）或它们的加权复合势。
- **作用区域与掩码定义**：支持传入具体残基区间（如基于 ANM/PAE 选出的可动结构域）、自定义距离截断，或指定核壳对齐域与度量域的分离规则。
- **引导与调度参数**：引导强度 $\alpha$、时间步调度（衔接 `src/boltz/model/potentials/schedules.py` 中的 `ParameterSchedule`）、引导起止时间步 `[tstart, tstop]`、梯度裁剪阈值、目标值列表 `beta_values` 及各目标点的样本预算分配。
- **接力采样控制**：允许将上一轮采出的指定高质量中间样本 `.cif` 设为下一轮的新参考结构。

### 3. 受限可微势函数插件接口（第二层动作，高自由度）

当现有内置势函数不足以刻画目标蛋白的几何自由度时，允许模型按固定函数签名输出一段 PyTorch 可微集合变量代码（可对接 `src/boltz/model/potentials/potentials.py` 中的 `Potential` 基类）：

```python
def custom_cv(coords: Tensor, ref_coords: Tensor, ctx: ProteinContext) -> Tensor:
    # ctx 标准化提供: ca_idx, cb_idx, lig_idx, lining_idx, ss_mask, pae_blocks, anm_modes 等
    ...
```

代码在正式执行采样前需通过自动沙盒校验（检查返回标量、形状正确、无 NaN、可反向传播、单步计算耗时达标），通过后再接入采样引擎运行。

---

## 三、模型的 Context：知识库设计

大模型具备通用生物化学常识，但缺乏 Boltz-2 与扩散引导采样器的特定行为规律。知识库按四部分构建：

### 1. 框架与物理原理库（Static Domain Knowledge）

- Boltz-2 扩散引导与 ConforMix / TDS 机制说明：梯度如何穿过去噪网络、引导强度过大导致 pLDDT 崩塌的原因、扩散早期决定大尺度拓扑与晚期决定局部侧链的时间步差异、Kabsch 对齐域与度量域耦合问题；
- 常见蛋白质构象变化类型与对应集合变量设计原则：局部接触重排、空腔膨胀、环区门控、结构域铰链运动、跨膜转运等。

### 2. 诊断—动作决策手册（Skill / Playbook）

将已有实验与论文分析沉淀为“症状 → 归因 → 调整动作”的结构化规则卡片：

- **症状**：目标 $\beta$ 已达成，但高 RMSF 集中在非口袋区 → **归因**：等效歧义 / 信号稀释 → **动作**：改用无对齐接触势或收窄核壳度量域；
- **症状**：口袋内壁已变化但整体构象停滞，且 PAE/ANM 显示远端结构域高协同性 → **归因**：掩码未覆盖运动主体（Q27686 模式） → **动作**：将高 PAE/ANM 区块纳入集合变量，或改用结构域间质心距离 / 局部二级结构 RMSD；
- **症状**：过滤通过率明显下降（pLDDT 崩塌或大量 clash） → **归因**：引导强度过大或晚期去噪步强行拉扯 → **动作**：降低引导强度、叠加原生防碰撞势、收紧梯度裁剪，或将引导截止步 `tstop` 提前，留出尾部自由去噪步修复局部几何。

### 3. 动态实验记忆（Working Memory & Case Base）

- **当前蛋白轨迹表**：记录当前蛋白此前各轮的参数配置、势函数与诊断结果，避免重复试错或参数震荡；
- **历史案例检索库**：存储过往调优成功的典型蛋白（结构特征摘要 + 最终有效策略），面对新蛋白时按结构特征相似性召回参考。

### 4. 可复用的外部科学插件与 Skill 索引（Google 官方插件）

本机已安装的 5 个科学领域官方插件统一存放在 `C:\Users\16770\.gemini\config\plugins\`（WSL 内对应挂载路径 `/mnt/c/Users/16770/.gemini/config/plugins/`），后续可直接作为 Agent 的外部工具与知识参考源接入：

| 插件名称 | Windows 路径 | 与本任务直接相关的核心 Skill |
| :--- | :--- | :--- |
| **Structural Biology** | `C:\Users\16770\.gemini\config\plugins\structural-biology\skills\`（附带规则：`C:\Users\16770\.gemini\config\plugins\structural-biology\rules\AGENTS.md`） | `pymol`、`biomolecular_structure_viewer`、`pdb_database`、`alphafold_database_fetch_and_analyze`、`interpro_database`、`uniprot_database`、`foldseek_structural_search`、`protein_sequence_msa` |
| **Chemistry** | `C:\Users\16770\.gemini\config\plugins\chemistry\skills\` | `cheminformatics_cofolding`、`cheminformatics_core`、`cheminformatics_physics`、`rdkit_general`、`pubchem_database`、`chembl_database` |
| **Scientific Literature** | `C:\Users\16770\.gemini\config\plugins\scientific-literature\skills\` | `paper_finder`、`paper_processing`、`literature_search_arxiv`、`literature_search_biorxiv`、`literature_search_europepmc`、`literature_search_openalex`、`pubmed_database` |
| **Science Overview** | `C:\Users\16770\.gemini\config\plugins\science-overview\skills\` | `science_overview` |
| **Genomics** | `C:\Users\16770\.gemini\config\plugins\genomics\skills\` | `quickgo_database`、`ensembl_database`、`clinvar_database`、`alphagenome_*` |

---

## 四、新仓库解耦目录规划

为避免业务代码与上游 `src/boltz/` 源码混杂，后续扩展按以下目录解耦组织：

```text
boltz-2/
├── src/boltz/               # 官方 Boltz-2 源码（保持最小侵入）
├── engine/                  # Boltz-2 采样引擎封装、原生 steering 扩展与自定义势函数注册
├── perception/              # [Input]  结构解剖（PAE/pLDDT/Affinity/DSSP/ANM/口袋几何）与系综诊断（RMSF/PCA/过滤）
├── actions/                 # [Output] JSON Schema 动作协议、参数校验、自定义 CV 插件沙盒
├── knowledge/               # [Context] 物理原理、诊断-动作手册、单蛋白/跨蛋白案例记忆
├── agent/                   # DeepSeek 编排主循环（看懂 → 提出假设 → 调用采样 → 复盘迭代）
├── benchmarks/              # 数据集清单与独立评估脚本（严格与推理端隔离）
├── .agents/                 # 本项目专属 Agent Skills
├── AGENTS.md                # 仓库协作与环境指南
└── AGENT_DESIGN.md          # 本文档
```

---

## 五、待确认的设计决策

1. **模型接入形态**：仅使用纯文本/推理模型（如 DeepSeek 文本或推理接口，全部依赖结构化定量诊断），还是同时接入多模态视觉模型查看蛋白质渲染图。
2. **单蛋白多轮迭代的反馈与停止条件**：
   - **纯无监督闭环**：完全依靠无 Ground Truth 的诊断信号（口袋体积展开、Affinity 变化、覆盖 ANM/PAE 主运动轴、物理质量达标）判断调优是否完成；
   - **双模式推进**：初期先保留带 Ground Truth 诊断反馈的对照调试模式，验证这套 Input/Output/Context 接口确实能让模型调出目标构象，跑通后再将诊断判据完全替换为无监督指标。
