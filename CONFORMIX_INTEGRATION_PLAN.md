# Boltz-2 集成 ConforMix 采样组件实现方案

本文档给出在官方 **Boltz-2**（`boltz 2.2.1`）中集成 **ConforMix（Twisted Diffusion Sampler / Feynman-Kac SMC）** 采样组件的详细技术方案。该组件落在顶层 `engine/` 目录下，作为 `AGENT_DESIGN.md` 中 Output 接口的底层执行引擎，同时为 Input 诊断模块提供完整的采样轨迹与物理质量指标。

---

## 一、源码差异分析：Boltz-2 原生 Steering vs. 原版 ConforMix（Boltz-1）

在设计集成架构前，已逐行核对以下源码：
- Boltz-2：`src/boltz/model/modules/diffusionv2.py`、`src/boltz/model/potentials/potentials.py`、`src/boltz/model/potentials/schedules.py`、`src/boltz/model/models/boltz2.py`、`src/boltz/model/modules/transformersv2.py`、`src/boltz/model/loss/diffusionv2.py`、`src/boltz/main.py`。
- 原版 ConforMix：`/home/ethan/conformix/conformix_boltz/src/boltz/model/modules/diffusion.py`、`sampling/mg_wrapper.py`、`sampling/feynman_kac_pf.py`、`sampling/smc_utils.py`、`run_twisted.py`、`utils/cif_to_xtc.py`。

### 1. 核心机制对比

| 维度 | Boltz-2 原生 Steering（`diffusionv2.py` + `potentials.py`） | 原版 ConforMix（`conformix_boltz`） | 集成方案取舍 |
| :--- | :--- | :--- | :--- |
| **去噪网络梯度** | 去噪前向全程处于 `torch.no_grad()`，**不反传**通过去噪网络 | 在 `torch.enable_grad()` 下计算 `x0_hat(x_t)`，通过 `torch.autograd.grad(log_p, x_t)` **完整穿透**去噪网络雅可比 $\frac{\partial \hat{x}_0}{\partial x_t}$ | **支持双模式与混合模式**：核心集合变量（CV）支持穿透反传（`tds_backprop`）与轻量直推（`direct_x0`）切换，并提供 `hybrid` 模式 |
| **引导更新方式** | 对 $\hat{x}_0$ 调用手写解析梯度 `potential.compute_gradient`，连续执行 `num_gd_steps=20` 步梯度下降，再代回逆向更新 | 将 $\nabla_{x_t} \log \tilde{p}(y \mid \hat{x}_0(x_t))$ 按 `step_scale * (sigma_t - t_hat)` 直接叠加到逆向均值漂移项 | 保留 TDS 漂移项并增加梯度范数裁剪 `grad_clip_norm`；原生防碰撞势沿用 $\hat{x}_0$ 空间解析更新 |
| **FK / SMC 重采样** | **已内置 FK 重采样**：`multiplicity * num_particles`，按固定间隔 `fk_resampling_interval=3` 执行 `torch.multinomial`，未重采样步不累积历史权重 | 基于有效样本数（ESS）阈值自适应触发 **Systematic Resampling**（默认 `ess_threshold=1/3`），未重采样步累积归一化对数权重 | 采用 ConforMix 的 **ESS 自适应系统重采样 + 权重累积**，减少重采样方差并避免粒子退化 |
| **转移核权重校正** | 精确计算 AF3 churn 噪声下的对数似然比 `ll_difference = (eps^2 - (eps + scaled_guidance_update)^2) / (2 * noise_var)`，与随机旋转 `random_R` 同步变换 | 在 `mg_wrapper.py` 中用 `log_normal_density` 比较 `xt` 与 `xt_mean_untwisted` / `xt_mean` | 采用 **Boltz-2 的精确 `ll_difference` 公式**，既保持 SE(3) 随机增强兼容，又修正原版方差书写错误 |
| **SE(3) 随机增强** | 每步前对 `atom_coords` 施加随机居中、旋转 `random_R` 与平移 `random_tr`，并同步旋转 `scaled_guidance_update` | `mg_wrapper.py` 中移除了 `center_random_augmentation` | **保留每步 SE(3) 随机增强**，并对上一步引导位移向量 `scaled_guidance_update` 同步施加 `random_R`，保证与 Boltz-2 扩散先验一致 |
| **噪声调度 `gamma`** | `sigmas > gamma_min` 时取 `gamma_0=0.8`，尾部低噪声步 `gamma=0`（确定性精修） | 全时间步强制 `gamma = gamma_0` 以避免 TDS 方差为零 | 可配置 `gamma_mode`：默认 `boltz2_default`（配合 `tstop > 0` 留出尾部自由去噪步），可选 `always_nonzero` 对齐原版 ConforMix |
| **步长 `step_scale`** | 默认 `1.5`（Boltz-2 推理参数） | 显式改为 `1.0` | 可配置：TDS 模式默认 `1.0`（或由配置覆盖为 `1.5` 对照） |
| **Trunk 缓存复用** | 每次 `predict` 重新跑 MSA / Pairformer / `DiffusionConditioning` | `run_twisted.py` 缓存 `s_trunk`、`z_trunk`、`s_inputs` 后跨 $(\alpha, \beta)$ 循环复用 | 利用 Boltz-2 独立的 `DiffusionConditioning` 缓存全部 Trunk + Conditioning 张量，单蛋白一次前向后可任意扫参和多轮迭代 |
| **物理质量兜底** | 内置 `VDWOverlapPotential`、`PoseBustersPotential`、`ChiralAtomPotential`、`StereoBondPotential`、`PlanarBondPotential`、`ConnectionsPotential` | 仅事后通过 `cif_to_xtc.py` 用 `mdtraj` 过滤断链、clash 与滑动窗口 pLDDT | 采样期可叠加 Boltz-2 原生防碰撞/立体化学势；采样后内置纯 PyTorch/NumPy 物理体检与 pLDDT 过滤，不依赖 `mdtraj` |

### 2. 移植时必须修复的已知缺陷

分析两套源码发现以下必须规避或修复的问题：

1. **原版 `mg_wrapper.py` 方差与标准差混淆（L187）**：原代码写为 `variance = std_t * th.ones_like(...)` 后传入 `Normal(loc=mean, scale=th.sqrt(var))`，少了一次平方。本方案统一采用 `noise_var = noise_scale**2 * (t_hat**2 - sigma_tm**2)`。
2. **原版 `mg_wrapper.py` 微批切分 `atom_mask` 错位（L385）**：当 `batch_p < P` 时，原代码将全量 `self.atom_mask` 而非 `atom_mask_batch` 传给 `classifier_prob_fn`；在 16 GB 显存下 `batch_p=1` 或 `2` 时会直接触发形状错误。本方案严格按微批切片传递所有粒子级张量。
3. **原版非引导窗口冗余开启 `enable_grad`（`mg_wrapper.py` L379 + `run_twisted.py` L945）**：即使当前时间步不在 `[tstart, tstop]` 区间内，原版仍对整个去噪网络建立计算图。本方案仅在 `t` 位于引导窗口且采用 `tds_backprop` / `hybrid` 模式时开启 `enable_grad()`，窗口外全程 `torch.no_grad()`。
4. **Boltz-2 `weighted_rigid_align` 强制阻断梯度（`src/boltz/model/loss/diffusionv2.py` L82）**：上游 `weighted_rigid_align` 末尾调用了 `aligned_coords.detach_()`，没有 `keep_gradients` 参数，无法用于可微 RMSD CV。本方案在 `engine/alignment.py` 实现独立的可微 Kabsch 对齐函数（含小奇异值保护与 `float32` SVD 数值稳定处理）。
5. **原版依赖 PyMOL 且未处理配体/多链原子映射**：当前 `.venv` 中未安装 `pymol` 与 `mdtraj`；且原版 `get_secondary_structure_region_masks` 跳过所有 `hetatm` 并按 CIF 出现顺序截断填充，遇到蛋白-配体复合物会与 `atom_pad_mask` 严重错位。本方案直接基于 Boltz-2 的 `feats`（`atom_to_token`、`token_to_center_atom`、`token_to_rep_atom`、`mol_type`、`asym_id`、`residue_index`、`ref_atom_name_chars`）和 `StructureV2` 建立精确原子索引，并用纯 PyTorch/NumPy 实现 Kabsch-Sander（DSSP）二级结构判定。
6. **上游 Boltz-2 两个隐蔽行为需绕开**：
   - `diffusionv2.py` L384 的微批切分公式 `sample_ids.chunk(multiplicity % max_parallel_samples + 1)` 在整除时退化为单批；`engine/sampler.py` 改用 `torch.split(sample_ids, micro_batch_size)`。
   - `transformersv2.py` L117 的 `activation_checkpointing` 仅在 `self.training` 为 `True` 时触发，推理模式下默认无效；需做最小 2 行补丁使其支持推理期 `enable_grad()`。

---

## 二、统一数学框架与三种引导模式

### 1. 保持 SE(3) 增强的精确 Feynman-Kac 转移核

设 Boltz-2 噪声调度为 $\sigma_0 > \sigma_1 > \dots > \sigma_{T-1} > \sigma_T = 0$（对应 `step_idx` $k = 0, \dots, T-1$，反向时间编号 $t = T - k \in [T, 1]$，归一化引导时间 $s_k = 1 - k / T \in (0, 1]$）。

记第 $k$ 步的粒子数为 $P$，状态为 $x_k \in \mathbb{R}^{P \times M \times 3}$，上一步产生的引导漂移增量为 $\Delta_{k-1} \in \mathbb{R}^{P \times M \times 3}$（$k=0$ 时 $\Delta_{-1} = 0$）：

1. **同步 SE(3) 增强**：采样随机正交旋转 $R_k \in SO(3)^P$ 与平移 $b_k \in \mathbb{R}^{P \times 1 \times 3}$，对当前坐标居中并变换：
   $$x_k \leftarrow (x_k - \bar{x}_k) R_k + b_k, \qquad \Delta_{k-1} \leftarrow \Delta_{k-1} R_k$$
2. **Churn 加噪**：令 $\hat{t}_k = \sigma_k (1 + \gamma_k)$，方差 $\nu_k = \text{noise\_scale}^2 (\hat{t}_k^2 - \sigma_k^2)$，采样 $\epsilon_k \sim \mathcal{N}(0, \nu_k I)$，得到加噪坐标：
   $$\tilde{x}_k = x_k + \epsilon_k$$
3. **去噪与势能评估**：
   - 令 $\hat{x}_0^{(k)} = D_\theta(\tilde{x}_k, \hat{t}_k)$。
   - 设复合目标能量为 $E_k(\hat{x}_0^{(k)}) = \sum_i w_i(s_k) \, \phi_i(\text{CV}_i(\hat{x}_0^{(k)}), \beta_i) + \sum_j u_j(s_k) \, E_j^{\text{phys}}(\hat{x}_0^{(k)})$，其中 $\log \tilde{p}_k = -E_k$。
   - 当需要穿透去噪网络求梯度时，令 $\tilde{x}_k$ 开启 `requires_grad_()`，计算：
     $$g_k^{\text{tds}} = \nabla_{\tilde{x}_k} \left( -\sum_i w_i(s_k) \, \phi_i(\text{CV}_i(\hat{x}_0^{(k)}), \beta_i) \right)$$
     并对每个粒子按 L2 范数阈值 `grad_clip_norm` 裁剪（避免高噪声步或奇异构象导致梯度爆炸）。
4. **Feynman-Kac 对数权重更新**：
   - 增量势能项：
     $$\log G_k = \begin{cases} -\lambda_{\text{fk}} E_0, & k = 0 \\ \lambda_{\text{fk}} (E_{k-1}^{\text{ancestor}} - E_k), & k > 0 \end{cases}$$
   - Proposal 校正项（Radon-Nikodym 导数，当 $\nu_k > 0$ 且上一步施加了引导时）：
     $$\log \frac{p_\theta(\tilde{x}_k \mid x_{k-1})}{\tilde{p}_\theta(\tilde{x}_k \mid x_{k-1}, y)} = \frac{\|\epsilon_k\|_F^2 - \|\epsilon_k + \Delta_{k-1}\|_F^2}{2 \nu_k}$$
     当 $\nu_k = 0$ 时该项置 `0`。
   - 累积对数权重：
     $$\log w_k = \log w_{k-1}^{\text{carry}} + \log \frac{p_\theta}{\tilde{p}_\theta} + \log G_k$$
5. **ESS 自适应系统重采样**（在 $k < T-1$ 且 $\nu_k > 0$，或终步 $k = T-1$ 需筛选时）：
   - 计算归一化权重 $W_k = \text{softmax}(\log w_k)$ 与有效样本数 $\text{ESS}_k = 1 / \sum_{p=1}^P W_{k,p}^2$。
   - 若 $\text{ESS}_k < \tau_{\text{ess}} \cdot P$（默认 $\tau_{\text{ess}} = 1/3$）：执行低方差 **Systematic Resampling** 得到祖先索引 $a_k$，重排 $x_k, \tilde{x}_k, \hat{x}_0^{(k)}, E_k, g_k^{\text{tds}}$，并将 $\log w_k^{\text{carry}} \leftarrow 0$；
   - 否则不重排，保留归一化累积权重 $\log w_k^{\text{carry}} \leftarrow \log W_k + \log P$。
6. **逆向更新与漂移量记录**：
   - （可选，按 `alignment_reverse_diff`）将 $\tilde{x}_k$ 刚体对齐至 $\hat{x}_0^{(k)}$（无梯度）。
   - 无引导逆向步（记 $\eta = \text{step\_scale}$，注意 $\sigma_{k+1} - \hat{t}_k < 0$）：
     $$x_{k+1}^{\text{untwisted}} = \tilde{x}_k + \eta \frac{\sigma_{k+1} - \hat{t}_k}{\hat{t}_k} (\tilde{x}_k - \hat{x}_0^{(k)})$$
   - 引导漂移项 $\Delta_k$ 按模式计算：
     - `tds_backprop`：$\Delta_k = \eta (\hat{t}_k - \sigma_{k+1}) \cdot \alpha(s_k) \cdot g_k^{\text{tds}}$（由于 $g_k^{\text{tds}} = -\nabla_{\tilde{x}_k} E$，方向指向能量下降、CV 趋近 $\beta$）。
     - `direct_x0`：在 $\hat{x}_0^{(k)}$ 上做 `num_gd_steps` 步梯度下降得 $\delta \hat{x}_0$（不穿透去噪网络），对应等效漂移 $\Delta_k = \eta \frac{\hat{t}_k - \sigma_{k+1}}{\hat{t}_k} \delta \hat{x}_0$。
     - `hybrid`：CV 项通过 `tds_backprop` 产生 $\Delta_k^{\text{tds}}$，原生防碰撞/立体化学物理势在 $\hat{x}_0^{(k)}$ 上执行 `num_gd_steps` 步解析更新产生 $\Delta_k^{\text{phys}}$，总漂移 $\Delta_k = \Delta_k^{\text{tds}} + \Delta_k^{\text{phys}}$。
   - 下一步状态：$x_{k+1} = x_{k+1}^{\text{untwisted}} + \Delta_k$。

### 2. 三种引导模式的适用场景

| 模式 | 梯度路径 | 显存与速度（单蛋白 300 aa） | 典型用途 |
| :--- | :--- | :--- | :--- |
| **`tds_backprop`** | CV 穿透去噪网络反传至 $\tilde{x}_k$ | 中等显存（开启 checkpointing 后峰值约 3–5 GB），速度约 2–3× 慢于无引导 | 精确复现 ConforMix；大尺度协同运动（铰链闭合、二级结构重排、隐秘口袋打开） |
| **`direct_x0`** | CV 通过 PyTorch `autograd` 仅对 $\hat{x}_0$ 求梯度 | 显存极低（约 2–3 GB），速度接近原生 Boltz-2 | 快速初筛、大蛋白（>800 aa）多粒子探索、纯局部几何约束 |
| **`hybrid`**（默认推荐） | CV 走 `tds_backprop` + Boltz-2 原生防碰撞/手性势走 $\hat{x}_0$ 解析梯度 | 与 `tds_backprop` 基本持平 | 蛋白-配体复合物诱导契合采样：兼顾全局流形协同性与局部配体立体化学无 clash |

---

## 三、16 GB VRAM（RTX 4070 Ti SUPER）显存管理与可行性设计

在单卡 16 GB 显存上实现梯度穿透 24 层 FP32 `DiffusionTransformer` 是工程落地的关键，方案采取 **五项显存隔离与压缩机制**：

### 1. 分阶段模块驻留（Trunk / Diffusion / Confidence / Affinity 解耦）
- **阶段 1（Trunk + Conditioning，仅运行 1 次）**：在 `bf16-mixed` + `torch.no_grad()` 下运行 `input_embedder`、`template_module`、`msa_module`、`pairformer_module`、`distogram_module` 与 `diffusion_conditioning`，得到轻量 `TrunkCache`（`s_inputs`, `s`, `z`, `pdistogram`, `diffusion_conditioning`）。
- **阶段 2（卸载 Trunk，驻留 Diffusion）**：将 `msa_module`、`pairformer_module`、`template_module`、`confidence_module` 迁移至 CPU（`to("cpu")`）并调用 `torch.cuda.empty_cache()`。GPU 上仅保留 `structure_module`（约 190M 参数，FP32 约 **0.76 GB**）和 `TrunkCache`（300 残基约 **0.25 GB**，600 残基约 **0.9 GB**）。同一蛋白的所有 $\beta$ 目标点、所有调参轮次直接复用此 `TrunkCache`，不再重复跑 Trunk。
- **阶段 3（置信度评估）**：采样结束释放扩散临时张量后，将 `confidence_module` 移回 GPU，以 `run_confidence_sequentially=True` 逐样本计算 `plddt`、`pae`、`pde`、`ptm`、`iptm`、`ligand_iptm`。
- **阶段 4（可选亲和力评估）**：由于 `boltz2_aff.ckpt` 为独立权重（2.0 GB），如需评估采样构象的 Binding Affinity，须先卸载 `boltz2_conf` 再加载 `boltz2_aff`，避免双模型同时占满显存。

### 2. 冻结全部权重参数梯度
在进入扩散采样前显式执行：
```python
for param in model.structure_module.parameters():
    param.requires_grad_(False)
```
仅对当前微批的加噪坐标 `xt_batch.requires_grad_(True)`，调用 `torch.autograd.grad(log_p, xt_batch)`。由此 **参数梯度显存开销严格为 0 GB**。

### 3. 微批切分（`micro_batch_size`）+ 引导窗口按需开关
- 无论总粒子数 $P$ 为多少（如 $P=5$ 或 $P=10$），单步去噪与反传均按 `micro_batch_size`（默认 `1`，短蛋白可设 `2`–`4`）循环执行，每次微批反传结束后立即 `.detach()` 并释放计算图。
- 当当前时间步 $t \notin [t_{\text{stop}}, t_{\text{start}}]$ 或 $\alpha(s_k) = 0$ 时，自动回落至 `torch.no_grad()`（此时可适当放大微批加速）。

### 4. 推理期激活检查点（`use_reentrant=False`）
Boltz-2 的 `DiffusionModule` 内无 `Dropout` 和 `BatchNorm`，`transformersv2.py` 已内置 `torch.utils.checkpoint.checkpoint` 路径，但默认限定 `self.training == True` 且未指定 `use_reentrant=False`。通过 2 行最小补丁允许在 `torch.is_grad_enabled()` 下启用非重入 checkpointing（仅包裹 `token_transformer` 与 `atom_encoder`/`atom_decoder`，不包裹无梯度输入的 `single_conditioner`），可将 24 层 Transformer 的激活显存降低约 8–10 倍。

### 5. 峰值显存预算估算（FP32 `DiffusionModule`，`micro_batch_size=1`）

| 蛋白规模（残基数 / 原子数） | 模型权重 + `TrunkCache` | 不开 Checkpointing 反传峰值 | 开启 Checkpointing 反传峰值 | 16 GB 显存余量 |
| :--- | :---: | :---: | :---: | :---: |
| 短蛋白（150 aa / ~1,200 atoms） | ~1.0 GB | ~1.6 GB | ~1.2 GB | > 14 GB |
| 中蛋白（300 aa / ~2,400 atoms） | ~1.2 GB | ~2.5 GB | ~1.6 GB | > 13 GB |
| 长蛋白（600 aa / ~4,800 atoms） | ~2.0 GB | ~5.5 GB | ~2.8 GB | > 12 GB |
| 超长蛋白（1000 aa / ~8,000 atoms） | ~3.8 GB | ~12.0 GB | ~5.2 GB | > 10 GB |

结论：在 16 GB 显存的 RTX 4070 Ti SUPER 上，采用上述策略后，即使 600–1000 残基蛋白也能以完整 FP32 `tds_backprop` 稳定运行。

---

## 四、对上游 `src/boltz/` 的最小侵入改动清单

为遵守 `AGENTS.md` 中的“与上游 Boltz-2 解耦、最小侵入”约束，上游源码**仅改动以下 2 个文件（合计 < 25 行）**，`diffusionv2.py`、`potentials.py`、`schedules.py`、`loss/diffusionv2.py`、`main.py` **均不修改**：

### 1. `src/boltz/model/modules/transformersv2.py`（约 5 行改动）
在 `DiffusionTransformer.forward`（L117）中将：
```python
if self.activation_checkpointing and self.training:
    a = torch.utils.checkpoint.checkpoint(
        layer, a, s, bias_l, mask, to_keys, multiplicity,
    )
```
调整为：
```python
if self.activation_checkpointing and (self.training or torch.is_grad_enabled()):
    a = torch.utils.checkpoint.checkpoint(
        layer, a, s, bias_l, mask, to_keys, multiplicity,
        use_reentrant=False,
    )
```
- `activation_checkpointing` 默认仍为 `False`，官方 CLI 推理与训练行为 100% 不变。
- `engine/` 在 `tds_backprop` / `hybrid` 模式下可按配置临时开启 `token_transformer.activation_checkpointing = True`（以及 `atom_encoder`/`atom_decoder` 内部对应的 `diffusion_transformer.activation_checkpointing`），结束后在 `finally` 块恢复原值。

### 2. `src/boltz/model/models/boltz2.py`（约 15–20 行改动）
在 `Boltz2` 类中新增辅助方法 `compute_trunk_and_conditioning(self, feats, recycling_steps=3) -> dict[str, Any]`（或给 `forward` 增加可选默认参数 `skip_structure_sampling: bool = False, return_conditioning: bool = False`），在不改变 `forward()` 默认行为的前提下，复用官方的 `input_embedder`、recycling 循环、`template_module`、`msa_module`、`pairformer_module`、`distogram_module` 和 `diffusion_conditioning`，返回包含 `s_inputs`、`s`、`z`、`pdistogram`、`diffusion_conditioning` 的字典。
- 好处：单一代码来源，不会与上游的 `use_templates`、`contact_conditioning`、`method`、`bond_type_feature`、`use_kernels` 逻辑产生漂移。

---

## 五、顶层 `engine/` 模块目录与接口设计

所有新增采样组件统一放置在 `/home/ethan/boltz-2/engine/` 下，并与 `AGENT_DESIGN.md` 中的 Output 协议（标准化 JSON Schema + 自定义可微 CV 函数签名）直接对齐：

```text
engine/
├── __init__.py
├── config.py          # SteeringConfig / CVSpec / ScheduleSpec 等可序列化配置 dataclass
├── context.py         # ProteinContext 构建（从 feats + StructureV2 + ref_coords 提取精确索引与纯 Python DSSP）
├── alignment.py       # differentiable_rigid_align（支持对齐域/度量域分离与可微 SVD）
├── cv.py              # CollectiveVariable 基类、内置 CV 集合、CustomCVWrapper、CompositePotential
├── schedules.py       # 时间步强度调度（constant / cosine_log / linear / piecewise，兼容 Boltz-2 ParameterSchedule）
├── smc.py             # ESS 计算、Systematic/Stratified/Multinomial 重采样、FK 权重累积
├── sampler.py         # GuidedAtomDiffusionSampler（核心采样循环，支持 tds_backprop / direct_x0 / hybrid）
├── runner.py          # Boltz2GuidedRunner（加载模型、缓存 Trunk、显存卸载、多 beta 扫参、调用 Confidence/Writer）
├── filtering.py       # 纯 PyTorch/NumPy 物理体检（CA-CA、C-N、clash、滑动窗口 pLDDT 过滤）
└── cli.py             # 命令行入口（支持单蛋白参考预测 + 多 beta ConforMix 扫参）
```

### 1. `ProteinContext`（`engine/context.py`）

直接服务于内置 CV 与 `AGENT_DESIGN.md` 第二层的自定义 CV 插件：

```python
@dataclass
class ProteinContext:
    atom_pad_mask: Tensor              # Bool[M], 非填充有效原子
    protein_atom_mask: Tensor          # Bool[M], 蛋白原子（mol_type == PROTEIN）
    lig_atom_mask: Tensor              # Bool[M], 配体原子（mol_type == NONPOLYMER）
    ca_idx: Tensor                     # Long[N_prot], 蛋白残基 CA 原子索引
    cb_idx: Tensor                     # Long[N_prot], 蛋白残基 CB（Gly 回退 CA）原子索引
    backbone_ncaco_idx: Tensor         # Long[N_prot, 4], N/CA/C/O 原子索引（用于纯 Python DSSP 与肽键体检）
    lig_idx: Tensor                    # Long[N_lig], 配体原子索引
    atom_chain_id: Tensor              # Long[M], 每原子对应 asym_id
    atom_res_id: Tensor                # Long[M], 每原子对应 1-based 残基编号
    ss_atom_mask: Tensor               # Bool[M], 参考结构螺旋/折叠（H/E）原子掩码
    ss_res_mask: Tensor                # Bool[N_prot], 残基级二级结构掩码
    lining_idx: Optional[Tensor]       # Long[N_lining], 配体周围 cutoff（默认 5 Å）内壁原子/CB 索引
    ref_coords: Optional[Tensor]       # Float[M, 3], 参考结构坐标（与 atom_pad_mask 严格对齐）
    feats: dict[str, Tensor]           # 原始 Boltz-2 feats 引用（只读）
```

关键实现约束：
- **零错位坐标加载**：当外部传入参考 `.cif` 文件（例如接力采样的中间结构）时，按 `(chain_id, res_id, atom_name)` 与 `StructureV2` 逐原子匹配并写入 `Float[M, 3]` 张量，对未匹配或填充位设 `mask=False`，彻底杜绝含配体或多链时的索引错位。当直接复用同会话默认预测时，直接使用内存中的 `sample_atom_coords` 张量。
- **纯 Python Kabsch-Sander DSSP**：基于 `backbone_ncaco_idx` 提取 `(N, CA, C, O)` 坐标，计算肽键骨架氢键能量 $E_{\text{HB}} = 0.084 \cdot 332 \cdot \left(\frac{1}{r_{ON}} + \frac{1}{r_{CH}} - \frac{1}{r_{OH}} - \frac{1}{r_{CN}}\right) < -0.5\text{ kcal/mol}$，识别 $\alpha$-螺旋（$i \to i+4$ 连续氢键）与 $\beta$-折叠（平行/反平行桥接），无需 PyMOL 或 `mkdssp` 外部二进制。

### 2. 可微对齐与集合变量接口（`engine/alignment.py` & `engine/cv.py`）

#### 可微 Kabsch 对齐
```python
def differentiable_rigid_align(
    mobile_coords: Tensor,   # Float[B, M, 3]
    target_coords: Tensor,   # Float[B, M, 3] 或 Float[1, M, 3]
    align_weights: Tensor,   # Float[B, M] 或 Float[M]
    align_mask: Tensor,      # Bool/Float[B, M] 或 [M]
    eps: float = 1e-6,
) -> Tensor:
    """将 mobile_coords 按 align_mask 刚体对齐到 target_coords，全过程对 mobile_coords 可微。"""
```
- 在 `torch.autocast("cuda", enabled=False)` 下强制 `float32` 计算加权质心与协方差矩阵 $H = (W P)^T Q$，使用 `torch.linalg.svd(H + eps * jitter)` 避免退化奇异值导致的反向 NaN，通过 $F = \text{diag}(1, 1, \text{sign}(\det(U V^T)))$ 保证纯旋转 $\det(R) = +1$。
- **支持核壳分离**：对全部原子施加由 `align_mask` 求得的 $(R, t)$，从而允许“按蛋白核心刚体对齐（`align_mask`），在口袋或可动结构域上度量 RMSD（`measure_mask`）”。

#### 统一集合变量与能量协议
直接兼容 `AGENT_DESIGN.md` 定义的自定义函数签名：
```python
CustomCVFn = Callable[[Tensor, Tensor, ProteinContext], Tensor]
# 输入: coords Float[B, M, 3], ref_coords Float[M, 3], ctx ProteinContext
# 输出: cv_val Float[B]（每个粒子一个标量）
```

内置首批 CV 实现（均输出 `Float[B]` 且对 `coords` 全程可微）：
1. **`RMSDCollectiveVariable`**：支持指定 `subset_residues`、`structured_only`（`ss_atom_mask`）、独立 `align_residues`（核壳分离）以及 `atom_weights`（如配体加权 RMSD）。
2. **`DomainDistanceCV`**：两组残基集合（如基于 PAE/ANM 选出的两结构域）质心之间的欧氏距离。
3. **`PocketVolumeProxyCV`**：口袋内壁原子（`lining_idx`）相对于配体质心或内壁质心的回转半径 $R_g$ / 平均径向距离代理。
4. **`LiningSoftContactCV`**：口袋内壁临界 $C_\beta$-$C_\beta$ 残基对的平滑接触数 $\sum_{(i,j)} \frac{1}{1 + \exp((d_{ij} - r_0)/\sigma)}$（无刚体对齐依赖，规避 Kabsch 耦合）。
5. **`CustomCVWrapper`**：封装 Agent 生成的 `custom_cv(coords, ref_coords, ctx)` 函数，在采样前自动执行沙盒自检（验证返回形状 `(B,)`、有限值无 NaN/Inf、`autograd.grad` 可反传且梯度非 NaN、单步耗时 < 阈值）。

能量势形式（`PotentialForm`）：
- `harmonic`：$E = (\text{CV}(x) - \beta)^2$（对齐原版 ConforMix）；
- `flat_bottom`：$E = \max(0, \text{low} - \text{CV})^2 + \max(0, \text{CV} - \text{high})^2$；
- `linear_push`：$E = -\text{sign} \cdot \text{CV}(x)$（用于无明确目标值时的单向推动，例如扩大口袋体积）。
多个 CV 通过 `CompositePotential` 按时变权重 $w_i(s_k)$ 加权求和。

### 3. 核心配置与输出数据结构（`engine/config.py`）

```python
@dataclass
class SteeringConfig:
    mode: Literal["tds_backprop", "direct_x0", "hybrid"] = "hybrid"
    num_sampling_steps: int = 200
    num_particles: int = 5                 # 每目标点总粒子数 P
    step_scale: float = 1.0                # TDS 默认 1.0；可覆盖为 1.5
    gamma_mode: Literal["boltz2_default", "always_nonzero"] = "boltz2_default"
    alpha: float = 15.0                    # 主引导强度
    alpha_schedule: Literal["constant", "cosine_log", "linear"] = "constant"
    tstart: int = 200                      # 引导起始反向步（200 = 首步）
    tstop: int = 20                        # 引导截止反向步（默认留 20 步自由精修）
    grad_clip_norm: Optional[float] = 10.0 # 单粒子每原子 RMS 梯度裁剪阈值（Å）
    # FK / SMC 参数
    use_fk_resampling: bool = True
    fk_lambda: float = 1.0
    ess_threshold: float = 1.0 / 3.0       # 0 表示关闭重采样（纯并行引导）
    resample_strategy: Literal["systematic", "stratified", "multinomial"] = "systematic"
    # Direct-x0 / Hybrid 物理势参数
    use_native_physical_potentials: bool = True
    use_native_contact_potentials: bool = False
    num_gd_steps: int = 10                 # 原生物理势在 x0_hat 上的 GD 步数
    # 16 GB 显存控制
    micro_batch_size: int = 1
    inference_checkpointing: bool = True
    offload_trunk_to_cpu: bool = True
    # 记录与可复现性
    record_traces: bool = True
    seed: Optional[int] = None
```

单次采样输出 `SamplingResult`：
- `coords: Tensor` (`Float[P, M, 3]`)
- `cv_values: dict[str, np.ndarray]`（终态各 CV 实际达成值，用于计算目标达成率）
- `confidence: dict[str, Any]`（`plddt`, `complex_plddt`, `ptm`, `iptm`, `ligand_iptm`, `pae`, `pde`）
- `traces: dict[str, np.ndarray]`（`ess_trace`, `log_w_trace`, `energy_trace`, `cv_trace`, `grad_norm_trace`, `resample_steps`）
- `filter_report: dict[str, Any]`（逐样本 CA-CA 断链、C-N 键长、clash、滑动 10 残基窗口 pLDDT 降幅与综合通过标记）

### 4. `Boltz2GuidedRunner` 工作流（`engine/runner.py`）

1. **初始化**：加载 `boltz2_conf.ckpt`（冻结所有参数 `requires_grad_(False)`），使用官方 `Boltz2InferenceDataModule` 构建输入 `batch`。
2. **基线与缓存**：调用 `prepare_target(batch, recycling_steps=3)` 运行一次 Trunk + `DiffusionConditioning`，缓存 `TrunkCache`；若未指定外部参考结构，先以无引导模式生成 1 份默认参考结构并运行 `confidence_module` 得到参考 `ref_coords` 与 `ref_plddt`，构建 `ProteinContext`。
3. **扫参与迭代**：调用 `sample_with_cv(target_cache, ctx, potential, config)` 在 GPU 仅驻留 `structure_module` 的状态下执行采样（支持传入单个 `beta` 或一组 `beta_values` 循环扫参），每次采样后恢复 `confidence_module` 评分（或在全部 `beta` 采完后统一批评估，减少 CPU/GPU 搬运次数）。
4. **落盘**：复用上游 `BoltzWriter` 输出 `.cif`、`confidence_*.json`、`plddt_*.npz`、`pae_*.npz`，并额外写出 `steering_metadata.json`（含配置、CV 达成值、ESS 轨迹与过滤报告）。

---

## 六、分阶段实施与验证计划

后续实现与调试按以下 4 个阶段推进，每个阶段均对应明确的自动化校验标准：

### Phase 1：基础核心模块与 CPU 单元测试
- 实现 `engine/alignment.py`、`engine/smc.py`、`engine/schedules.py`、`engine/context.py`、`engine/cv.py`、`engine/filtering.py`、`engine/config.py`。
- 安装 `pytest`（`.venv` 当前缺失），在 `tests/engine/` 下编写单元测试：
  - `test_alignment.py`：用 `torch.autograd.gradcheck`（`float64`）验证 `differentiable_rigid_align` 梯度与数值差分误差 $< 10^{-5}$，验证 `align_mask != measure_mask` 时的核壳分离行为。
  - `test_smc.py`：验证 `compute_ess`、`systematic` 重采样分布无偏性、权重退化时触发重采样以及 `ess_threshold=0` 关闭重采样。
  - `test_cv_and_context.py`：验证 5 种内置 CV 和 `CustomCVWrapper` 在含蛋白+配体的合成张量上可微、无 NaN，验证纯 Python DSSP 在标准理想 $\alpha$-螺旋和 $\beta$-发夹坐标上能准确检出二级结构。
  - `test_filtering.py`：构造人工断链、原子 clash、局部 pLDDT 暴跌样本，验证过滤报告准确检出。

### Phase 2：最小上游补丁与 `sampler.py` / `runner.py` 联调
- 完成 `src/boltz/model/modules/transformersv2.py` 与 `src/boltz/model/models/boltz2.py` 的最小改动（< 25 行），运行上游已有单测确保无回归。
- 实现 `engine/sampler.py`（`GuidedAtomDiffusionSampler`）与 `engine/runner.py`（`Boltz2GuidedRunner`）。
- 编写 Mock Denoiser 端到端测试：用简单可微线性/MLP 模拟去噪器，在 CPU 上跑通 `tds_backprop`、`direct_x0`、`hybrid` 三种模式，验证 `alpha=0, use_fk_resampling=False` 与无引导路径数值一致，且开启引导后终态 CV 严格向 $\beta$ 收敛。

### Phase 3：RTX 4070 Ti SUPER（16 GB）GPU 冒烟与显存基准
- 选取短蛋白（如 `examples/` 下的示例或 ~100–200 aa 单蛋白及蛋白-配体复合物），在真实 `boltz2_conf.ckpt` 上执行 GPU 验收脚本：
  1. **显存与吞吐基准**：记录 `tds_backprop`（开/关 `inference_checkpointing`）与 `direct_x0` 的 `torch.cuda.max_memory_allocated()` 与单次采样耗时，确认 16 GB 显存下不 OOM。
  2. **可控性验收**：以默认预测为参考，用 `RMSDCollectiveVariable(structured_only=True)` 扫描 `beta = [0.0, 2.0, 4.0, 6.0]`（`num_particles=3` 或 `5`），验证采样终态实际 RMSD 均值随 $\beta$ 单调上升，且在合理 $\beta$ 范围内物理过滤通过率与 pLDDT 保持健康。
  3. **模式对比验收**：对比 `direct_x0`、`tds_backprop` 与 `hybrid`（叠加原生防碰撞势）的 clash 率、键长合规率与目标达成率。

### Phase 4：CLI 封装与下游 Agent 接口对接
- 实现 `engine/cli.py`（支持 YAML/JSON 配置输入与命令行快捷参数）。
- 预留可选 `score_affinity(cifs, ...)` 工具函数对接 `boltz2_aff.ckpt`（按需串行加载/卸载显存）。
- 冻结 `SteeringConfig`、`ProteinContext`、`SamplingResult` 接口，供下一阶段的 `perception/`（Input）与 `actions/`（Output）模块直接调用。
