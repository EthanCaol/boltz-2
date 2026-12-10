# ARCH.md — Boltz-2 自适应构象采样系统完整架构与实现手册

本文档面向后续在本仓库协作的 Agent 与开发者，系统记录当前已落地的全部模块实现细节、张量与接口契约、上游 Boltz-2 补丁与隐蔽行为、16 GB 显存管理机制、真实 GPU 踩坑结论及调参基线，尽量避免后续开发重复通读 8,000+ 行源码。

---

## 一、全局架构与数据流总览

本仓库在官方 **Boltz-2**（`boltz 2.2.1`，`src/boltz/`）之上解耦构建了 7 个顶层模块（含 `37` 项 CPU 自动化测试），形成完整的 **Input (`perception/`) → Context (`knowledge/`) → Reasoning (`agent/`) → Output (`actions/` + `custom_cvs/`) → Execution (`engine/`)** 全自动闭环，并将依赖实验 Apo/Holo 结构的评估严格隔离在 **`benchmarks/`** 内：

```mermaid
flowchart TD
    Seq["输入序列 / 配体 YAML / FASTA"] --> Runner["engine/runner.py: Boltz2GuidedRunner"]
    Runner --> Trunk["TrunkCache (单次前向缓存) + 默认参考结构"]
    Trunk --> Ctx["engine/context.py: ProteinContext"]
    Ctx --> Percep["perception/: StaticAnatomy + Fiedler Lobes + ANM + Pocket/Apo-Cavity"]
    Percep -->|"注入 pae_blocks / anm_modes / geometric_lobes / lining_idx"| Ctx
    Percep --> Know["knowledge/: ContextAssembler (无偏置 Playbook + Memory + CaseBase)"]
    Know -->|"AgentContextBundle (JSON/MD)"| Agent["agent/: OpenAICompatibleLLMClient + AdaptiveSamplingAgent"]
    Agent -->|"SamplingAction (Tool Call + custom_cv)"| Act["actions/: Validator + AST/SE(3)/Grad Sandbox + ActionExecutor"]
    Act -->|"归档蛋白专属 CV"| Store["custom_cvs/<target_id>/round_XX_*.py"]
    Act -->|"SteeringConfig + CompositePotential"| Sampler["engine/sampler.py: GuidedAtomDiffusionSampler"]
    Sampler -->|"全原子/Cα .npz + .cif + metadata"| Disk["磁盘落盘 (AGENTS.md 约束 5)"]
    Disk --> Ens["perception/ensemble.py: EnsembleDiagnosticReport (含逐 β 质量/开放度)"]
    Ens --> Know
    Disk -.->|"仅事后评估, 严禁回流推理"| Bench["benchmarks/: evaluate_cryptic + run_cryptic_suite"]
```

### 顶层模块规模与严格边界

| 目录 | 定位 | 核心组件 | 无泄漏边界要求 |
| :--- | :--- | :--- | :--- |
| `src/boltz/` | 官方 Boltz-2 基座 | 仅改 2 文件 `+22/-1` 行 | 保持最小侵入，不堆业务代码 |
| `engine/` | ConforMix 引导采样引擎 | 仅保留默认 `RMSD` + `CustomCVWrapper`、`fk_log_g_clip`、`score_affinity_batch` | 严禁读取实验 Apo/Holo 结构作势函数输入 |
| `perception/` | `[Input]` 静态解剖与系综诊断 | DSSP、PAE、Fiedler 谱叶瓣、集体 ANM 过滤、配体/纯 Apo 空腔探测、逐 β 诊断 | 严格只用推理期可得信息 |
| `actions/` | `[Output]` 动作协议与安全沙盒 | `SamplingAction`、AST + SE(3) + Autograd 沙盒、窗口校验、`ActionExecutor` | 强制 `Rationale`，自定义代码必过四重沙盒 |
| `knowledge/` | `[Context]` 第一性原理与记忆 | 无 CV 公式泄漏物理原理、Playbook、`WorkingMemory`、`CaseBase` | 不向 LLM 泄漏预置启发式 CV 公式 |
| `custom_cvs/` | 蛋白专属 CV 源码仓库 | `CustomCVStore` 按 `<target_id>/round_XX_<name>.py` + `index.json` 归档 | 仅存储由推理期解剖驱动生成的可微代码 |
| `agent/` | LLM 闭环编排器 | Magpie/OpenAI 兼容客户端（本地代理绕过、5xx 退避）、自愈重试循环、CLI | 零泄漏运行，首轮强制双向探索 |
| `benchmarks/` | 独立事后评估与多蛋白套件 | `plotting.py`、`evaluate_cryptic.py`、`run_cryptic_suite.py` | **唯一允许读取实验 Apo/Holo `.cif` 的目录** |
| `tests/` | 单元测试与回归测试 | `37` 项 CPU 测试 | `pytest` 3.5s 内跑完 |

---

## 二、运行环境、依赖约束与已知环境坑点

1. **虚拟环境与包管理**：
   - 环境路径：`/home/ethan/boltz-2/.venv`（Python `3.12.16`，`torch 2.15.0+cu132`，`boltz 2.2.1` editable 安装至 `src/boltz/`）。
   - **重要**：`.venv` 内没有 `pip` 可执行文件，装包必须通过 `uv pip install --python /home/ethan/boltz-2/.venv/bin/python ...`（`uv` 位于 `/home/ethan/miniconda3/bin/uv`）。
2. **NumPy 版本硬约束（极易踩坑）**：
   - `pyproject.toml` 固定 `"numpy>=1.26,<2.0"`，因为 `boltz` 依赖的 `numba` 在 `numpy >= 2.1` 下直接报 `ImportError: Numba needs NumPy 2.1 or less`。
   - 任何时候通过 `uv pip install` 安装新包（尤其是 `matplotlib`、`scipy`、`scikit-learn`），**务必显式锁定 `"numpy==1.26.4"`**（当前已固定 `numpy==1.26.4`、`matplotlib==3.9.4`、`pytest==9.2.0`、`gemmi==0.6.5`）。
3. **无外部重型生物信息二进制依赖**：
   - `.venv` 中**未安装 `pymol` 与 `mdtraj`**。所有二级结构（DSSP）、SASA（Shrake-Rupley）、射线投射（`ray_cast`）、物理体检（断链/肽键/clash）和 CIF 读写均已用纯 PyTorch/NumPy + `gemmi` + `Bio.Align` 实现，后续模块也不应引入 `mdtraj`/`pymol` 硬依赖。
4. **网络代理与 MSA**：
   - 使用 `--use_msa_server`（`https://api.colabfold.com`）或 `git push` 时须设置：
     ```bash
     export HTTP_PROXY=http://127.0.0.1:7890
     export HTTPS_PROXY=http://127.0.0.1:7890
     ```
   - 调试无 MSA 蛋白时 YAML 中写 `msa: empty`；若既无本地 `.a3m` 也未传 `use_msa_server=True`，Boltz-2 的 `process_inputs` 会跳过该条导致 `manifest.records` 为空（`engine/runner.py` 已显式抛出友好 `RuntimeError`）。
5. **权重缓存与常见无害告警**：
   - 权重位于 `/home/ethan/.boltz/`：`boltz2_conf.ckpt`（2.29 GB）、`boltz2_aff.ckpt`（2.06 GB）、`mols/`、`ccd.pkl`、`boltz1_conf.ckpt`。**请勿清理该目录**。
   - GPU 推理时控制台会出现三类已知无害告警：`Lightning v2.5.0.post0 vs v2.5.0`、`pynvml: Not Supported`（WSL2 GPU 特性，cuEquivariance 回退默认配置）、`Generic kernel expects bias to be float32`。
   - `runner.py` 加载模型前会自动设置 `CUEQ_DEFAULT_CONFIG=1` 与 `CUEQ_DISABLE_AOT_TUNING=1` 避免内核 AOT 调优阻塞。

---

## 三、上游 `src/boltz/` 最小侵入改动与内部张量契约

### 1. 上游仅有的两处补丁（提交 `81fa395`）

1. **`src/boltz/model/modules/transformersv2.py`（L117–130，`+4/-1` 行）**：
   - 在 `DiffusionTransformer.forward` 中将 `if self.activation_checkpointing and self.training:` 改为 `if self.activation_checkpointing and (self.training or torch.is_grad_enabled()):`，并在 `torch.utils.checkpoint.checkpoint(...)` 补充 `use_reentrant=False`。
   - **关键隐蔽事实**：`boltz2_conf.ckpt` 保存的超参中，`score_model.token_transformer`、`atom_attention_encoder.atom_encoder.diffusion_transformer` 和 `atom_attention_decoder.atom_decoder.diffusion_transformer` 三个 `DiffusionTransformer` 的 **`activation_checkpointing` 默认加载即为 `True`**！因此 `engine/sampler.py` 的 `_diffusion_inference_guard` 必须对这三个模块**显式赋值** `mod.activation_checkpointing = bool(enable_checkpointing)`，并在 `finally:` 块恢复原值。
2. **`src/boltz/model/models/boltz2.py`（L402–425, L546–549，`+18/-0` 行）**：
   - 新增 `@torch.no_grad() def compute_trunk_and_conditioning(self, feats, recycling_steps=3) -> dict[str, Any]`，内部直接调用 `self.forward(feats=feats, recycling_steps=recycling_steps, return_trunk_only=True)`；
   - `forward()` 在计算完 `diffusion_conditioning` 后若 `return_trunk_only=True`，直接返回 `{"pdistogram", "s", "z", "s_inputs", "diffusion_conditioning"}`，跳过 `structure_module.sample` 与 `confidence_module`。与上游模板、接触条件、MSA、核函数逻辑 100% 单一来源无漂移。

### 2. Boltz-2 `feats` 核心张量精确契约（`featurizerv2.py`）

后续任何模块读写 `feats`（`Boltz2InferenceDataModule` 产出的 `batch`）必须遵循以下精确形状与编码：

| Key | 形状（`B=1` 批维度） | Dtype / 编码说明 |
| :--- | :--- | :--- |
| `atom_pad_mask` | `[1, M]` | `float32`（0/1），`M` 向上补齐到 `32` 的倍数（`atoms_per_window_queries=32`） |
| `token_pad_mask` | `[1, N_tok]` | `float32`（0/1），蛋白每残基 1 token，非聚合配体每重原子 1 token |
| `atom_to_token` | `[1, M, N_tok]` | one-hot `float32`，原子归属 token 索引 = `argmax(dim=-1)` |
| `mol_type` | `[1, N_tok]` | `int64`：`0=PROTEIN, 1=DNA, 2=RNA, 3=NONPOLYMER`（见 `boltz.data.const.chain_type_ids`） |
| `asym_id` | `[1, N_tok]` | `int64`，链编号（0-based） |
| `residue_index` | `[1, N_tok]` | `int64`，**链内 0-based 残基索引**！注意 `ProteinContext.atom_res_id` 与 `prot_res_id` 统一转为 **1-based**（`residue_index + 1`，填充原子为 `0`），以对齐 mmCIF `label_seq_id` / `auth_seq_id` |
| `token_to_center_atom` | `[1, N_tok, M]` | one-hot，蛋白 token 指向 `CA` 原子 |
| `token_to_rep_atom` | `[1, N_tok, M]` | one-hot，蛋白 token 指向 `CB`（Gly 回退 `CA`） |
| `atom_backbone_feat` | `[1, M, C]` | one-hot：`0=非骨架, 1=N, 2=CA, 3=C, 4=O`（`const.protein_backbone_atom_names = ['N','CA','C','O']`） |
| `ref_atom_name_chars` | `[1, M, 4, 64]` | one-hot，每字符编码为 `ord(c) - 32`，解码时过滤 `0` 后 `chr(idx + 32)` |

### 3. 上游 Boltz-2 中已绕开的隐蔽行为
- `src/boltz/model/loss/diffusionv2.py` L82：`weighted_rigid_align` 末尾硬编码 `aligned_coords.detach_()`，**不可用于可微 CV** -> 必须使用 `engine/alignment.py:differentiable_rigid_align`。
- `src/boltz/model/modules/diffusionv2.py` L384：`sample_ids.chunk(multiplicity % max_parallel_samples + 1)` 在整除时退化为单批 -> `engine/sampler.py` 改用 `torch.split(sample_ids, micro_batch_size)`。
- `Boltz2` 的 `structure_module` 全程强制在 `torch.autocast(..., enabled=False)`（FP32）下运行；Trunk 与 `confidence_module` 在 GPU 上用 `torch.autocast("cuda", dtype=torch.bfloat16)` 运行。

---

## 四、核心采样引擎 `engine/` 逐文件实现细节

### 1. `engine/config.py`
- **`SteeringConfig`**（关键默认值与约束）：
  - `mode`: `"tds_backprop" | "direct_x0" | "hybrid"`（默认 `"hybrid"`）
  - `num_sampling_steps = 200`, `num_particles = 5`, `step_scale = 1.0`, `gamma_mode = "boltz2_default" | "always_nonzero"`
  - `alpha = 15.0`, `alpha_schedule = "constant" | "cosine_log" | "linear"`, `tstart = 200`, `tstop = 20`, `grad_clip_norm = 10.0`
  - **FK/SMC 关键参数（经 Q27686 实测校准）**：
    - `use_fk_resampling = True`, `fk_lambda = 1.0`
    - **`fk_ll_weight = 0.0`**（默认 `0.0`！见第九节踩坑记录：大蛋白全局 CV 下高维 `ll_diff` 不可压过标量 `log_G`）
    - **`min_noise_var_for_fk = 0.1`**（当 `noise_var < 0.1` 时停止重采样与 `ll_diff`，防止低噪声步 $1/(2\nu)$ 爆炸）
    - `ess_threshold = 1.0 / 3.0`, `resample_strategy = "systematic"`
  - **显存控制**：`micro_batch_size = 1`, `inference_checkpointing = True`, `offload_trunk_to_cpu = True`
- **`CVSpec` / `PotentialFormSpec` / `ScheduleSpec`**：支持全量 JSON/YAML 序列化（`.to_dict()` / `.from_dict()`）。
- **`SamplingResult`**：含 `coords: Float[P, M, 3]`、`cv_values`、`confidence`、`traces`（`ess_trace`, `log_w_trace`, `energy_trace`, `resample_steps`, `grad_norm_trace`, `cv_trace/<name>`）、`filter_report`、`metadata`（含 `sampling_elapsed_sec`, `peak_vram_mb`, `beta`），并提供 JSON 安全的 `.summary_dict()`。

### 2. `engine/alignment.py`
- `differentiable_rigid_align(mobile_coords, target_coords, align_weights=None, align_mask=None, eps=1e-6, return_transform=False)`：
  - 若输入为 `float64` 则保持 `float64`（用于 `gradcheck`），否则在 `autocast(enabled=False)` 下升 `float32` 计算再转回原 dtype；
  - 对交叉协方差 $H = P^T W Q$ 加非对称对角微小抖动 `diag([1, 2, 3]) * eps`（`float64` 下 `eps * 1e-2`），彻底消除 `mobile == target` 等奇异值重合点的 SVD 反向 `NaN`；
  - 用非原地 `F_diag = stack([1, 1, sign(det(U @ Vh))])` 保证纯旋转 $\det(R) = +1$；
  - 用 `align_mask` 求 `(R, t)` 并作用于全部 `M` 个原子，天然支持核壳分离；`return_transform=True` 返回 `(aligned, R, mob_centroid, tgt_centroid)`。

### 3. `engine/smc.py`
- `compute_log_weights_normalized(log_w)` 含非有限值防护（局部 `-inf`/`nan` 钳制为 `min_finite - 50`）。
- `compute_ess(log_w)`：$1 / \sum W_p^2$。
- `resample_indices(weights, strategy)`：支持 `systematic`（最低方差）、`stratified`、`multinomial`。
- **`FeynmanKacResampler`**：
  - 增量势能：首步 $\log G_0 = -\lambda_{\text{fk}} E_0$，后续 $\log G_k = \lambda_{\text{fk}} (E_{k-1}^{\text{ancestor}} - E_k)$；
  - 累积权重：未重采样步保留 `log_w_carry = log_W + log(P)`，重采样后重置为 `0`；
  - **边界保护**：当 `ess_threshold > 0` 时判定条件为 `ess <= ess_threshold * P + 1e-4`（修复 `P=3, ess_threshold=1/3` 时阈值恰等于数学下界 `1.0` 导致永不触发的边界 bug）。

### 4. `engine/context.py`
- **`ProteinContext`** 核心字段：
  - 掩码：`atom_pad_mask`、`protein_atom_mask`、`lig_atom_mask`、`ss_atom_mask`（带 `ss_mask` 属性别名）、`ss_res_mask`、`backbone_valid_mask`、`ref_matched_mask`
  - 索引：`ca_idx [N_prot]`、`cb_idx [N_prot]`、`backbone_ncaco_idx [N_prot, 4]`（顺序 `N, CA, C, O`）、`lig_idx [N_lig]`、`lining_idx [N_lining] | None`（配体 5 Å 内壁 CB 索引）
  - 元信息：`atom_chain_id [M]`、`atom_res_id [M]`（1-based）、`prot_res_chain_id [N_prot]`、`prot_res_id [N_prot]`（1-based）、`ss_codes`、`atom_names`、`chain_names`、`ref_coords [M, 3]`、`feats`
  - **Perception 扩展字段**：`pae_blocks: Optional[list[dict]]`、`anm_modes: Optional[Tensor]`（`[K, N_prot, 3]`），由 `perception/anatomy.py` 自动注入供 `custom_cv` 直接读取。
- **纯 Python Kabsch-Sander DSSP**（`compute_dssp_ss_mask`）：按反平行 C=O 方向重建酰胺氢 $H_i = N_i + 1.01 \cdot \widehat{(C_{i-1}-O_{i-1})}$，计算 $E_{\text{HB}} = 27.888 \left(\frac{1}{r_{ON}} + \frac{1}{r_{CH}} - \frac{1}{r_{OH}} - \frac{1}{r_{CN}}\right) < -0.5\text{ kcal/mol}$，每供体最多保留 2 条最强氢键，判定连续 4-turn（`H`）与平行/反平行梯子桥（`E`）。已在理想螺旋、反平行 β-发夹及 117/384/499 aa 真实蛋白上验证准确。
- **零错位 CIF 加载**（`load_ref_coords_from_cif`）：用 `gemmi` 严格按 `(chain_name, 1-based res_id, atom_name)` 匹配写入 `Float[M, 3]`，未匹配/填充位 `ref_matched_mask=False`。

### 5. `engine/cv.py` & `engine/schedules.py`
- 统一自定义 CV 签名：`CustomCVFn = Callable[[Tensor, Tensor, ProteinContext], Tensor]`（输入 `coords [B, M, 3]`, `ref_coords [M, 3]`, `ctx`，输出 `Float[B]`）。
- 内置 4 种可微 CV + `CustomCVWrapper`：
  1. `RMSDCollectiveVariable`（`structured_only`, `subset_residues`, `align_residues`, `use_ca_only`, `include_ligand`, `ligand_weight`, `atom_weights`）
  2. `DomainDistanceCV`（两组残基/原子质心欧氏距离）
  3. `PocketVolumeProxyCV`（`lining_idx` 相对配体或内壁质心的 `rg` 或 `mean_radius`）
  4. `LiningSoftContactCV`（无对齐平滑接触数 $\sum \sigma(-(d_{ij}-r_0)/\sigma)$）
  5. `CustomCVWrapper`（内置 `.validate()` 自动校验返回类型、形状 `(B,)`、有限值、`requires_grad`、`autograd.grad` 无 NaN 与单步耗时 `< max_step_ms`）
- 3 种势能形式（`PotentialFormSpec`）：`harmonic` $s(\text{CV}-\beta)^2$、`flat_bottom` $s(\text{ReLU}(l-\text{CV})^2 + \text{ReLU}(\text{CV}-h)^2)$、`linear_push` $-s\cdot\text{sign}\cdot\text{CV}$。
- 4 种时间步调度（`engine/schedules.py`，自变量 `steering_t = 1 - step_idx / T` 从 `1.0` 递减至 `0.0`）：`constant`、`linear`、`cosine_log`、`piecewise`。

### 6. `engine/filtering.py`
- `FilterConfig` 默认阈值：`ca_min_dist=2.5`, `ca_max_dist=4.2`, `cn_min_dist=1.0`, `cn_max_dist=1.8`, `clash_cutoff=1.5`, `max_clashes=0`, `plddt_window_size=10`, `max_plddt_window_drop=0.15`, **`min_plddt_window=None`**（默认只查相对参考结构的滑动窗口降幅，避免无 MSA 末端在参考结构阶段即被绝对阈值误杀）。
- 非键 clash 检查自动排除同残基、同链相邻残基（`|res_i - res_j| <= 1`）以及同链配体内部共价原子对。

### 7. `engine/sampler.py`（`GuidedAtomDiffusionSampler`）
核心每步循环（`step_idx = 0 .. T-1`，逆向步 `rev_t = T - step_idx`，`steering_t = 1 - step_idx / T`）：
1. **先校验自定义 CV，再设置随机种子**：确保 `alpha=0, use_fk_resampling=False` 与 `potential=None` 共享完全相同的 RNG 流（误差 `< 1e-6`）。
2. **上下文守卫 `_diffusion_inference_guard`**：冻结 `atom_diffusion` 全部权重 `requires_grad_(False)`，并对 3 个 `DiffusionTransformer` 显式设置 `activation_checkpointing = bool(enable_checkpointing)`，退出时恢复原值。
3. **同步 SE(3) 增强**：若 `coordinate_augmentation_inference=True`，居中并随机旋转平移 `atom_coords`，同步用相同 `random_R` 旋转上一步漂移 `prev_drift`。
4. **Churn 加噪**：`t_hat = sigma_tm * (1 + gamma)`，`noise_var = noise_scale^2 * (t_hat^2 - sigma_tm^2)`，`x_noisy = atom_coords + sqrt(noise_var) * randn`。
5. **按需微批去噪与反传**：仅当 `tstop <= rev_t <= tstart`、`alpha_t > 0`、`step_idx < T-1` 且 `mode in ("tds_backprop", "hybrid")` 时开启 `torch.enable_grad()`，按 `torch.split(sample_ids, micro_batch_size)` 分微批计算 `x0_hat` 与 `g = d(-E)/d(x_noisy)`，微批结束立即 `.detach()` 释放计算图；窗口外全程 `torch.no_grad()`。
6. **梯度清洗与每原子 RMS 裁剪**：`nan_to_num` + `atom_mask` 掩码 + 按有效原子 RMS 裁剪至 `grad_clip_norm`。
7. **FK/SMC 重采样**：仅当 `noise_var >= min_noise_var_for_fk` 时允许 `ll_diff` 与重采样；`ll_diff` 乘 `fk_ll_weight` 且严格掩码在有效原子上。
8. **逆向更新与坐标系一致性**：若 `alignment_reverse_diff=True`，无梯度刚体对齐 `x_noisy` 至 `x0_hat` 并用**同一旋转矩阵 `R_align` 旋转 `tds_grad`** 防止坐标系错位；最后叠加 `drift = drift_tds + drift_direct + drift_phys`（`mode="hybrid"` 才启用 Boltz-2 原生物理势 GD 更新）。

### 8. `engine/runner.py` & `engine/cli.py`
- **`Boltz2GuidedRunner`** 四阶段显存驻留切换（`_set_stage_residency`）：
  - `"trunk"`：仅将 `input_embedder`, `s_init`, `z_init_*`, `rel_pos`, `token_bonds*`, `contact_conditioning`, `*_recycle`, `template_module`, `msa_module`, `pairformer_module`, `distogram_module`, `diffusion_conditioning`, `bfactor_module` 驻留 GPU，`structure_module` 与 `confidence_module` 放 CPU；
  - `"diffusion"`：仅 `structure_module`（~0.76 GB FP32）与 `TrunkCache` 驻留 GPU；
  - `"confidence"`：仅 `confidence_module` 驻留 GPU，以 `run_sequentially=True` 逐样本评分；
  - `"cpu"`：全部卸载回 CPU 并 `torch.cuda.empty_cache()`。
- **`sweep_betas` 优化**：先在 `"diffusion"` 状态下采完所有 $\beta$，再统一一次性切 `"confidence"` 评分，避免重复 CPU↔GPU 模型搬运。
- **`save_results`**：直接复用上游 `BoltzWriter` 输出 `.cif/.pdb`、`confidence_*.json`、`plddt_*.npz`，并附带 `steering_metadata.json`。
- **`score_affinity(...)`**：独立函数，在 16 GB GPU 上调用前须先 `runner.unload_model()`，再串行加载 `boltz2_aff.ckpt`，将目标坐标写入 `pre_affinity_<id>.npz` 跑亲和力预测并在 `finally:` 卸载释放显存。

---

## 五、感知诊断模块 `perception/` 逐文件实现细节

| 文件 | 核心入口 | 算法与输出契约 |
| :--- | :--- | :--- |
| `perception/anm.py` | `compute_anm_modes(ca_coords, res_ids, n_modes=5, cutoff=15.0)` | 构建对称 $3N\times 3N$ ANM Hessian（$3N \le 2400$ 用 `scipy.linalg.eigh(subset_by_index)`，更大用稀疏 `eigsh`），剔除 6 个刚体零模态，计算每模态 Bruschweiler collectivity $\kappa = \frac{1}{N}\exp(-\sum p_i\ln p_i)$、热点区间、正/负反向耦合刚体块，自动分类 `domain_hinge` / `cavity_breathing` / `local_loop` |
| `perception/pocket.py` | `analyze_pocket_environment(ctx, coords, custom_pocket_residues)` | 若有配体以配体质心为原点（否则用 `custom_pocket_residues`）；划分 `0-5A / 5-10A / 10-15A` 三圈层及各圈层 DSSP 统计；256 条 Fibonacci 球面射线精确求射线-原子球交点（`atom_radius=1.7 Å, max_dist=15 Å`）得 `burial_fraction` 与 `openness_score`；92 点纯 NumPy Shrake-Rupley SASA（`probe=1.4 Å`）；提取 `6-9 Å` 且 `|i-j| >= 4` 的临界 `Cβ-Cβ` 接触对 |
| `perception/anatomy.py` | `analyze_static_anatomy(ctx, target_id, confidence, affinity, enrich_ctx=True)` | 汇总 DSSP 连续分段、pLDDT 低置信度柔性环（`< 0.70`）、基于对称化 PAE（回退空间距离）的 `average`-linkage 结构域聚类与高 PAE 非对角块、配体域内/域间位置判定；`enrich_ctx=True` 时把 `pae_blocks` 与 `anm_modes` 直接写回 `ctx` |
| `perception/ensemble.py` | `diagnose_ensemble(ctx, results_by_beta, anm_result=...)` | 对齐至 `ctx.ref_coords` 计算逐残基 RMSF 热点与口袋占比；计算 Cα 距离矩阵前 3 个主成分及 `pc1_beta_spearman` 单调性；计算系综主笛卡尔位移向量与 ANM 前 5 模态的余弦重合度 `max_cosine_overlap`；统计目标达成率、物理通过率、SMC ESS、口袋 $R_g$/配体位移演化；自动产出供 Playbook 消费的 `diagnostic_flags` |
| `perception/report.py` | `StaticAnatomyReport`, `EnsembleDiagnosticReport` | 均提供 `.to_dict()`, `.to_json()`, `.to_markdown()` |

### `diagnose_ensemble` 自动生成的 `diagnostic_flags` 清单
- `low_physical_pass_rate`：`pass_rate < 0.70`
- `high_clash_rate`：`clash_rate > 0.25`
- `plddt_collapse`：`plddt_drop_rate > 0.25`
- `under_achieved_beta`：所有 $|\beta| \ge 1.0$ 目标的平均 `achievement_ratio < 0.65`
- `off_pocket_rmsf_dilution`：含配体时 `rmsf_pocket_fraction < 0.12` 且 `rmsf_global_mean > 1.0`
- `non_monotonic_pca_progression`：`pc1_beta_spearman < 0.5`
- `smc_particle_degeneracy`：`min_ess < 1.25`

---

## 六、动作协议与安全沙盒 `actions/` 逐文件实现细节

1. **`actions/schema.py`**：
   - `SamplingAction` 包含：`rationale`（必填 `diagnosis` / `hypothesis` / `expected_effect`）、`steering`（`SteeringConfig`）、`native_knobs`（`BoltzNativeKnobs`）、`cvs`（`list[CVSpec]`）、`custom_cv`（可选 `CustomCVPluginSpec`）、`beta_values`、`particles_per_beta`、`relay_ref_cif`、`stop`、`stop_reason`。
   - `.signature()` 生成规范化 JSON 指纹供 `WorkingMemory` 查重。
   - `get_action_json_schema()` 导出可直接注册给 DeepSeek / OpenAI Tool Calling 的标准 JSON Schema。
2. **`actions/validator.py`**：
   - 强制校验：Rationale 三个字段长度 `>= 5`；`alpha in [0, 500]`；`step_scale in [0.5, 2.5]`；`tstart <= num_sampling_steps`；`num_particles <= 64`；总预算 `n_targets * num_particles <= max_total_samples`（默认 `256`）；`native_knobs.method` 属于 `const.method_types_ids`；残基编号不越界；`flat_bottom` 满足 `low <= high`；`relay_ref_cif` 文件存在。
   - 软告警：大蛋白（`>= 350 aa`）`micro_batch_size > 2` 告警；大蛋白全局 RMSD 且 `fk_ll_weight > 0` 告警。
3. **`actions/sandbox.py`**：
   - AST 静态审计（`audit_custom_cv_ast`）：禁止所有 `Import`/`ImportFrom`，禁止 `_FORBIDDEN_NAMES`（`eval`, `exec`, `open`, `os`, `sys`, `subprocess`, `getattr`, `globals`, `__import__` 等），禁止访问任何 `__` 开头属性，强制存在恰好 3 参数的 `def custom_cv(coords, ref_coords, ctx):`。
   - 运行时仅向受限命名空间注入：`_SAFE_BUILTINS` + `torch` + `F`（`torch.nn.functional`）+ `math` + `Tensor` + `ProteinContext` + `differentiable_rigid_align`。
   - 随后立即调用 `CustomCVWrapper.validate()` 在样本张量上校验输出形状、有限值、`autograd.grad` 及单步耗时（默认 `< 500 ms`）。
4. **`actions/executor.py`**：
   - `compile_action(action, ctx)` 合并 `native_knobs` 至 `SteeringConfig`，若指定 `relay_ref_cif` 则重建 `ProteinContext` 并继承 `pae_blocks`/`anm_modes`，组装内置 + 自定义复合势。
   - `ActionExecutor.execute(round_idx, action, cache, ctx)` 在 `out_root/round_XX/` 下默认落盘：
     - `action.json`
     - `ensemble_coords.npz`（含 `sample_coords [N, M, 3]`, `sample_ca [N, N_prot, 3]`, `sample_betas [N]`, `ref_coords`, `ref_ca`, `ca_idx`, `atom_pad_mask`）
     - `beta_*/`（各 $\beta$ 的 `.cif`、`confidence_*.json`、`plddt_*.npz`、`steering_metadata.json`）
     - `execution_summary.json`

---

## 七、知识与记忆模块 `knowledge/` 逐文件实现细节

1. **`knowledge/domain_knowledge.py`**：
   - `BOLTZ2_PHYSICS_GUIDE`（5 条核心物理与工程规律）、`CONFORMATIONAL_MOTION_PRINCIPLES`（`domain_hinge`, `cavity_breathing`, `local_loop`, `transporter_gate`, `fold_switching` 五类运动设计原则与避坑点）、`GOOGLE_SCIENTIFIC_PLUGINS_INDEX`（本机 5 个 Google 官方科学插件 WSL 路径索引）。
2. **`knowledge/playbook.py`**（8 条可自动匹配规则，按 `priority` 排序）：
   - `PB01_OFF_POCKET_DILUTION`（P1）：离口袋 RMSF 稀释 -> 换无对齐接触势/口袋体积势或核壳分离
   - `PB02_DOMAIN_HINGE_MASK`（P1）：检测到多域 PAE 或 ANM 铰链 -> 用全局 `structured_only=True` RMSD（`alpha=45-60, always_nonzero, fk_ll_weight=0`）或 `DomainDistanceCV`
   - `PB03_PHYSICAL_COLLAPSE`（P1）：通过率低/clash 高/pLDDT 崩塌 -> 切 `hybrid`、降 `alpha` 25–40%、紧 `grad_clip_norm`、提前 `tstop`
   - `PB04_UNDER_ACHIEVED_LARGE_PROTEIN`（P2）：`>=250 aa` 欠达标 -> 提 `alpha` 至 40–70、`always_nonzero`、`fk_ll_weight=0`
   - `PB05_SMC_DEGENERACY`（P2）：`min_ess < 1.25` -> 关 `ll_diff`、保底 `min_noise_var_for_fk>=0.1`、适度 `fk_lambda` 或加粒子
   - `PB06_NON_MONOTONIC_PCA`（P3）：PCA 非单调 -> 换方向性 CV（`DomainDistanceCV` / ANM 投影 `custom_cv`）或接力采样
   - `PB07_BURIED_POCKET_INIT`（P2）：首轮闭合口袋（`burial >= 0.75`） -> `hybrid` + `PocketVolumeProxyCV` + `LiningSoftContactCV`
   - `PB08_RELAY_OPPORTUNITY`（P4）：高质量单调进展 -> 可接力采样或满足条件停止
3. **`knowledge/memory.py`**（`WorkingMemory`）：
   - 持久化单蛋白每轮 `(round_idx, action_signature, action_summary, rationale, metrics, diagnostic_flags, artifact_dir, best_sample_cif)`；
   - `detect_warnings()` 自动检出：完全重复动作（`duplicate_action_detected`）、$\alpha$ 连续正负来回震荡（`alpha_oscillation_detected`）、连续两轮 RMSF 增量 `< 0.1 Å` 且通过率未升（`stagnation_detected`）。
4. **`knowledge/case_base.py`**（`CaseBase`）：
   - `CaseFingerprint` 将 `StaticAnatomyReport` 映射为 10 维向量 `[num_residues/500, has_ligand, structured_fraction, num_domains/3, ligand_at_interface, pocket_burial_fraction, anm_top_collectivity, onehot(motion_class)]`，按余弦相似度召回 Top-K（支持 `exclude_target_id` 防止自我泄漏）。
   - 预置 3 个种子案例：`Q27686_pyruvate_kinase_hinge`、`cryptic_pocket_expansion_complex`、`local_gating_loop_coreshell`。
5. **`knowledge/assembler.py`**（`ContextAssembler`）：
   - `build_context(anatomy, ensemble, working_memory, top_k_cases=2, include_plugin_index=False)` 一键返回 `AgentContextBundle`（支持 `.to_markdown()` 和 `.to_dict()`）。

---

## 八、独立事后评估与绘图 `benchmarks/plotting.py`

- **双输入兼容**：
  - `--npz <path> --fasta <fasta_or_yaml>`：直接读取 `ActionExecutor` 或实验脚本落盘的 `ensemble_coords.npz`（支持 `sample_ca` 或 `sample_coords + ca_idx`，可选 `ref_ca`）；
  - `--cif_dir <dir>`：递归扫描 `.cif` 目录并自动从路径正则解析 `beta_*` / `target_*`。
- **参考结构链选择**：`--ref /path/to/1pkl.cif:B` 指定链名；不带 `:CHAIN` 时按 BLOSUM62 全局比对得分自动选择最佳蛋白链。
- **双图口径（严格对齐 `conformix-ethan`）**：
  - `plot_rmsd_scatter()`：计算样本对 `ref_x`、`ref_y` 的 Kabsch Cα RMSD，按 $\beta$ 用 `viridis` 着色，绘制斜率 `-1` 下界虚线、参考蓝钻与默认预测红星；
  - `plot_pca_scatter()`：在样本与全部参考结构的公共对齐 Cα 位置上计算两两距离矩阵上三角（单位换算为 nm 以对齐 `mdtraj` 数值尺度），做 2D SVD-PCA 并投影所有参考结构，当参考数 `>= 2` 时自动翻转 PC1 符号使 `ref[0]` 在左、`ref[1]` 在右。

---

## 九、RTX 4070 Ti SUPER（16 GB）实测经验、已踩坑点与调参基线

### 1. 已发现并修复的 7 个真实大坑（后续开发切勿再踩）

1. **大蛋白高维 `ll_difference` 淹没标量 `log_G` 且低噪声步爆炸**（最隐蔽）：
   - 现象：在 499 aa（3,808 原子 = 11,424 维）且 `gamma_mode="always_nonzero", tstop=0` 时，尾部几步 `noise_var` 跌至 `~5e-5`，导致 `ll_diff = (eps² - (eps + prev_drift)²) / (2 * noise_var)` 放大 $10^4\times$ 且随原子数线性增长，把真正朝目标移动（`prev_drift` 较大）的粒子全部杀光、把卡在 apo 原地的粒子克隆成单点。
   - 解决：`SteeringConfig` 默认 `fk_ll_weight = 0.0`、`min_noise_var_for_fk = 0.1`。
2. **`boltz2_conf.ckpt` 默认 `activation_checkpointing=True`**：
   - `_diffusion_inference_guard` 必须显式写 `True`/`False` 并恢复原值，不能只在 `True` 时写。
3. **`P=3, ess_threshold=1/3` 边界永不重采样**：
   - `1/3 * 3 = 1.0` 恰等于 ESS 理论下界，`ess < 1.0` 永远为假。已改为 `ess <= ess_threshold * P + 1e-4`。
4. **自定义 CV 沙盒 `torch.randn` 污染同种子 RNG 流**：
   - 必须在 `torch.manual_seed(cfg.seed)` **之前**执行 `potential.validate_custom_cvs()`，保证 `alpha=0` 与无引导逐位一致。
5. **`FilterConfig.min_plddt_window=0.50` 误杀无 MSA / 无序末端**：
   - 已改默认 `min_plddt_window=None`，默认仅检查相对参考结构的 10 残基滑动窗口降幅 `max_plddt_window_drop=0.15`。
6. **`uv pip install matplotlib` 偷偷把 `numpy` 升到 2.5 破坏 `numba`**：
   - 始终锁定 `numpy==1.26.4` 与 `matplotlib<3.10`。
7. **只存标量不存坐标导致无法二次做 PCA/口袋分析**：
   - 现已由 `AGENTS.md` 约束 5 与 `ActionExecutor` 强制默认落盘全原子 + Cα `.npz` 坐标。

### 2. RTX 4070 Ti SUPER（16 GB）实测显存与吞吐表

| 体系规模 | 原子数 `M` | 模式 / 配置 | 峰值显存 | 吞吐参考 | 关键验证结论 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| 117 aa 单蛋白 | `928` | `direct_x0` (`T=100, P=3, mbs=1`) | `1,142 MB` | `11.5 s` | 速度快 3×，但方差大且出现 1 clash |
| 117 aa 单蛋白 | `928` | `tds_backprop / hybrid` (`T=100, P=3, mbs=1`) | `1,181 MB` | `37.5–38.0 s` | `beta=0/2/4/6 -> 1.58/2.39/4.41/5.74 Å`，0 clash |
| 117 aa + 小分子 | `960` | `hybrid` (`PocketVolumeProxyCV + LiningSoftContactCV`) | `1,231 MB` | `14.0 s` (`T=50, P=2`) | 口袋 $R_g$: `7.29 → 8.80 Å`（目标 `8.79 Å`），接触 `5.21 → 4.36` |
| 384 aa + 小分子 | `2,976` | `tds_backprop / hybrid` (`T=20, P=2–3, mbs=1`) | `1,824 MB` | `4.9–8.2 s` | DSSP `H=172/E=53`，`pLDDT=0.903–0.908`，`pass=1.0` |
| 499 aa Q27686 | `3,808` | `tds_backprop` (`T=40, P=10, mbs=2, ckpt=True`) | **`2,451 MB`** | **`34.5 s` / β** | 斜率 `-1` 直抵 `3hqp`（`1.00 Å`），PC1=`83.5%`，与 ANM1 重合度 **`0.870`** |
| 263 aa P62593 + CBT (`score_affinity_batch`) | `2,068` | `boltz2_aff.ckpt` 串行加载，单次评 3 构象（`T_aff=40, samples=2`） | **`7,050 MB`** | **`39.1 s` / 3 构象** | `affinity_probability_binary`: Holo `0.2648` > Closed Apo `0.2518` > Hyper-open `0.2416`，退出自动释放显存 |
| 600 aa 24 层 TF 压测 | — | `ckpt=False` vs `ckpt=True` (`mbs=1`) | `2,611 → 1,483 MB` | — | 反传激活显存 `1,253 → 120 MB`（**10.4× 压缩**），梯度逐位一致 |

### 3. 本阶段新发现并已固化的 9 个实战踩坑（切勿回退）
8. **Boltz-2 逐步 SE(3) 随机旋转导致非旋转不变 `custom_cv` 符号翻转**：已在 `CustomCVWrapper.validate()` 强制加入确定性刚体变换 SE(3) 不变性检测，20 ms 内拦截非不变代码。
9. **高置信闭合蛤壳蛋白 PAE 合并为单域**：单靠 `pae_threshold=8.0` 会把 P19491/P0AEX9 判为单域并诱导 LLM 误加全局 `core_rmsd_guard` 锁死叶瓣。现已通过 Fiedler 谱二分（`lambda2 < 0.030, ncut < 0.12`）与 `inter_lobe_cleft` 自动识别双叶。
10. **零泄漏下未知替代态方向（更开 vs 更闭）**：如 `P19491` 结合拮抗剂 `1FTL_A` 本身更张开、`1MY1_C` 更闭合；`P0AEX9` 默认预测更张开、Holo `1FQC_A` 更闭合。已强制首轮对相对坐标型 CV 双向扫描正负 `beta_values`。
11. **高噪声早期步 `log_G` 尖峰致 `min_ess≈1.0` 单分支克隆**：已在 `SteeringConfig` / `FeynmanKacResampler` 加入 `fk_log_g_clip=2.5` 对称截断，彻底消除 `P69441` 与 `P0AEX9` 上的早期退化。
12. **网关 JSON 尾部多余字符 / 字符串布尔 `"false"` / 本地代理劫持 / mmCIF `auth_asym_id` 错位**：已分别在 `agent/llm_client.py`（`raw_decode` + `trust_env=False` + `429/5xx` 指数退避）、`actions/schema.py`（`_parse_bool`）和 `benchmarks/plotting.py`（序列一致性 `<0.50` 自动回退最优匹配链）中彻底修复。
13. **推理模型 `reasoning_effort=high` 耗尽 `max_tokens=8192` 导致工具 JSON 截断**：已将 `LLMConfig.max_tokens` 提升至 `16384`，并在 `agent/llm_client.py` 检测 `finish_reason == "length"` 时自动逐级降档 `reasoning_effort`（`high -> medium -> low -> None`）重试。
14. **切换 `native_knobs.method` 至 `"solution nmr"` / `"md"` 时沿用 X-ray `ref_plddt` 误报 `plddt_collapse`**：NMR/MD 先验天然预测较低基线 pLDDT（~0.80 vs X-ray ~0.95），`rebuild_trunk_for_method(..., ref_coords=...)` 现已在新方法 Trunk 下自动重算 `ref_plddt` 保证同口径过滤。
15. **个别数值爆炸粒子污染全系综 RMSF/PCA/ANM 诊断**：`diagnose_ensemble()` 现自动隔离非有限、质心半径 `> 300 Å` 或相邻 Cα 跃变 `> 25 Å` 的爆炸离群粒子计算几何诊断，同时在 `physical_health` 如实汇报全样本通过率与 `exploded_outliers_excluded`。
16. **高噪声早期步 `step_scale * dt_pos * alpha_t * tds_grad`（`dt_pos ~ 80 Å`）单步放大至千埃级引发爆炸**：已在 `SteeringConfig` 新增 `max_step_drift_rms=25.0`，并在 `GuidedAtomDiffusionSampler` 对 TDS 漂移增量按每步动态上限 `min(0.5 * t_hat + 2.0, max_step_drift_rms)` 做逐粒子 RMS 限幅，彻底杜绝坐标爆炸。

### 4. 按蛋白规模与运动类型的实测起手超参基线

| 场景 | 推荐 `mode` | 推荐 `alpha` | `gamma_mode` / `[tstart, tstop]` | `fk_lambda` / `fk_ll_weight` | `micro_batch_size`（16 GB） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 短/中蛋白全局 RMSD（`<250 aa`） | `hybrid` 或 `tds_backprop` | `15–25` | `boltz2_default`, `[T, T/10]` | `1.0 / 0.0` | `2–4` |
| 大蛋白铰链/全局 RMSD（`350–600 aa`，如 Q27686） | `tds_backprop` 或 `hybrid` | `45–60` | `always_nonzero`, `[T, 0]` | `2.0 / 0.0` | `1–2` |
| 隐秘口袋膨胀 / 蛋白-配体诱导契合 | `hybrid`（开原生物理势） | `10–20` | `boltz2_default`, `[T, T/10]` | `1.0 / 0.0` | `1–2` |
| 局部门控环（核壳分离 RMSD） | `hybrid` | `15–25` | `boltz2_default`, `[T, 10]` | `1.0 / 0.0` | `2` |
| 快速大批量初筛或超长蛋白（`>800 aa`） | `direct_x0` | `5–10` | `boltz2_default`, `[T, 10]` | `1.0 / 0.0` | `2–4` |

---

## 十、`agent/` 闭环调用与后续演进方向

完整闭环已封装在 `agent/orchestrator.py`（`AdaptiveSamplingAgent`）与 `agent/cli.py`，直接调用即可：

```bash
export HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890 NO_PROXY=127.0.0.1,localhost
/home/ethan/boltz-2/.venv/bin/python -m agent.cli target.fasta \
  --target_id P62593 --out_dir ./agent_runs/P62593 --custom_cv_root ./custom_cvs \
  --base_url http://127.0.0.1:3425/v1 --api_key magpie --model group/deepseek-flash \
  --max_rounds 3 --sampling_steps 40 --num_particles 5 --use_msa_server
```

### 后续演进方向
1. **自动 `score_affinity_batch` 闭环反馈**：将 `score_affinity_batch()` 接入多轮循环的可选开关（卸载 `boltz2_conf` → 批量评每组 $\beta$ 代表构象亲和力 → 写回 `EnsembleDiagnosticReport.confidence_evolution`）。
2. **跨蛋白 `CaseBase` 自动沉淀**：在多蛋白套件跑完后，自动把高通过率、高单调性的成功蛋白专属 CV 摘要写入持久化 `CaseBase`。
3. **`native_knobs.method` 动态切换**：当 Agent 在动作中切换 X-ray / NMR / MD 实验条件时，支持轻量重建 `TrunkCache`。
