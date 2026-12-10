# AGENTS.md

本文件为在本仓库中协作的 Agent 提供项目背景、环境配置、代码结构与开发约定。

## 项目定位

本仓库基于官方 **Boltz-2**（`upstream: https://github.com/jwohlwend/boltz.git`）派生，目标是构建**面向单蛋白的自适应构象采样 Agent 系统**（重点面向隐秘口袋与蛋白质多构象探索），核心设计围绕 **Input（结构与系综感知诊断）**、**Output（标准化动作与可微势函数接口）** 和 **Context（领域知识与动态经验库）** 三部分展开。

详细设计方案见根目录的 `AGENT_DESIGN.md`；Boltz-2 集成 ConforMix 采样组件实现方案见 `CONFORMIX_INTEGRATION_PLAN.md`；**已落地模块的完整实现细节、张量契约、踩坑记录与实测调参基线见 `ARCH.md`（动手前优先查阅，减少重复翻源码）**。

## 开发环境与运行方式

- **操作系统与目录**：WSL `Ubuntu-26.04`，项目路径 `/home/ethan/boltz-2`
- **GPU**：NVIDIA GeForce RTX 4070 Ti SUPER（16 GB VRAM）
- **Python 虚拟环境**：`/home/ethan/boltz-2/.venv`（Python 3.12，`boltz 2.2.1` editable 安装，`torch 2.15.0+cu132`）
  ```bash
  source /home/ethan/boltz-2/.venv/bin/activate
  ```
- **模型权重与词典缓存**：默认位于 `/home/ethan/.boltz`（已预下载 `boltz2_conf.ckpt`、`boltz2_aff.ckpt`、`mols.tar` 及解压后的 `mols/`；请勿误删该目录中保留的旧缓存文件）
- **网络与代理（上海环境）**：
  - 本地代理地址为 `http://127.0.0.1:7890`（出口新加坡）。
  - Git、元数据、小包下载与 `--use_msa_server` 默认通过代理：
    ```bash
    export HTTP_PROXY=http://127.0.0.1:7890
    export HTTPS_PROXY=http://127.0.0.1:7890
    ```
  - 下载大文件（如权重或大型 wheel）时，先测试直连速度，若直连较慢或超时再切换至 `7890` 代理。

## 上游 Boltz-2 关键源码索引

- 推理期 Steering Potentials：`src/boltz/model/potentials/potentials.py`
- 参数时间步调度器：`src/boltz/model/potentials/schedules.py`
- Boltz-2 扩散采样模块：`src/boltz/model/modules/diffusionv2.py`
- 扩散条件编码模块：`src/boltz/model/modules/diffusion_conditioning.py`
- Boltz-2 模型主封装：`src/boltz/model/models/boltz2.py`
- CLI 推理入口与参数定义：`src/boltz/main.py`

## 本地参考仓库

- `drorlab/conformix`：`/home/ethan/conformix`（ConforMix 原版实现，参考 TDS/SMC 引导采样与过滤逻辑）
- `conformix-ethan`：`/home/ethan/conformix-ethan`（作者自改版 ConforMix，含 `datasets/` 基准数据、RMSD/PCA/口袋分析脚本与对照势函数）
- `aqlaboratory/confornets`：`/home/ethan/confornets`（基于潜在表示的构象控制参考实现）

## 架构与开发约束

1. **与上游 Boltz-2 解耦**：新增的 Agent、感知工具、动作接口、知识库与基准评测脚本放在顶层独立模块目录中（规划见 `AGENT_DESIGN.md`），避免将业务代码直接堆入 `src/boltz/`，仅在确有必要扩展底层扩散/引导钩子时对上游做最小改动。
2. **严格的无泄漏原则**：
   - 采样算法与单蛋白推理流程只能使用推理时可得信息（蛋白序列、配体 SMILES/CCD、Boltz-2 默认预测及其置信度/亲和力输出、基于预测结构的物理/几何分析）。
   - 实验 Apo/Holo 真实结构仅用于独立基准评估（或在明确标注的对照调试模式中使用），严禁作为采样势函数或推理模型的输入。
3. **Skill 管理**：
   - 本项目专属的 Agent Skills 统一放置在 `.agents/skills/` 下。
   - 本机已安装的 Google 官方科学领域插件位于 Windows 路径 `C:\Users\16770\.gemini\config\plugins\`（WSL 内对应 `/mnt/c/Users/16770/.gemini/config/plugins/`），详细清单见 `AGENT_DESIGN.md`。
4. **Git 远端约定**：
   - `origin`：`git@github.com:EthanCaol/boltz-2.git`（个人开发与推送远端）
   - `upstream`：`https://github.com/jwohlwend/boltz.git`（官方上游，仅用于同步参考）
   - 不要将 `.venv/`、`boltz_results_*/`、临时实验输出或大体积权重文件提交到仓库。
5. **实验与采样产物默认落盘**：
   - 任何 GPU 采样、基准验证或探索实验脚本，都必须将采样构象的原始三维坐标（`.cif` 与/或坐标 `.npz`）、默认参考结构、配置及元数据一并落盘，严禁只保存汇总标量（如仅存 RMSD 均值/JSON），以确保后续 RMSD、PCA、口袋几何或置信度二次分析可直接复用，无需重复消耗 GPU 重跑。

## 交互与文风规范

- 需求或设计细节存在歧义时，先向用户简短确认，达成一致后再动手改动。
- 文档与注释使用平实准确的说明文，含反斜杠的路径或表达式一律使用反引号或代码块包裹。
