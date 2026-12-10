# `custom_cvs/` — LLM-Designed Protein-Specific Collective Variables

本目录用于集中存放 **LLM Agent 针对单个蛋白从第一性原理自动设计的可微集合变量（Collective Variables, CV）**。

系统内置仅保留默认 `rmsd`（`RMSDCollectiveVariable`），其余所有面向特定蛋白/口袋/结构域的引导势函数均由 LLM 基于推理期解剖报告（`perception/`）与系综诊断动态编写，通过 `actions/sandbox.py` 的 AST 静态审计与 PyTorch 自动求导校验后，自动归档至本目录：

```text
custom_cvs/
└── <target_id>/
    ├── index.json                 # 该蛋白历轮设计的 CV 元数据、校验指标与采样诊断摘要
    ├── round_01_<cv_name>.py      # 可独立复用、附带完整 Rationale 与参数头注释的 CV 源码
    └── round_02_<cv_name>.py
```

## 函数签名契约

每个保存的 `.py` 文件均包含一个可直接被 `actions.sandbox.compile_and_validate_custom_cv()` 加载的纯 PyTorch 函数：

```python
def custom_cv(coords, ref_coords, ctx):
    """
    Args:
        coords:     FloatTensor[B, M, 3]  当前去噪预测全原子坐标 x0_hat（带梯度）
        ref_coords: FloatTensor[M, 3]     参考构象全原子坐标
        ctx:        ProteinContext        索引/掩码/DSSP/PAE/ANM 上下文
    Returns:
        FloatTensor[B]                    每个采样粒子的标量集合变量值（可微、无 NaN）
    """
```
