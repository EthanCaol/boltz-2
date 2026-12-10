# `.agents` 目录说明

本目录用于存放本项目专属的 Agent 技能（Skills）、提示词模板与工作流配置。

## 目录规划

- `.agents/skills/`：本项目自定义的可复用技能（如单蛋白结构体检、系综诊断、Boltz-2 引导势函数构造与校验、无泄漏评测等）。

## 关联外部科学插件（Google 官方插件）

除本项目自定义 Skill 外，本机已安装的外部科学领域插件位于：

- Windows：`C:\Users\16770\.gemini\config\plugins\`
- WSL：`/mnt/c/Users/16770/.gemini/config/plugins/`

包含 `structural-biology`、`chemistry`、`scientific-literature`、`science-overview`、`genomics` 五个插件包，具体路径与高相关 Skill 列表见根目录 `AGENT_DESIGN.md`。
