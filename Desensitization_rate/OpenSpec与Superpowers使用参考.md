# OpenSpec 与 Superpowers 使用参考

> 本文整理自 [如何将 OpenSpec 与 Superpowers 技能系统无缝集成](https://www.toutiao.com/article/7626398793113666067/)，并结合本仓库 `openspec/schemas/embedded-superpowers` 的落地配置，便于日常查阅。

---

## 1. 一句话结论

**OpenSpec 管流程与产物，Superpowers 管方法论；二者通过 Schema 的 `instruction` 字段解耦集成，不改任何源码。**

| 系统 | 角色 | 本仓库位置 |
|------|------|------------|
| OpenSpec | 规范驱动工作流：proposal → specs → design → tasks → apply → archive | `.cursor/skills/openspec-*`、`openspec/` |
| Superpowers | 工程方法论技能：头脑风暴、写计划、TDD、子代理等 | Cursor 插件 skills 目录 |
| 集成层 | Schema `instruction` 强制「先读技能再干活」 | `openspec/schemas/embedded-superpowers/schema.yaml` |

---

## 2. 为什么要这样集成

### 2.1 两个系统各自独立

- OpenSpec 不知道 Superpowers 的存在
- Superpowers 不知道 OpenSpec 的工作流
- 理想状态：**零源码依赖、可独立升级**

### 2.2 传统方案的问题

| 方案 | 做法 | 问题 |
|------|------|------|
| 代码集成 | 在 OpenSpec 里直接调用 Superpowers | 耦合、升级难、维护成本高 |
| 文档建议 | 「建议用 brainstorming」 | AI 可能忽略，无强制力 |

### 2.3 推荐方案：Instruction-Driven Integration

在 OpenSpec Schema 每个 artifact 的 `instruction` 中：

1. **强制** `read_file(...)` 读取对应 Superpowers 技能
2. **同时** 写入该技能的核心要点摘要（双重保障）

```
OpenSpec schema.yaml (instruction)
        ↓
AI 解析并执行 instruction
        ↓
read_file(Superpowers/SKILL.md)
        ↓
按方法论产出 proposal / design / tasks ...
```

---

## 3. 阶段 ↔ 技能映射（核心速查）

| OpenSpec 阶段 | 产物 | Superpowers 技能 | 强制要点 |
|---------------|------|------------------|----------|
| proposal | `proposal.md` | `brainstorming` | HARD-GATE：先设计并获批准；发散 ≥3 方案；复杂度评估 |
| design | `design.md` | `writing-plans` | 零上下文假设；精确文件路径；可独立验证步骤 |
| tasks | `tasks.md` | `test-driven-development` | Iron Law：无失败测试不写生产代码；Red-Green-Refactor |
| apply | 改代码 + 勾选 tasks | `subagent-driven-development`（可选） | 独立任务可并行；主代理合并；TDD 循环执行 |
| archive | 归档目录 | 无强制技能 | 全勾选、测试过、文档齐，再归档 |

本仓库额外门禁：apply / archive 前必须跑 **embedded-patch-review Deep Review**，仅 **PASS** 可合入。

---

## 4. 完整工作流

```
简单变更:  propose → (跳过或极简 design) → tasks → apply → archive
复杂变更:  propose → specs → design → tasks → apply → Deep Review PASS → archive
```

### 复杂度判定（写进 proposal）

| 条件 | 复杂度 | 后续流程 |
|------|--------|----------|
| 单表 CRUD / 简单逻辑 / 纯配置 | 简单 | proposal → tasks |
| 多模块改动 / 新表 / 架构变更 | 复杂 | proposal → design → tasks |

proposal 中必须包含：

```markdown
## 复杂度评估
- **复杂度**：简单/复杂
- **是否需要 design.md**：是/否
- **判定依据**：一句话
```

本仓库嵌入式变更默认倾向「复杂 / 需要 design.md」。

---

## 5. 本仓库日常怎么用

### 5.1 常用入口（Cursor Skills）

| 意图 | Skill / 口令 | 说明 |
|------|--------------|------|
| 先想清楚、不写码 | `openspec-explore` | 探索模式，可画图对比，不实现 |
| 一次生成全套产物 | `openspec-propose` | 创建 change + proposal/specs/design/tasks |
| 按任务清单实现 | `openspec-apply-change` | 读 apply instruction，逐项勾选 |
| 同步 delta 规格 | `openspec-sync-specs` | delta → `openspec/specs/` |
| 完成后归档 | `openspec-archive-change` | 移到 `openspec/changes/archive/` |

示例对话：

```text
用 openspec-propose 创建一个 change：port-xxx-feature
继续 apply：port-xxx-feature
归档 port-xxx-feature
```

### 5.2 CLI 常用命令

```bash
openspec new change "<kebab-case-name>"
openspec status --change "<name>" --json
openspec instructions <artifact-id> --change "<name>" --json
openspec instructions apply --change "<name>" --json
openspec list --json
```

新建 change 后，目录内 `.openspec.yaml` 应指定 schema，例如：

```yaml
schema: embedded-superpowers
created: 2026-07-30
```

### 5.3 本仓库 Schema 与模板

- Schema：`openspec/schemas/embedded-superpowers/schema.yaml`
- 模板：`openspec/schemas/embedded-superpowers/templates/`
  - `proposal.md` / `design.md` / `tasks.md` / `spec.md`
- 产物目录：`openspec/changes/<change-name>/`

产物依赖（本仓库）：

```
proposal
   ├── specs
   └── design
         └── tasks  →  apply  →  archive
```

---

## 6. 各阶段执行清单

### 6.1 proposal（brainstorming）

1. 读取 `brainstorming/SKILL.md`
2. 澄清目的、约束、成功标准（一次一问亦可）
3. 至少 3 个方案对比表（优点/缺点/适用场景/是否推荐）
4. 复杂度评估 + 是否需要 design
5. **HARD-GATE**：用户批准前不写实现代码
6. 产出：Why / What / Capabilities / Impact / 方案对比 / 审核门禁声明

### 6.2 design（writing-plans，复杂才做）

1. 读 proposal 的「是否需要 design.md」；为「否」则跳过或写极简说明
2. 读取 `writing-plans/SKILL.md`
3. 假设执行者零上下文；写清文件路径、主执行链、风险、迁移
4. 本仓库还需覆盖：状态机/门控/回退/资源生命周期/副作用/数值时间安全/Allman+单一 return

### 6.3 tasks（TDD）

1. 读取 `test-driven-development/SKILL.md`
2. 任务格式必须 `- [ ] X.Y ...`（否则 apply 无法跟踪）
3. 顺序建议：测试/基线 → 实现 → 兼容回归 → Deep Review
4. 每个实现任务写明目标文件（仓库相对路径）

### 6.4 apply（实现）

1. 可选读取 `subagent-driven-development/SKILL.md`
2. 严格按 tasks 顺序；独立任务可派子代理
3. TDD 循环：

```text
RED → Verify RED → GREEN → Verify GREEN → REFACTOR → Commit
```

4. 每完成一项：`- [ ]` → `- [x]`
5. 全部完成后：embedded-patch-review **Deep Review**，仅 PASS 可结束

### 6.5 archive

1. tasks 全勾选、测试通过、Deep Review PASS
2. proposal / design / specs / tasks 齐全
3. 归档到 `openspec/changes/archive/YYYY-MM-DD-<name>/`
4. 如有 delta specs，按需 `openspec-sync-specs`

---

## 7. Superpowers 技能速查（Cursor）

安装：Cursor 插件市场安装 Superpowers，或 `/add-plugin superpowers`。

| 技能 | 何时用 | 口令思路 |
|------|--------|----------|
| `brainstorming` | 新功能/改行为/架构取舍；禁止先写码 | 「用 brainstorming 澄清这个需求」 |
| `writing-plans` | 设计已确认，要拆可执行计划 | 「用 writing-plans 写实现计划」 |
| `test-driven-development` | 实现或修 Bug | 「严格 TDD」 |
| `systematic-debugging` | 失败/异常/集成问题 | 「用 systematic-debugging」 |
| `subagent-driven-development` | 大改造、多独立 Task | 「用子代理驱动开发」 |
| `executing-plans` | 中小型、同会话逐步执行 | 「按计划 inline 执行」 |
| `requesting-code-review` | 合并/PR 前自检 | 「发起 code review」 |
| `finishing-a-development-branch` | 收尾：合并/PR/清理 | 「收尾这个分支」 |
| `using-git-worktrees` | 需要隔离并行环境 | 「用 worktree 隔离」 |
| `verification-before-completion` | 声称完成前必须有证据 | 自动/显式强调验证 |

**跑偏时**：显式点名技能，强制回到流程，不要默认「太简单可跳过设计」。

执行模式选择：

| 场景 | 推荐 |
|------|------|
| 任务少（&lt;3）、范围清晰 | 主代理逐步执行（executing-plans） |
| 任务独立、量大 | 子代理 + 双阶段审查 |
| 有强依赖链 | 单代理顺序执行，勿硬并行 |

---

## 8. 九大设计点（集成时记住）

| # | 设计点 | 做法 |
|---|--------|------|
| 1 | 双重保障 | `read_file` + instruction 内核心摘要 |
| 2 | 复杂度分支 | proposal 决定是否生成 design |
| 3 | 方法论注入 | 结构化 Step + 表格模板，而非空喊「建议」 |
| 4 | 零代码侵入 | 只改 Schema YAML |
| 5 | 技能隔离 | 各阶段对应独立技能，可独立演进 |
| 6 | TDD 强制 | tasks/apply 都写清 Red-Green |
| 7 | 并行可选 | tasks 可标注子代理分配 |
| 8 | 产物可验证 | 固定章节与 checkbox |
| 9 | 可扩展 | 新阶段/新技能只需加 artifact + instruction |

---

## 9. Schema instruction 最小模板

```yaml
- id: proposal
  generates: proposal.md
  instruction: |
    **第一步：读取 Superpowers brainstorming 技能（必须执行）**
    ```
    read_file("<path-to>/brainstorming/SKILL.md")
    ```
    核心要求摘要：
    1. HARD-GATE：未获批准不写实现
    2. 发散至少 3 个方案
    3. 必须写复杂度评估
  requires: []
```

本仓库已把绝对路径写在 `embedded-superpowers/schema.yaml`；若插件 cache hash 变化，更新 schema 中的路径，或回退到「仓库内/本机已安装的 SKILL.md」。

---

## 10. 适用与不适用

**适合**

- AI 驱动开发，需要统一流程与质量门禁
- 两套独立工具协同，但不想源码耦合
- 团队要可配置、可演进的方法论

**不适合**

- 几行脚本级改动（成本高于收益）
- 无 AI 参与的纯人工流程
- 需要编译期强类型约束的集成（YAML 无法提供）

---

## 11. 局限与应对

| 局限 | 应对 |
|------|------|
| AI 可能不严格遵循 instruction | 强烈语气（必须执行）+ 双重保障 + 产物自检清单 |
| 技能路径漂移 | schema 集中配置路径；路径失效时有回退说明 |
| 技能升级导致摘要过时 | instruction 以「读取全文」为主，摘要只保留铁律 |
| Token 消耗 | 关键阶段才读完整技能；日常靠摘要 |
| 难验证是否真读了技能 | 要求产物中体现方法论痕迹（方案表、TDD 阶段、复杂度字段） |

---

## 12. 本仓库检查清单（复制即用）

```text
[ ] 已选定/创建 change（kebab-case）
[ ] .openspec.yaml 使用 schema: embedded-superpowers
[ ] proposal：方案对比 ≥3 + 复杂度评估 + Deep Review 门禁声明
[ ] specs：SHALL/MUST + Scenario；覆盖成功/失败/边界
[ ] design：主链/状态机/门控/回退/资源/副作用（复杂必做）
[ ] tasks：- [ ] X.Y 格式；先测后实现；含 Deep Review 任务
[ ] apply：TDD；仅改约定目录；勾选进度
[ ] Deep Review Result = PASS
[ ] archive（必要时先 sync specs）
```

---

## 13. 相关路径索引

| 内容 | 路径 |
|------|------|
| 集成 Schema | `openspec/schemas/embedded-superpowers/schema.yaml` |
| 模板 | `openspec/schemas/embedded-superpowers/templates/` |
| 活动变更 | `openspec/changes/<name>/` |
| OpenSpec Skills | `.cursor/skills/openspec-*/SKILL.md` |
| 补丁审核 | `C:/Users/Administrator/.cursor/skills/embedded-patch-review/SKILL.md` |
| Superpowers（示例） | `C:/Users/Administrator/.cursor/plugins/cache/cursor-public/superpowers/.../skills/` |
| 原文 | https://www.toutiao.com/article/7626398793113666067/ |

---

## 14. 记忆口诀

1. **Spec 定方向，Powers 管怎么干**
2. **集成靠 instruction，不靠改源码**
3. **先读技能，再写产物；摘要兜底**
4. **简单跳 design，复杂必须 design**
5. **无红测不写生产代码**
6. **本仓库：Deep Review PASS 才能收工**
