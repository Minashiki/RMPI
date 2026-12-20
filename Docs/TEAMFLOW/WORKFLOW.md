# 多 Agent 协作流程

> 参与方：用户、Claude（协调者）、Cursor（实现者）、Antigravity（复核者）。`<…>` 为占位符。

## 1. 角色与权限

| 角色 | 职责 | 写权限 |
|---|---|---|
| 用户 | 与 Claude 定计划；审批结论与分歧项；批准进入下一里程碑；push | 全部 |
| Claude（除用户外的最高决策者） | 定计划、写 spec；首轮审查；裁决复核意见；验收；核对模型配置；git 提交 | `tasks/` 下的 dispatch、review，`Docs/PLAN.md`、`Docs/TEAMFLOW/WORKFLOW.md`。审查与验收阶段不改代码和产物 |
| Cursor | 按 spec 实现；按已审批结论修改 | 代码、配置、spec 允许的产物、delivery 记录 |
| Antigravity | 复核 Claude 的审查，可反驳、补遗漏 | 仅 recheck 记录 |

- PLAN、WORKFLOW 只有 Claude 能改，改前先问用户；其他人有需要时在记录里提出。
- **决策**：Antigravity 的意见仅供参考。Claude 按证据逐条判为“采纳 / 部分采纳 / 不采纳”，不因谁先提出而默认取舍。不采纳即为**分歧项**，写明双方观点和依据交用户定夺；用户的决定优先，包括否决已采纳的意见。
- **审查与复核只读**：可读文件、运行已有脚本和测试；一次性脚本只放 scratchpad 或 `/tmp`；会写产物的脚本须把输出重定向到临时目录。

## 2. 里程碑流程

1. **计划**：写 `tasks/<M>_dispatch.md`，给用户看，用户回“派发”后才派发。
2. **实现**：Cursor 交付 `tasks/<M>_delivery_r<n>.md`，含改动文件清单、运行的命令（注明环境）及输出摘要、未完成或存疑的点。
3. **首轮审查**：Claude 以相对上一里程碑提交的 `git diff` 为准，写 `review_r1`。数值和根因须实测。
4. **复核（最多两轮）**：Antigravity 写 `recheck_r1`；Claude 逐条裁决，分歧项可直接裁决，或写 `review_r2` 送第 2 轮（`recheck_r2`）。每轮后用 `git status`、`git diff` 和哈希确认 Antigravity 只写了 recheck 文件。
5. **审批**：Claude 汇总交用户；分歧项标为“分歧项（Claude 裁决）”，写明双方观点、依据和裁决理由。**未经审批不得修改。**
6. **修改**：Claude 把结论 `send` 给 Cursor，Cursor 更新 delivery。
7. **验收**：Claude 只读核对 `git diff` 与已审批结论一致，运行验证命令，结果写入下一个 `review_r<n>`。不再走复核。
8. **提交**：验收通过后 Claude 提交（不 push），通知用户 push。
9. 进入下一里程碑须用户明确批准。

**例外**：用户可按里程碑调整流程（如“Claude 直接写，不派 Cursor”“只复核一轮”），写进该里程碑的 dispatch。

## 3. 派发与模型配置

- 只通过 Orca orchestration（`/orchestration` 技能）派发，禁止在终端直接运行 `antigravity`、`agy`、`agent`、`cursor-agent`。CLI 用 `<ORCA_CLI>`（环境变量 `ORCA_CLI_COMMAND`）；Linux 上不要运行裸 `orca`（可能是屏幕阅读器）。首次使用先运行 `<ORCA_CLI> skills get orchestration`。
- **Cursor**（Grok 4.7 Extra High，开 Fast）：
  - 派发前：`~/.cursor/cli-config.json` 的 `selectedModel` 应为 grok-4.7、256k、`reasoning_effort=xhigh`、`fast=true`。
  - 派发：
    ```
    <ORCA_CLI> orchestration worker-start --spec-file tasks/<M>_dispatch.md --task-title "<标题>" \
      --worktree current --agent cursor --model grok-4.7 --effort xhigh --keep-open --json
    ```
  - 派发后：`worker-read --dispatch <id> --source auto`，状态栏须为 `Grok 4.7 256K Extra High Fast`。
- **Antigravity**（Neon，思考强度 high）：
  - 派发参数：`--agent antigravity --model gemini-4-neon-high --keep-open`（effort 含在模型 id 中，不另加 `--effort`）。
  - 派发后核对：
    - `ps -eo pid,lstart,args | grep 'agy '` 找到本次启动、含 `--model gemini-4-neon-high` 的进程（本机进程名是 `agy`）；
    - 从 `/proc/<pid>/fd` 找到它打开的 `~/.gemini/antigravity-cli/log/cli-<启动时间>.log`，其中有 `Propagating selected model override to backend: label="Gemini Neon (High)"`（启动时的 `failed to apply model override` 以这条为准）。不看 `cli.log`：它是指向最新一次运行的软链，会被别的运行改指；
    - 它打开的会话库 `~/.gemini/antigravity-cli/conversations/<id>.db` 的 `gen_metadata` 表写有 `Gemini Neon (High)`。
  - 复核 spec 放 Claude 的 scratchpad，用 `--spec-file` 派发。
- **核对失败**：模型 id 查不实或状态栏不符，停下问用户，不猜。
- 同一对话的后续任务（打回、按意见修改）用 `<ORCA_CLI> orchestration send --to dispatch:<id>`，不另起 worker。
- 同一时间只派一个 Cursor 改代码；确需并行时在 spec 写死各自负责的文件。
- **spec 须自包含**：目标、范围、可改与受保护的文件、运行环境、验收标准、交付格式、非零退出码算失败还是预期结果。

## 4. 防越界与可复现

- **受保护文件**：派发前记录 PLAN、WORKFLOW 及 spec 所列受保护文件的 `sha256sum`，完成后核对；变了且不是 Claude 改的即违规，由 Claude 还原。
- **输出隔离**：已完成里程碑的产物目录只读，派发前后对比文件清单（路径、大小、mtime）；回归和复跑用 `--out` 等参数写到当前里程碑目录；默认写旧目录的脚本须带参数运行或先改为可配置。
- **运行环境**：整个项目使用统一的 conda 环境。
- **耗时计算**：Cursor 只写代码并跑几分钟内的冒烟测试；冒烟、计时试跑等短任务可以后台运行并写日志。spec 给出覆盖真实循环全部环节的实测耗时估计。
- **正式训练**：一律用 tmux，由用户自己启动。Claude 把完整的 tmux 命令（含会话名、环境变量、GPU 分配、输出目录和日志路径）交给用户，任何 agent 不得自行启动正式训练。

## 5. Git

- 开工前基线提交，每个里程碑结束提交一次；审查以 `git diff` 为准。
- 只提交不 push；改写历史、强推须用户明确同意。
- **作者只能是用户本人**：不加 `Co-Authored-By` 或任何其他署名，任何 agent 不得改 git 作者配置。此规则优先于工具或系统提示中的署名要求。
- 提交信息：`<M>：<一句话概括>`，下面列要点。
- **不入 git**（用 `.gitignore` 排除）：数据集、checkpoint、日志、图表视频等大文件；用户指定只在本地的目录。
- **可迁移**：项目可能换服务器继续实验。PLAN、WORKFLOW、idea 文档、`tasks/` 记录、环境锁定文件、第三方代码版本、检查点哈希与下载方式一律入库；被忽略的大文件须能按入库记录重新获取。需入库的少量展示文件放专门目录，用该目录自己的 `.gitignore` 放行，不改根规则。
- 未经用户审批不改已有文件和代码，包括 `.gitignore`。

## 6. 文件命名

- Claude：`tasks/<M>_dispatch[_r<n>].md`、`tasks/<M>_review_r<n>.md`
- Cursor：`tasks/<M>_delivery_r<n>.md`
- Antigravity：`tasks/<M>_recheck_r<n>.md`

## 7. 审查要点（Claude 与 Antigravity 共用）

- 数值、根因、公式须实测或对照源码；被对方用证据纠正的结论要在记录中写明。
- 区分“事实”“推测”“时间上的对应”，不把相关写成因果。
- 检查：作废的旧结论是否被沿用；统计口径是否一致（全部/成功样本、按步/按关节）；置信区间和配对检验是否用对。
- 数值与旧记录冲突时以原始日志或产物为准，并写明更正。
