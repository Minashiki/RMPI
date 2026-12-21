# M3 修改派发 r2（Cursor）

> 派发人：Claude。日期：2026-12-21。用户已批准。本文件自包含。仓库根目录 `/home/minashiki/RMPI`，下文路径均相对于它。

## 0. 背景与任务

M3 实现了第 7 个方法 SFG 和选超参数的工具。代码已在工作区，**未提交**（相对提交 `e6e6e4b`），在它的基础上修改，不要重写。审查与复核确认 SFG 的算法公式正确，但发现若干问题，本次按 F1–F9 修改。

先读：

- `tasks/M3_review_r2.md`：裁决与修改清单，本次任务的依据；
- `tasks/M3_dispatch.md`：M3 原规格。除本文件更改的部分外仍然有效；
- `tasks/M3_delivery_r1.md`：上一位实现者的交付，含环境变量和命令；
- `tasks/M3_recheck_r1.md` 第 2 节：各问题的证据和复现方式。

遇到会影响方法间公平比较的设计问题，停下报告，不要自己决定。

## 1. 修改内容

### F1（阻塞）SFG 不得改变共享的图像编码精度

- **原因**：`rmpi_square/sfg.py` 的 `disable_low_precision()` 把 `torch.backends.cudnn.allow_tf32` 设为 `False`。其他方法用默认值 `True`，SFG 的图像特征因此不同，起点从 94/200 变成 84/200。原规格 3.6 的“不得开启 TF32”只指 SFG 自己的训练计算。
- **改法**：
  - 删除 `disable_low_precision()`，任何方法都不得修改全局精度开关；
  - 在 SFG 初始化时断言 `torch.backends.cuda.matmul.allow_tf32` 为 `False`。这是默认值，保证 SFG 的线性层仍是 fp32。
- **新增起点一致性检查** `scripts/m3_check_start.py`：输入若干运行目录，逐位比较
  - `eval.jsonl` 第 0 步的 `lengths` 与 `success_flags`；
  - `metrics.jsonl` 第一轮暖启动的 `env_steps`、`successes`、`mean_length`、`osc_overflow_rate`、`gripper_sign_flip_rate`。冻结策略没有暖启动，只比较第 0 步。
  - 不一致时以非零退出码结束，并列出差异。

### F2 SFG 的动作步幅日志

- `action_rms`：在**本轮新采集的决策观测**上，算本轮结束与开始时已提交策略的动作差，取逐元素 RMS。口径与 `calibrated.py`、`es_lowdim.py` 相同。本轮开始时的动作就是 `dec.base`。
- 另记 `probe_action_rms`：同样的量，在固定探针集上算。
- `kl`、`first_derivative`、`snr_proxy` 记 `None`。确认下游读取这些字段的代码能处理 `None`。

### F3 非有限值立即停止

- 以下任何一个出现 NaN 或 Inf 时抛 `FloatingPointError`：critic 损失、actor 损失、提案参数、投影距离、提交后的参数。损失已经取到 CPU，直接检查即可；参数在每次提交时检查，不要每步检查。
- `train.py` 捕获该异常，在输出目录写 `failure.json`（`reason="non_finite"`、出问题的量、`env_steps`、轮次），然后以非零退出码结束，不写 `summary.json`。
- 其他异常也写 `failure.json`，`reason` 为异常类型名，然后照常抛出。
- `project_proposal`：`d(1e-12) > δ` 时取 α=0，直接返回 θ 的副本，不要计算 `θ + 0·direction`。

### F4 同卡并发实测（在 F1–F3、F8 完成后做，只用 GPU1）

1. 单独跑：`rmpi` 2 个训练轮，作为改线程数后的单作业基准。
2. SFG（3e-6）+ `rmpi` 同卡。
3. SFG（3e-6）+ SFG（3e-5）同卡，两边都做完整的暖启动 critic 更新，再各跑 2 个训练轮。

要求：

- 用正式配置（30 环境、每轮 30 回合），输出写到 `runs/M3/timing/concurrency/`；
- 只统计两个作业确实重叠的时段，写明怎么判定；
- 报告每个作业的减速比、整卡显存峰值、主机内存峰值；
- 报告 3e-5 与 3e-6 每轮的 `q_loss`、`abs_q_mean`、`commit_d_mean`、`commit_paths` 分布。只报告，不据此改算法或候选；
- 更新并发方案，以及第一阶段、第二阶段、M4 的总耗时。SFG 单作业沿用 r1 的 10.21 小时。

### F5 排队运行

- `scripts/m3_run_queue.py`：一个队列依次运行分到的作业。
  - 参数：阶段、σ（第二阶段需要）、GPU、队列号；
  - 自己设置全部环境变量，包括 `CUDA_VISIBLE_DEVICES`、`MUJOCO_EGL_DEVICE_ID`、`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`OPENBLAS_NUM_THREADS=4`；
  - 已跑满预算且配置相符的作业跳过；没跑完的从头重跑；
  - 某个作业失败时记录退出码，继续下一个；
  - 每个队列一份汇总日志，写作业名、开始与结束时间、退出码、是否跳过；
  - 用锁文件防止同一个队列被启动两次，进程意外退出后锁不能挡住续跑；
  - 提供参数用替身命令代替训练命令，供测试使用。
- `scripts/m3_dev_commands.sh`：改为打印启动这些队列的 tmux 命令。
  - 第一阶段共 4 个队列，每卡 2 个，按 M2 的单作业耗时把 15 个作业分得尽量均衡；
  - 第二阶段的 3 个 SFG 按 F4 的结果安排；
  - 会话名不含小数点；
  - 只打印，不建目录、不写文件。`configs/m3_dev/` 的文件由 `m3_make_dev_configs.py` 单独生成。第二阶段需要的配置若不存在，打印时给出生成命令。

### F6 选择脚本的输入检查（`scripts/m3_select.py`）

- 对每个运行核对 `config.json` 与 `summary.json`：
  - 方法、种子 100、σ、`eval_set=dev`、`eval_scenes=200`、`eval_every_steps=50000`、`budget_steps=1000000`、`action_rms_aim=0.99`；
  - 第二阶段另查 `sfg_actor_lr`、`sfg_updates_per_step=1.0`、`sfg_delta=0.01`；
  - `end_steps ≥ 1000000`；得分有限且在 [0, 1]。
- 所有运行第 0 步的逐场景评估必须逐位相同，复用 F1 的检查。
- 任何一项不符：以非零退出码结束，列出有问题的运行，不写任何选择结果。
- **发散淘汰**（用户已批准）：
  - 第二阶段某个学习率的目录里有 `failure.json` 且 `reason="non_finite"`，该候选淘汰，并写进记录；
  - 从其余候选取得分最高者。3e-6 未被淘汰时，仍适用“比 3e-6 高不到 1 个百分点则取 3e-6”；3e-6 被淘汰时，直接取其余中最高者；
  - 三个都淘汰，或第一阶段任何运行失败、缺失，以非零退出码结束，提示由用户决定。
- 1 个百分点的比较加 1e-12 容差，恰好高 1 个百分点算达到。
- 两个阶段的记录分开写或合并写，后一阶段不得覆盖前一阶段。
- 演示模式用显式参数跳过检查，且拒绝把输出写到 `configs/`。

### F7 重跑时清理旧结果

`train.py` 开始时删除**该输出目录下**旧的 `summary.json`、`failure.json`、`theta_step_*.safetensors`，与现有的 `metrics.jsonl`、`eval.jsonl` 一起处理。只按这些文件名删除，不得递归删除目录。

### F8 统一 CPU 线程数

- 配置新增 `cpu_threads`，默认 4。`train.py` 在创建方法之前调用 `torch.set_num_threads`，对所有方法生效。
- 去掉 SFG 内部的线程设置。

### F9 种子区间与测试

- `crn.train_scene_seed` 另外避开 `[FILL_SEED0, FILL_SEED0+10000)` 和 `[DEV_EVAL_SEED0, DEV_EVAL_SEED0+10000)`，处理方式与现有的正式评估区间相同。
- `tests/test_m3_aim.py` 补两项：经 `finish_block` 的 RMPI 路径、`es_lowdim` 路径，都验证瞄准系数生效且一次接受。

## 2. 测试与验收

| 编号 | 验收标准 |
|---|---|
| D1 | `calibrated.py` 相对 `e6e6e4b` 的 diff 与 r1 相同，本次不再改动；参考自检 32 项通过 |
| D2 | 七方法冒烟全部重跑，退出码 0；`m3_check_start.py` 对七个目录通过 |
| D3 | SFG 在正式评估集 200 场景上的第 0 步为 94/200，且逐场景结果与 `runs/M2/timing/rmpi/eval.jsonl` 第 0 步相同 |
| D4 | F2：单元测试与手算一致；冒烟中 `action_rms` 非 0 |
| D5 | F3：单元测试覆盖 critic 损失、actor 损失、提案参数含 NaN 或 Inf 的情形，以及 α=0；`train.py` 写出 `failure.json` 并以非零退出码结束 |
| D6 | F4：实测表、判定重叠的方法、更新后的并发方案与总耗时 |
| D7 | F5：用替身命令演示依次执行、失败后继续、已完成的跳过、没跑完的重跑、重复启动被拒、异常退出后能续跑 |
| D8 | F6：单元测试覆盖每种不符、NaN 得分、发散淘汰、默认值被淘汰、三个都淘汰、恰好 1 个百分点、记录不互相覆盖 |
| D9 | F7、F8：测试或日志证据；`rmpi` 单作业训练轮耗时不慢于 M2 记录 |
| D10 | F9：种子 0–4 与 100、前 200 轮、每轮 30 个环境的场景序列与修改前逐一相同 |
| D11 | `tests/test_m3_*.py`、`tests/test_m2_*.py`、M1 回归全部通过；M1 回归结果与 `runs/M1/consistency.json` 相同 |

测试以非零退出码结束即视为未通过，须贴出完整失败输出并分析原因。**禁止**放宽阈值、跳过检查或改写断言。彼此独立的测试可以并行跑，以节省时间。

## 3. 可改文件与受保护文件

**可以新建或修改：**

- `rmpi_square/**`。M2 已验收的行为必须保持，只允许 F1–F9 要求的变化。
- `configs/**`、`scripts/m3_*`、`tests/test_m3_*.py`
- `tests/test_m1_adapter.py`、`tests/test_m2_*.py`：只能改输出路径，不得改断言。如果 F8 或 F9 使某项 M2 测试失败，停下报告
- `runs/M3/**`、`/tmp/rmpi_m3/`
- `tasks/M3_delivery_r2.md`

**受保护**，不得修改、移动或删除：

- `Docs/**`，本次包括 `calibrated.py`。`Docs/PLAN.md` 有 Claude 写的未提交改动，保持原样
- `.gitignore`、`env/**`、`tasks/` 下的其他文件
- `runs/M1/**`、`runs/M2/**`、`third_party/**`、`checkpoints/**`
- git 配置

其他限制：

- 不要执行 `git commit`、`git push`，不要改 git 作者。
- 不得安装、升级或卸载任何包，不得下载文件。`WANDB_MODE=disabled`。
- **不得启动任何 100 万步的训练，包括开发种子的运行**，也不得真的启动 F5 的队列。
- 需要 Orca 命令时只用 `$ORCA_CLI_COMMAND`，**不要运行裸 `orca`**，包括 `orca --help`。

## 4. 耗时规则

- 预计超过 10 分钟的命令用 `nohup ... > runs/M3/logs/<name>.log 2>&1 &` 在后台运行，记录 PID 与完整命令。
- 本次计算总量预计在 3 小时以内，明显超出时先停下报告。
- 计时期间不要在 GPU1 上跑别的任务。

## 5. 交付

写到 `tasks/M3_delivery_r2.md`：

1. 新建与修改的文件清单，每个文件一句话说明；
2. 命令与输出摘要；
3. D1–D11 逐条结果；
4. F4 实测表、并发方案、总耗时与公式；
5. 第一阶段的 4 条 tmux 命令原文，以及第二阶段命令的示例；
6. 偏离本说明之处及理由；未完成或存疑的点。

完成后发 worker_done。

## 6. 补充：长测试交给用户运行（2026-12-21 17:30，优先于上文）

服务器上现在有其他用户的训练：GPU0、GPU1 各 1 个进程，各占约 1 GB 显存、35–40% 利用率。它不影响数值结果，但会让计时偏慢。用户要求长测试由他在 tmux 里运行。因此更改如下，其余不变。

1. **不要启动 F4 的正式实测。** 若已启动，只停止你自己启动的进程，并在交付中说明。改为交付脚本和一条 tmux 命令：
   - `scripts/m3_concurrency.py`：依次跑 F4 的三段（`rmpi` 单独；SFG 3e-6 + `rmpi`；SFG 3e-6 + SFG 3e-5），只用 GPU1，自己设置全部环境变量（与 F5 相同）。
   - 已完成的段在重跑时跳过；某段失败时记录退出码，继续下一段。
   - 每段启动前检查 GPU1 空闲显存：第一段至少 11.5 GiB，后两段至少 22 GiB。不足时跳过该段并记录，最后以非零退出码结束。
   - 每 5 秒记录一次：整卡显存与利用率、GPU1 上各计算进程的 PID 与显存（标明是否本脚本启动）、主机内存。某段期间有别人的计算进程时，报告里把该段耗时和减速比标为“有他人负载”。
   - 跑完自动生成 `runs/M3/timing/concurrency/report.md` 和对应的 json，内容为 F4 要求的各项。
   - `--quick`：用很小的配置（例如 4 个环境、很少的更新步数）走完同样三段和报告生成，总共不超过 5 分钟，输出写到另一个目录。你必须实际跑通 `--quick`，退出码 0。
   - tmux 会话名不含小数点，日志写到 `runs/M3/logs/`。
2. **验收变化**：
   - D6 改为：脚本、`--quick` 的结果、tmux 命令原文、正式实测的预计时长。并发方案与总耗时先沿用 r1 的数字，注明等正式实测后更新。
   - D9 中“单作业训练轮耗时不慢于 M2 记录”改由 F4 第一段的正式结果判定，本次不判。线程数生效的证据仍要给出。
3. **其余测试照常由你运行**，包括单元测试、M1 与 M2 回归、七方法冒烟、起点检查和 200 场景的第 0 步评估，它们单项都不到 10 分钟。若某一项预计超过 10 分钟，不要运行，写成 tmux 命令交付。
4. **不得停止、改动或读取其他用户的进程和文件。** 你在每张卡上的作业显存合计不超过 20 GB。
