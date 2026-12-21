# M3 复核 r2

> 复核人：Antigravity（Configured model: Gemini Carbon (High) / `gemini-4-carbon-high`）。日期：2026-12-21。
> 复核对象：提交 `81e37bd`（相对基线 `e6e6e4b`）中的 M3 代码、配置与脚本，以及 Claude 的审查与验收结论（`tasks/M3_review_r1.md` 至 `M3_review_r5.md`）。
> 运行限制核对：全程只读，仅新建本文件 `tasks/M3_recheck_r2.md`；所有一次性验证脚本与输出均置于 `/tmp/rmpi_recheck_M3_r2/`；仅使用 GPU1，最多同时运行 1 个 30 环境短程抽查（实测 PSS 峰值 `39.47 GiB < 60 GB`），未启动任何 100 万步训练、真实队列或 F4 正式实测。

---

## 1. 总结

**结论：可以启动**

**理由**：
1. **第一阶段训练结果的有效性与公平性无隐患（事实）**：独立审读 `rmpi_square/` 全部源码与 `configs/m3_dev/sigma_{0.035,0.070,0.140}.yaml` 并做实测核对，第一阶段的 5 个方法（`fullchain_pg`、`rmpi_iso`、`rmpi_shared`、`es_lowdim`、`rmpi`）在算法公式、步长瞄准系数 `action_rms_aim=0.99`、超时截断/TD bootstrap 口径、公共随机数（场景序列、`eps_bank`、`z_bank`）、冻结视觉编码精度（`cudnn.allow_tf32=True`、`matmul.allow_tf32=False`）、CPU 线程数（`cpu_threads=4`）、开发评估集（`30,000,000–30,000,199`）以及 `trapezoid_auc` 曲线面积积分（在 `budget=1,000,000` 处线性插值后除以 `1,000,000`）上完全符合 `Docs/PLAN.md` 与 `M2/M3_dispatch.md`，方法间不存在除算法定义外的不公平差异，**没有会导致 15 个 100 万步结果作废或需要重跑的缺陷**。
2. **第一轮复核发现的 N1–N7 均已妥善解决且未引入新错误（事实）**：阻塞项 N1（SFG 擅自关闭 `cudnn.allow_tf32`）已删除全局精度修改并改为断言 `matmul.allow_tf32 == False`，正式 200 场景第 0 步恢复为 `94/200` 且与 M2 `rmpi` 逐场景逐位一致，7 方法冒烟通过 `m3_check_start.py` 逐位校验；N2–N7 对应的修改与回归测试均验证通过。
3. **选参与共享队列脚本可安全支撑第一阶段运行与选 σ（事实）**：`scripts/m3_select.py` 在真实 `train.py` 输出格式构造的 15+3 测试集及真实 `config.json` 上严格执行 PLAN 选参规则，第一阶段跑完后不会误报错或误选；`scripts/m3_run_queue.py` 在 4 个工作进程并发、`SIGTERM`/`SIGINT`/`SIGHUP` 中断、`kill -9` 孤儿进程、单作业失败与 `--retry-failed` 续跑压力测试中无漏跑、无重复完成、无半截冒充完成。当前服务器实测空闲内存 `229 GiB / 251 GiB`、双卡无他人计算进程（GPU0 空闲 `23.7 GiB`，GPU1 空闲 `24.5 GiB`），按 `tasks/M3_review_r5.md` 第 4 节启动 3 个工作进程（末期合计约 `150–155 GiB`）内存与显存余量充足。
4. **新发现的问题均位于第二阶段或 F4 测速环节（事实）**：本次发现 `scripts/m3_concurrency.py`（F4 同卡测速脚本）存在重叠窗口误删轮次与 SFG 减速统计口径不完整问题（P1），以及 `scripts/m3_run_queue.py` 在他人高负载极端场景下的资源检查 TOCTOU 与跨卡持锁等待问题（P2）。它们均不影响第一阶段在当前空闲机器上启动和产出有效数据，可在第一阶段运行完成后、F4 与第二阶段启动前修改。

---

## 2. 发现的问题

### P1【第二阶段或 M4 前修改】`scripts/m3_concurrency.py` 的重叠轮次筛选与 SFG 减速比口径存在三处缺陷，按现脚本运行 F4 不足以可靠支撑“一张卡能否放两个 SFG”的结论

- **描述（事实）**：
  1. **第二段（`sfg_rmpi`）系统性误删 `sfg_3e-6` 的第 2 训练轮**：`scripts/m3_concurrency.py:820-836` 在 `sfg_3e-6` 进程结束时立即调用 `stop_process_tree` 终止仍在运行当前轮的 `rmpi`。由于被杀的 `rmpi` 尚未写出当前轮的 `metrics.jsonl` 行，`reconstruct_intervals`（`scripts/m3_concurrency.py:557-575`）把 `rmpi` 的 `busy` 区间终点截断在**上一轮**完成时刻，导致实际上全程与 `rmpi` 并行的 `sfg_3e-6` 第 2 训练轮被 `fully_covered`（第 546–555 行）误判为“未整轮落在对方期间”而剔除，仅剩 1 轮样本。
  2. **第三段（`sfg_sfg`）系统性误删先进入 `warmup_critic` 一方的全部暖启动评论家数据，以及后结束一方的第 2 训练轮**：第三段给 `sfg_3e-6` 与 `sfg_3e-5` 都设 `max_rounds=2` 且无伴跑延长（`scripts/m3_concurrency.py:1152-1167`）。
     - 先完成 3 轮暖启动采集的一方（哪怕只早 1 秒）其 `sfg_warmup_critic` 开始时间早于另一方 `busy` 起点，`fully_covered`（第 1017–1019 行）直接将该方整段暖启动 critic（正式运行约 10–15 分钟、~2.9 万步更新）判为不重叠，置 `warmup_critic_per_step = None`；
     - 第 1 训练轮两个不同学习率（`3e-6` vs `3e-5`）提交不同参数后，第 2 训练轮的回合步数 `env_steps`（即更新步数）不同，较晚完成第 2 轮的一方必然超出较早退出一方的 `busy` 终点而被剔除；
     - 此外（**推测**），`3e-5` 是 `PLAN.md` 明确预判可能触发 `NonFiniteError` 的激进学习率（r1 复核实测 320 步后提案距离达 `15.7 ≈ 1570×δ`）；若正式 F4 第三段中 `3e-5` 中途发散退出，该段将标记 `failed` 且另一方退化为单跑。
  3. **SFG 减速比参照系与合成口径不完整（事实）**：
     - `load_r1_baseline()`（`scripts/m3_concurrency.py:587-609`）未在同次运行中测单作业 SFG，而是硬编码读取 r1 历史产物 `runs/M3/timing/sfg/timing.json` 中 `phase == "train"` 的单轮数据（`critic=23.15 ms/步`、`actor=12.23 ms/步`）。但在同一份 `timing.json` 中，`train_60k` 轮为 `20.71 / 11.24 ms/步`、`warmup_critic` 为 `20.40 ms/步`——`phase == "train"` 那一轮本身比稳态偏慢约 `11%`，用作分母会系统性低估并发减速比；且 r1 在 `cudnn.allow_tf32=False`、无他人负载下测得，若 F4 运行时整机有其他 CPU/内存带宽负载，无法分离同卡竞争与背景负载。
     - `slowdown_vs_r1`（第 1022–1034 行）仅报告 `critic/actor` 单步耗时比，未统计同卡 60 个 MuJoCo EGL 进程与视觉编码器并发时的 `collect_s` / `cache_s` / `proj_s` 慢化，也未合成整轮或 100 万步全流程的等效墙钟减速比；报告亦未区分 GPU1（当前空闲 `24,526 MiB`）与 GPU0（Xorg 等常驻占 `879 MiB`，空闲 `23,685 MiB`）的可用显存差。
- **证据（事实）**：
  - 源码：`scripts/m3_concurrency.py:546-609, 820-836, 987-1035, 1152-1167`。
  - 已有实测产物 `runs/M3/timing/concurrency_quick/report.json` 直接复现上述全部现象：
    - 第二段 `sfg_rmpi`（第 104–192 行）：`sfg_3e-6` 第 2 轮区间 `[1797851946.512, 1797851953.515]`；`rmpi` 第 5 轮结束于 `1797851951.519` 并继续运行第 6 轮至 `sfg_3e-6` 结束被脚本 `SIGTERM`（`wall_s=112.29s`），但 `sfg_3e-6` 第 2 轮仍被判入 `excluded_rounds: [2]`；
    - 第三段 `sfg_sfg`（第 212–349 行）：`sfg_3e-6` 的 `sfg_warmup_critic_overlap` 为 `false`、`warmup_critic_per_step` 为 `null`；`sfg_3e-5` 因结束晚 `4.0 s`（`...2071.860` vs `...2067.857`）导致第 2 轮被判入 `excluded_rounds: [2]`。
  - `runs/M3/timing/sfg/timing.json:63-147`：`phase="train"` 的 `critic_per_update_s=0.023152`、`actor_per_update_s=0.012229`，而 `phase="train_60k"` 为 `0.020708`、`0.011241`。
- **严重程度**：**第二阶段或 M4 前修改**（第一阶段不运行 SFG，也不依赖 F4）。
- **建议的处理方式**：
  1. 对被 `stopped_by_script=True` 主动终止的伴跑作业（如第二段 `rmpi`），将其最后一次 `metrics.jsonl` 事件之后直至 `stop_process_tree` 调用前的时段 `[last_event_t, stop_t]` 一并计入 `busy`（因暖启动早已完成，被杀时尚处于 `train` 轮内）；
  2. 第三段改为“两个 `sfg_3e-6` 同卡，其中一个设 `max_rounds=4, stop_when=另一个`”（避免 `3e-5` 发散中断测速，也确保主测 SFG 的 2 个训练轮完整落在伴跑 SFG 的更新期内；若仍想观察 `3e-5` 数值，让 `3e-5` 作主测 2 轮、`3e-6` 设 `max_rounds=4, stop_when="sfg_3e-5"`），并对 `warmup_critic` 改为统计双方共同重叠子区间或要求重叠比例 `≥ 90%`；
  3. 增加一个短程 `solo_sfg` 段（例如暖启动后 `2000` 步 critic + `1` 个训练轮，约 7 分钟）作为同次会话单作业基准，并按 100 万步各环节权重合成全流程等效墙钟减速比；同时在报告中分别对照 GPU0 与 GPU1 的实际空闲显存上限给出结论（注：第二阶段总共只有 3 个 SFG 作业、分 2 张卡，即便单卡能放 2 个但同卡减速比 `≥ 1.5` 时，相对于两卡各跑 1 个的收益也很有限，且还会把单卡显存推近 22 GiB 极限）。

---

### P2【第二阶段或 M4 前修改】`scripts/m3_run_queue.py` 存在同时启动资源检查 TOCTOU、持锁等资源导致跨卡阻塞、以及损坏 JSON 未捕获三处边界缺陷

- **描述（事实）**：
  1. **多 worker 同时粘贴启动时的资源检查 TOCTOU 与在途内存增长漏计**：`resources_ok()`（`scripts/m3_run_queue.py:342-351`）仅读取瞬时 `MemAvailable`（门槛 `60.0 GB`）和 `nvidia-smi` `memory.free`（门槛 `11264 MiB`），多 worker 间没有启动期互斥锁。而单个 30 环境作业从 `Popen` 到 30 个仿真子进程分配完毕约需 `20–25 s`（本次实测 `MemAvailable` 下降 `42.19 GiB`，GPU1 占用 `9519 MiB`）。用户一次性粘贴 3 条 tmux 命令时，3 个 worker 在 `<0.1 s` 内全部看到同一份启动前空闲值并同时放行；此外，`60 GB` 门槛未扣除同机其他刚启动作业后续约 `+12.5 GiB/作业` 的 `ReplayBuffer` 增长。
  2. **先 `claim_job` 加锁、后 `wait_for_resources` 等待，导致单卡资源不足时阻塞其他健康卡接管作业**：`scripts/m3_run_queue.py:663-686` 在获取 `job_lock` 之后才调用 `wait_for_resources(gpu, log)`。若某张卡（如 GPU0）因他人进程显存不足 `< 11 GiB`，该卡上的 worker 会**持有已抢到的 `job_lock`** 进入每 60 秒一次的无限等待，导致另一张空闲卡（如 GPU1）上的健康 worker 跑完其余全部作业后，无法抢过这最后 1 个被锁住却未启动的作业。
  3. **`config_matches` 与 `job_complete` 未捕获 `json.JSONDecodeError` / `OSError`**：`scripts/m3_run_queue.py:189, 206` 直接执行 `json.loads(path.read_text())`。若某目录因宿主机断电、磁盘满或极端并发写截断残留了 0 字节/半截 `summary.json` 或 `config.json`，`remaining_jobs()` 会直接抛未捕获 `JSONDecodeError` 使所有轮询到它的 worker 异常退出，而非当作未完成作业清理重跑。
- **证据（事实）**：
  - 源码：`scripts/m3_run_queue.py:187-211, 342-351, 398-408, 663-695`。
  - 独立复现实验 `/tmp/rmpi_recheck_M3_r2/verify_queue_adversarial.py`（日志 `/tmp/rmpi_recheck_M3_r2/verify_queue_adversarial.log`）：
    - `Queue Test 2`（模拟 `host_avail_gb=65.0`，仅够 1 个作业，3 个 worker 同时启动，子进程 0.35s 后扣减 38 GB）：`Simultaneous launch with 65 GB avail -> all 3 passed resources_ok before allocation; min host_avail_gb=-49.0 GB`；
    - `Queue Test 3`（GPU0 空闲显存 `4000 MiB < 11264 MiB`，GPU1 空闲显存 `22000 MiB`，仅剩 1 个待跑作业）：`While GPU0 w0 waits for VRAM, could healthy GPU1 w1 run jobs[0]? False (w1.poll=None)`；向饥饿的 `w0` 发 `SIGTERM` 释放锁后，GPU1 的 `w1` 立即接管并完成该作业（`rc=0`）；
    - `Queue Test 3`（目录残留 0 字节 `summary.json`）：`0-byte summary.json behavior: rc=1, raises JSONDecodeError=True`。
- **严重程度**：**第二阶段或 M4 前修改**。
  - *不阻塞第一阶段的依据（事实）*：当前服务器实测 `MemAvailable = 229 GiB`、GPU0 空闲 `23,685 MiB`、GPU1 空闲 `24,526 MiB`、双卡 `0` 个他人计算进程，且无任何残留半截 `runs/M3/dev/` 文件。按 `tasks/M3_review_r5.md` 第 4 节启动 3 个 worker，启动期总占用约 `110 GiB`、末期峰值约 `150–155 GiB`、GPU0 单作业约 `9.5 GiB`、GPU1 双作业约 `19.0 GiB`，不会触发上述任一边界条件（用户若求更稳妥，粘贴 3 条 tmux 命令时每条间隔 ~30 秒即可彻底消除 TOCTOU）。
- **建议的处理方式**：
  1. 在 `run_worker` 循环中先调用 `wait_for_resources(gpu, log)` 再 `claim_job(...)`；再用一把全局 `startup.lock` 包裹“重查 `resources_ok` -> 启动子进程并等待 ~25 秒（或检测到子进程树已建齐）”以消除并发启动 TOCTOU；
  2. 在 `config_matches` 与 `job_complete` 中捕获 `(json.JSONDecodeError, OSError)` 并返回 `False`（同时让 `train.py` 写 `summary.json` / `config.json` 改为写临时文件后 `os.replace` 原子替换）。

---

### P3【建议】`scripts/m3_select.py` 第二阶段起点跨阶段校验与 `ReplayBuffer.memory_bytes()` 诊断统计的小缺口

- **描述（事实）**：
  1. `scripts/m3_select.py:309-314` 的 `collect_phase2` 仅在第二阶段未淘汰的 `live_dirs` 内部调用 `_check_starts`。若第二阶段有 2 个学习率因 `non_finite` 淘汰、`live_dirs` 仅剩 1 个目录，则 `_check_starts` 因 `len(records) < 2` 不会与任何参照比对第 0 步评估或暖启动；即便运行 `--phase both`，第二阶段的第 0 步 `eval.jsonl` 与同 σ 的第一阶段运行之间也未做交叉比对。此外，先跑 `--phase 1` 生成 `selection_phase1.json` 后，单独跑 `--phase 2` 仍须显式传 `--sigma <值>`（不传会报 `phase 2 needs --sigma or a completed phase 1`）。
  2. `rmpi_square/data.py:398-406` 的 `ReplayBuffer.memory_bytes()` 仅按有效行数 `_n_feat` 计算 `self._feat`（未计翻倍扩容后的空闲容量 `_feat_cap`），且因 `if self._next_feat.size:` 与 `elif any(d.feat is not None ...):` 互斥，漏计了每个 `Decision` 对象上为重放保留的 `dec.feat`（`10,377 × 4 = 41,508 B`/条，68k 决策时约 `2.63 GiB`）。该字段仅写入 `summary.json` 作参考，不影响训练逻辑或 PSS 监控。
- **证据（事实）**：
  - `/tmp/rmpi_recheck_M3_r2/verify_select_and_code.py` 实测：
    - `Case 1b`：已有 `selection_phase1.json` 时运行 `--phase 2` 不带 `--sigma` 退出码非 0；
    - `Case 4`：将第二阶段 3 个目录的第 0 步 `eval.jsonl` 翻转后运行 `--phase both`，返回码 `0`（证实两阶段 `_check_starts` 未交叉关联）；
    - `1-decision memory_bytes()['feat_bytes']=124524 vs actual (_feat cap=1024 + _next_feat + dec.feat)=42587208`。
- **严重程度**：**建议**。
- **建议的处理方式**：M4 前或第二阶段选参前，在 `collect_phase2` 中若 `root / "phase1" / f"sigma_{tag}" / "rmpi"` 存在则将其并入 `_check_starts` 参照列表；`tasks/M3_review_r5.md` §5 第二阶段说明中提醒用户运行 `m3_select.py --phase 2 --sigma <选定σ>`（或直接运行默认 `--phase both`）；`memory_bytes()` 将 `elif` 改为独立计入 `dec.feat` 并增记 `feat_capacity_bytes`。

---

## 3. 逐项核对（对应任务第 2 节 6 项）

### 3.1 第一阶段的训练代码（`rmpi_square/` 与 `configs/m3_dev/sigma_*.yaml`）
- **对 Claude 验收结论的意见**：**同意**（`tasks/M3_review_r3.md` §1–2、`M3_review_r5.md` §1 判定训练代码与配置通过）。
- **依据（事实）**：
  1. **五个方法的实现与公平性**：逐行对照 `rmpi_square/methods/{fullchain_pg,rmpi_family,es_lowdim,common}.py`、`rmpi_square/{train,rollout,data,critics,eval,crn,fpo_policy}.py` 与 `Docs/PLAN.md`、`Docs/response_matched_policy_improvement/`：
     - 可训练参数统一为 `mlp.6.{weight,bias}`（`p=114,800`），生成器内部噪声统一为 `ξ=0`（`zero_sampling=True`），所有 7 个动作通道（含夹爪通道 6）统一加噪声、无任务定制掩码；
     - 同一 `(seed, sigma)` 下，5 个方法共用完全相同的 3 轮各向同性暖启动轨迹（含 `es_lowdim` 在暖启动期也取 `es_params=None`、`law=iso`）、相同的 `CriticBundle` 初始权重及独立价值基线随机流 `gen_v`（stream 21）；
     - 超时截断口径一致：策略更新的回报 `G_t` 调用 `policy_update.returns_and_weights` 按有限时域计算（400 步超时不 bootstrap），中途成功终止块完整保留 16 步 `base` 与 `eps`；评论家半马尔可夫 TD 目标 `r^(ℓ) + γ^ℓ (1 - success) min(Q̄_1, Q̄_2)` 仅成功终止、超时 bootstrap，`γ=0.995`；
     - 方法 4（`C=I`）、方法 5（`C = 0.25I + 0.75·16·Π_const`，`tr(C)=112`，`root @ inv = I`）、方法 6（`U = P L^{-T}`，`σ_ES = σ / sqrt(mean ||R L^{-T}||^2)`，每回合固定 `z_e` 不另加动作噪声，步长 `Δx = σ_ES g sqrt(2κ / (||g||^2 + V'))`，只做参数与动作 RMS 上限回溯、不做得分替代量检查，`g=0` 或整轮首块回报全同跳过）、方法 7（`prepare_block` + `Block.finish`）及方法 2（全链 VJP 得分梯度单方向送入 `calibrate`）均与规格严格一致；
     - 步长瞄准系数 `action_rms_aim=0.99` 对方法 2、4、5、6、7 全部一致生效，上限检查 `<= action_rms_cap * (1 + 1e-6)` 未放宽；`git diff e6e6e4b 81e37bd -- Docs/response_matched_policy_improvement/` 确认仅 `calibrated.py` 有已批准的 2 行改动，参考自检 32 项全过。
  2. **100 万步长跑安全性**：
     - **显存与内存**：网络前向/JVP/VJP 无跨轮计算图残留，`adapter._obs_cache` 未被启用（恒为空），显存随回放增长为 0；主机内存仅 `ReplayBuffer` 随决策数线性增长至 ~66k 条（增长约 `+12.5 GiB`，见 §3.5）；
     - **随机数**：`MAX_DECISIONS = 25` 在 `horizon_steps=400, chunk=16` 下每个决策至少前进 1 步、非终止决策前进 16 步，最多触发 `d=0..24` 共 25 次，数学上不可能越界；各 `(seed, round_idx, env_idx, stream)` 与持久化 `torch.Generator` 在 100 万步内无碰撞或重复；
     - **评估触发、收尾与异常记录**：第 0 步强制评估一次，此后 `steps // 50000 > last_eval_bucket` 每跨过 5 万步评估一次（单轮最多 `30×400=12,000 < 50,000` 步，不会跳桶），`env_steps >= 1,000,000` 退出循环后 `maybe_eval(force=True)` 通过 `last_eval_steps == steps` 自动去重避免重复评估；启动时 `cleanup_run_outputs` 非递归清理同目录旧 `metrics.jsonl`、`eval.jsonl`、`summary.json`、`failure.json`、`theta_step_*.safetensors`；任何异常在 `finally: vec.close()` 关闭子进程并写 `failure.json` 且不写 `summary.json`。
  3. **15 份运行配置与 `auc` 算法**：`verify_select_and_code.py` 逐项核对 `configs/m3_dev/sigma_{0.035,0.070,0.140}.yaml` 全部字段与 `PLAN.md`、`m2_square.yaml` 一致（`eval_set: dev`、`eval_scenes: 200`、`eval_every_steps: 50000`、`budget_steps: 1000000`、`action_rms_aim: 0.99`、`action_rms_cap: auto`、`cpu_threads: 4`，结合 `m3_run_queue.py` 传入 `--seed 100`）；实测 `trapezoid_auc` 在超预算终点处精确线性插值到 `1,000,000` 后做梯形积分除以 `1,000,000`，与手算解析值误差 `0.0`。

### 3.2 N1–N7 是否均已正确解决及是否引入新问题
- **对 Claude 验收结论的意见**：**同意**（`tasks/M3_review_r2.md` §1–4、`M3_review_r3.md` §1–2）。
- **依据（事实）**：
  - **N1（F1）**：`disable_low_precision()` 已删除，改为 `assert_matmul_fp32()` 只读断言 `matmul.allow_tf32 == False`，`cudnn.allow_tf32` 保持默认 `True`；独立核对 `runs/M3/timing/sfg_eval0/eval.jsonl` 第 0 步为 `94/200`，200 个场景的 `lengths` 和 `success_flags` 与 `runs/M2/timing/rmpi/eval.jsonl` 第 0 步逐位相等；独立复跑 `m3_check_start.py` 对 `runs/M3/smoke/*` 全部 7 个方法目录通过。
  - **N2（F3）**：`sfg_critics.py:160`、`methods/sfg.py:138,144,251,264,273,296-306`、`sfg.py:94-171` 对 critic 损失、actor 损失、提案参数、投影距离、已提交参数全部做了有限性检查并抛 `NonFiniteError(FloatingPointError)`，`train.py:468-479` 捕获后写 `failure.json`（`reason="non_finite"`）并以退出码 1 结束；`project_proposal` 在 `d(1e-12) > δ` 或 `α == 0` 时直接返回 `theta.detach().clone()`，不再计算 `theta + 0.0 * direction`。`test_m3_sfg.py` 与 `test_m3_failure.py` 实测通过。
  - **N3（F6 + S1 + S4）**：`m3_select.py` 已补齐 `math.isfinite` 与 `[0, 1]` 校验、`MARGIN - 1e-12` 容差、`selection_phase{1,2}.json` 与合并 `selection.json` 写回、分 σ 暖启动校验及淘汰运行配置校验。
  - **N4（F7）**：`train.py:51-59` 启动时清理指定旧结果文件与旧 `theta_step_*.safetensors`，不递归误删子目录。
  - **N5（F8）**：`train.py:244` 统一按配置设 `torch.set_num_threads(4)`，队列与测速脚本统一导出 `OMP/MKL/OPENBLAS_NUM_THREADS=4`（每轮清空 `PinnedRowGather._slots` 未采纳，251 GiB 内存下合理，不影响结果）。
  - **N6（F9）**：`crn.py:25-39` 已同时避开 `EVAL_SEED0`、`FILL_SEED0`、`DEV_EVAL_SEED0` 三个 `[base, base+10_000)` 区间（偏移 `+1,000,000` 后落入 `11M/21M/31M` 不会二次碰撞），且种子 `{0..4, 100}` 前 200 轮 × 30 环境共 36,000 个场景种子与修改前快照逐一相同（`test_m3_evalset.py` 实测通过）。
  - **N7（F2 + F5 + F9）**：SFG `action_rms` 已改为本轮新采集决策观测上的逐元素 RMS 并附记 `probe_action_rms`，不适用项记 `None`；`test_m3_aim.py` 已补 `finish_block` 与 `es_lowdim` 测试；`m3_dev_commands.sh` 纯打印无写盘副作用。

### 3.3 选参脚本 `scripts/m3_select.py`
- **对 Claude 验收结论的意见**：**基本同意**（同意其严格执行 PLAN 选参规则、第一阶段跑完后不会误报错或误选；仅补充建议项 P3.1）。
- **依据（事实）**：
  - 不仅复跑了 `tests/test_m3_select.py`（10 项全过），还编写 `/tmp/rmpi_recheck_M3_r2/verify_select_and_code.py` 按 `train.py` 真实落盘格式构造完整 15+3 目录树（200 场景第 0 步 + 20 个每 5 万步评估点 + 超预算插值点、按 σ 变化的 3 轮暖启动 `metrics.jsonl`、完整 `config.json` 与 `summary.json`），并结合 GPU1 上真实运行 `rmpi_square.train --config configs/m3_dev/sigma_0.035.yaml` 产出的 `config.json` 对照校验：
    - 差值 `< 1` 个百分点（`0.589` vs `0.580`）取默认 `0.07`；恰好高 `1.00` 个百分点（`0.57` vs `0.56`）取挑战者；
    - 第一阶段任一运行出现 `failure.json`（含 `non_finite`）均报错退出且不写任何结果；
    - 第二阶段 `reason="non_finite"` 正确淘汰并核对淘汰目录 `config.json`，非数值发散失败（如 `reason="exit"`）正确报错拒绝淘汰，写出 `m4_square.yaml` 字段完整且 `eval_set="formal"`；
    - 仅存 P3.1 小缺口（第二阶段未与第一阶段交叉核对第 0 步评估，单独跑 `--phase 2` 需显式传 `--sigma`），不影响第一阶段。

### 3.4 共享作业列表 `scripts/m3_run_queue.py` 与第一阶段启动命令
- **对 Claude 验收结论的意见**：**部分同意**——同意其在常规并发、信号停止（`SIGINT`/`SIGTERM`/`SIGHUP`）、`kill -9`、作业失败与重跑下**不会重复跑、漏跑或把没跑完的当成跑完**，也核对确认 `tasks/M3_review_r5.md` 第 4 节的 4 条 tmux 命令语法、会话名、路径与日志重定向均无误；但补充指出极端资源竞争下的 P2 三处边界问题。
- **依据（事实）**：
  - 复跑 `tests/test_m3_queue.py`（15 项全过），并编写 `/tmp/rmpi_recheck_M3_r2/verify_queue_adversarial.py` `Queue Test 1` 做 4 worker 混合混沌测试（3 个 worker 并发启动 -> 对 `w1` 发 `SIGTERM` 停止进程树 -> 对 `w2` 发 `SIGKILL -9` 留孤儿进程保锁跑完 -> 中途加入 `w3` -> 注入 1 个退出码 `5` 的失败作业 -> 无 `--retry-failed` 空跑跳过 -> 加 `--retry-failed` 精确补跑最后 1 个）：15 个作业全部恰好完成 1 次（0 重复、0 遗漏、0 误判完成）。
  - 同时 `Queue Test 2/3` 实证了 P2（同时启动资源检查 TOCTOU、单卡显存饥饿时持锁阻塞他卡 worker、0 字节损坏 JSON 抛 `JSONDecodeError`）。鉴于当前机器完全空闲（`229 GiB` 可用内存、双卡无他人进程），第一阶段可直接启动，建议在第二阶段或 M4 前修补 P2。

### 3.5 内存判断（`tasks/M3_review_r3.md` 第 4 节：开始约 38 GB、末期约 50 GB，有他人使用时建议跑 3 个）
- **对 Claude 验收结论的意见**：**同意**（测量方法恰当、推算量级准确，跑 3 个的建议稳妥合理；补充两项细化核算）。
- **依据（事实）**：
  1. **测量方法正确**：30 个 `spawn` 仿真子进程与主进程共享大量只读 `.so` 映射（`libtorch`、`libmujoco`、`libcudnn` 等）。若简单累加 RSS 会重复计入共享页；按进程树累加 `/proc/<pid>/smaps_rollup` 的 `Pss` 才是真实物理内存增量。
  2. **独立实测复核**：本次在 GPU1 上实测 `configs/m3_dev/sigma_0.035.yaml --method rmpi --seed 100 --max-rounds 1 --no-eval`（32 个进程：主进程 + `resource_tracker` + 30 个仿真 worker），结果与 `/tmp/rmpi_review_M3/mem/trace.txt` 高度吻合（注：`mem.py` 与 `free -h` 单位实为二进制 **GiB**，审查写成 GB）：
     - 树总 `Rss = 53.25 GiB`，树总 **`Pss = 39.47 GiB`**（其中私有匿名内存 `Pss_Anon = 35.72 GiB`，共享文件页 `Pss_File = 3.73 GiB`），宿主机 `MemAvailable` 最大回落 `42.19 GiB`，GPU1 整卡显存峰值 `9519 MiB`。
  3. **末期增长独立拆解**：30 个仿真子进程不存历史数据，内存恒定；主进程增长全部来自 `ReplayBuffer`。实测 `adapter` 特征维 `feat_dim = 10,377`（`41,508 B`/行）。到 100 万步（约 `66,000` 决策、`~4,000` 回合，`_n_feat ≈ 70,000 > 65,536`）时：
     - `self._feat` 扩容至 `131,072` 行占 `5.07 GiB`；`self._next_feat` 占 `2.55 GiB`；`Decision.feat` 占 `2.55 GiB`；原始 `uint8` 观测图像占 `~1.4 GiB`；动作与对象开销 `~0.4 GiB`，合计回放净增 **`~12.0 GiB`**（与 `runs/M3/timing/sfg/timing.json` 68k 决策时主进程 RSS 从 `1.86 GiB` 增至 `14.43 GiB`、净增 `+12.57 GiB` 完全吻合）。
     - 两项二阶修正大致相抵：① 3–4 个作业并发时会进一步分摊 `~3.5 GiB` 的 `Pss_File`（每多 1 个作业省 `~2.5–3 GiB`）；② 每轮 `cache_features` 中 `np.concatenate` 重分配 `_next_feat`（以及 ~90 万步 `_feat` 翻倍时）有 **`+2.55 GiB` 的瞬时峰值**。
     - 因此单作业稳态从 `~38–39 GiB` 增至末期 `~50–51 GiB`（瞬时 `~53 GiB`）；且第一阶段前 3 个作业都是等长的 `es_lowdim`（`~5105 s`），会在第一波末期**同时达到内存峰值**。3 并发末期约 `148–155 GiB`（在 `225–229 GiB` 可用内存、0 Swap 下留有 `~70–75 GiB` 安全余量），4 并发末期约 `196–204 GiB`（仅剩 `~21–30 GiB`，他人一开任务极易触发无 Swap 下的 OOM Killer），故“有人共用时先跑 3 个”的判断完全合理。

### 3.6 F4 测速脚本 `scripts/m3_concurrency.py`
- **对 Claude 验收结论的意见**：**反对“S2、S6 修改后现脚本已足以直接支撑‘一张卡能否放两个 SFG’结论”的判断**（同意 S6 排除 `rmpi` 第 1 训练轮以及信号清理的修复本身正确，但发现现脚本仍存在 P1 所述三处缺陷）。
- **依据（事实）**：见第 2 节 **P1**。`runs/M3/timing/concurrency_quick/report.json` 已实证第二段 `sfg_3e-6` 的第 2 轮、第三段 `sfg_3e-6` 的整段 `warmup_critic` 以及 `sfg_3e-5` 的第 2 轮均被当前重叠规则误删，且 SFG 减速比以 r1 中偏慢 11% 的单轮历史值为分母、未覆盖采集与整轮墙钟，也未考虑 `3e-5` 发散中断和 GPU0/GPU1 空闲显存差。须在跑 F4 正式实测前按 P1 修正。

### 3.7 未重复检查的部分说明
按任务第 2、3 节规定，本次未运行任何 100 万步训练、真实队列或 F4 正式实测；未重跑完整耗时的 `tests/test_m2_env.py`（8 项环境测试，M2/M3 r2 已全过且 `envs.py` 在 M3 中零改动）与 `tests/test_m1_adapter.py`（约 5 分钟闭环回归，已通过 `git diff` 确认仅输出默认路径一行改动，且 `runs/M3/regression/consistency.json` 在 r1/r2 均已核对与 M1 一致）；其余全部单元测试（参考自检 32 项、`test_m3_*.py` 全部 7 个文件 52 项、`test_m2_core.py` 11 项）、7 方法冒烟起点检查、D3 200 场景逐位核对、1 轮 30 环境 `m3_dev` 现场抽查以及选参/队列对抗测试均已独立运行验证。

---

## 4. 运行过的命令清单

所有带 Python/GPU 的命令均在工作目录 `/home/minashiki/RMPI` 下使用以下环境（除纯进程锁测试外）：
```bash
REPO=/home/minashiki/RMPI
PY=/home/minashiki/anaconda3/envs/RMPI/bin/python
export CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH=$REPO:$REPO/tests:$REPO/third_party/fpo-control/manipulation_experiments:$REPO/Docs/response_matched_policy_improvement
```

1. **建立临时目录、核对环境变量、工作区状态与提交历史**
   ```bash
   mkdir -p /tmp/rmpi_recheck_M3_r2 && echo "ORCA_CLI_COMMAND=${ORCA_CLI_COMMAND}" && git status -s && git log --oneline -n 10 && find rmpi_square scripts configs tests Docs tasks -maxdepth 3 -not -path '*/.*' | sort
   ```
   - 退出码 `0`：`HEAD` 为 `81e37bd`，工作区干净。

2. **核对相对基线 `e6e6e4b` 的改动文件统计**
   ```bash
   git diff e6e6e4b 81e37bd --stat
   ```
   - 退出码 `0`：52 个文件变更（`+8147 / -76`）。

3. **查看 Claude 审查临时目录、当前主机内存与双卡状态**
   ```bash
   ls -la /tmp/rmpi_review_M3/ && free -h && nvidia-smi
   ls -la /tmp/rmpi_review_M3/mem /tmp/rmpi_review_M3/q1 /tmp/rmpi_review_M3/t3 /tmp/rmpi_review_M3/t4 && head -n 50 /tmp/rmpi_review_M3/mem/* /tmp/rmpi_review_M3/t3/* /tmp/rmpi_review_M3/t4/* 2>/dev/null || true
   ls -la runs/M2/timing/ runs/M3/smoke/ runs/M3/timing/ && head -n 5 runs/M2/timing/*/summary.json 2>/dev/null || true
   ```
   - 退出码 `0`：主机可用内存 `229 GiB / 251 GiB`（Swap `0B`），GPU0 使用 `879 MiB / 24564 MiB`（仅桌面进程），GPU1 使用 `38 MiB / 24564 MiB`（无计算进程）。

4. **复跑参考实现自检（32 项）、全部 `tests/test_m3_*.py`（52 项）及 7 方法冒烟起点一致性检查**
   ```bash
   (cd $REPO/Docs/response_matched_policy_improvement && $PY -B -m unittest discover -s checks -p 'test_*.py') > /tmp/rmpi_recheck_M3_r2/ref_checks.log 2>&1
   $PY -B $REPO/tests/test_m3_aim.py > /tmp/rmpi_recheck_M3_r2/test_m3_aim.log 2>&1
   $PY -B $REPO/tests/test_m3_evalset.py > /tmp/rmpi_recheck_M3_r2/test_m3_evalset.log 2>&1
   $PY -B $REPO/tests/test_m3_sfg.py > /tmp/rmpi_recheck_M3_r2/test_m3_sfg.log 2>&1
   $PY -B $REPO/tests/test_m3_failure.py > /tmp/rmpi_recheck_M3_r2/test_m3_failure.log 2>&1
   $PY -B $REPO/tests/test_m3_select.py > /tmp/rmpi_recheck_M3_r2/test_m3_select.log 2>&1
   $PY -B $REPO/tests/test_m3_queue.py > /tmp/rmpi_recheck_M3_r2/test_m3_queue.log 2>&1
   $PY -B $REPO/tests/test_m3_concurrency.py > /tmp/rmpi_recheck_M3_r2/test_m3_concurrency.log 2>&1
   $PY -B $REPO/scripts/m3_check_start.py $REPO/runs/M3/smoke/frozen $REPO/runs/M3/smoke/fullchain_pg $REPO/runs/M3/smoke/sfg $REPO/runs/M3/smoke/rmpi_iso $REPO/runs/M3/smoke/rmpi_shared $REPO/runs/M3/smoke/es_lowdim $REPO/runs/M3/smoke/rmpi > /tmp/rmpi_recheck_M3_r2/check_start_smoke.log 2>&1
   ```
   - 退出码均为 `0`：32 + 52 项测试全部 `OK`，`start check passed for 7 run directories`。

5. **运行独立构造的真实格式选参、配置、`trapezoid_auc`、D3 与特征内存核对脚本**
   ```bash
   $PY -B /tmp/rmpi_recheck_M3_r2/verify_select_and_code.py > /tmp/rmpi_recheck_M3_r2/verify_select_and_code.log 2>&1
   ```
   - 退出码 `0`：验证 3 份 `sigma_*.yaml`、`trapezoid_auc` 超预算插值积分、D3 `94/200` 逐位一致、`feat_dim=10377`、`memory_bytes()` 漏计 `dec.feat`、以及 `m3_select.py` 各正常/异常/淘汰/跨阶段用例。

6. **运行共享作业池 `m3_run_queue.py`（仅 `--dummy-cmd`，路径均在 `/tmp/rmpi_recheck_M3_r2/`）并发与边界对抗测试，以及 `tests/test_m2_core.py`（11 项）回归抽查**
   ```bash
   $PY -B /tmp/rmpi_recheck_M3_r2/verify_queue_adversarial.py > /tmp/rmpi_recheck_M3_r2/verify_queue_adversarial.log 2>&1
   $PY -B $REPO/tests/test_m2_core.py > /tmp/rmpi_recheck_M3_r2/test_m2_core.log 2>&1
   ```
   - 注：首次运行 `verify_queue_adversarial.py` 因替身模板花括号未转义以退出码 `1` 停止，修正测试脚本后重跑退出码 `0`（验证 4 worker 并发+`SIGTERM`+`SIGKILL`+失败重试无重无漏，同时实测复现 P2 的三项边界行为）；`test_m2_core.py` 11 项全部 `OK`（退出码 `0`）。

7. **核对受保护文件 diff，并在 GPU1 上运行 1 轮 `configs/m3_dev/sigma_0.035.yaml`（`--max-rounds 1 --no-eval`）现场抽查进程树 PSS/显存与真实 `config.json` 兼容性**
   ```bash
   git diff e6e6e4b 81e37bd -- Docs/response_matched_policy_improvement/ tests/test_m1_adapter.py > /tmp/rmpi_recheck_M3_r2/diff_protected.txt
   $PY -B -m rmpi_square.train --config /home/minashiki/RMPI/configs/m3_dev/sigma_0.035.yaml --method rmpi --seed 100 --out /tmp/rmpi_recheck_M3_r2/spot_dev_rmpi_035 --max-rounds 1 --no-eval  # 由监控包装脚本启动并采样 smaps_rollup 与 nvidia-smi，日志见 /tmp/rmpi_recheck_M3_r2/spot_dev_live.log
   ```
   - 退出码 `0`：耗时 `113.0 s`，32 进程峰值 `Rss=53.25 GiB`、`Pss=39.47 GiB`（`Pss_Anon=35.72 GiB`、`Pss_File=3.73 GiB`），`MemAvailable` 最大下降 `42.19 GiB`，GPU1 显存峰值 `9519.0 MiB`，产出的真实 `config.json` 通过 `m3_select._expect_phase1` 校验。

8. **交付前工作区纯净度校验**
   ```bash
   git status -s && git diff --stat
   ```
   - 确认除新建 `tasks/M3_recheck_r2.md` 外，仓库内无任何被修改或新增的文件。
