# M2 派发 r2：按审查结论修改

> 派发人：Claude。日期：2026-12-21。本文件自包含。仓库根目录为 `/home/minashiki/RMPI`，下文路径均相对于它。

## 0. 背景

本项目研究 RMPI，一种在线微调预训练连续动作生成策略的方法。第一批实验在 Robomimic Square（图像观测）上进行，按 `Docs/PLAN.md` 推进。

M2 的任务是实现共享的在线训练框架和方法 1/2/4/5/6/7，规格见 `tasks/M2_dispatch.md`。上一位实现者已经交付了第一版，记录在 `tasks/M2_delivery_r1.md`，代码就是工作区中相对提交 `9e7c0d4` 的全部未提交改动。

第一版经过两轮审查：
- `tasks/M2_review_r1.md`：Claude 首轮审查；
- `tasks/M2_recheck_r1.md`：Antigravity 复核；
- `tasks/M2_review_r2.md`：Claude 裁决，含最终修改清单与用户审批。

用户已批准修改。你的任务是在现有代码上完成这些修改。

开始前请依次阅读：
1. `tasks/M2_dispatch.md`：规格，仍然有效；
2. `tasks/M2_delivery_r1.md`；
3. `tasks/M2_review_r2.md`：以它为准，尤其是第 2、3 节；
4. 需要数值和理由时，再查 `M2_review_r1.md`、`M2_recheck_r1.md`。

Antigravity 的一次性测量脚本在 `/tmp/rmpi_recheck_M2/`，Claude 的在 `/tmp/rmpi_review_M2/`，可以参考，例如 R1-1 的合成链、R1-2/R1-3 的显存与耗时测量。

## 要做的修改

1. **R1-1 每步计算 TD 目标**
   - 在 `critics.py` 的 `train_critics` 中：每一步、每个评论家（Q1、Q2 各自独立有放回抽样），对自己的小批 idx，在 `no_grad` 下用**当前**两个目标网络计算目标：`y = r^(ℓ)[idx] + γ^{ℓ[idx]} (1−success[idx]) min(Q̄1, Q̄2)(next_feat[idx], u'[idx])`。
   - 软更新 τ=0.005 照旧。
   - `u'` 每轮开始时按本轮策略预先算一次。
   - 不再对全回放一次性计算目标。
   - 新增单元测试：一条 ≥ 8 个决策、只有末块有奖励的合成链，训练 3000 步，断言首个决策的 Q 明显大于 0，阈值写明理由。用旧的“整轮固定目标”逻辑跑同一测试应当失败，旧逻辑可在测试中用一个局部函数复现。delivery 里报告新旧两者的数值。

2. **R1-2 特征移到主机内存**
   - 特征存在主机内存中一块连续、只追加的数组里，可以按容量倍增或预分配。不要再每轮对大量小数组做 `np.stack`。
   - `next_feat` 去重：用同一回合下一个决策的特征行号表示，只有回合末态单独存一行。
   - 每步只把小批传到 GPU。
   - V 和 Q 的训练都按这个方式。
   - 改正 `memory_bytes`：`obs` 与上一决策的 `next_obs` 是同一个对象，不要重复计数。
   - 验收：分别在约 4k 和约 64k 个决策的回放上（可用复制的真实决策预填），报告单作业的 `torch.cuda.max_memory_allocated`、`memory_reserved`，以及 `nvidia-smi` 进程占用（含 30 个 EGL 子进程）。`rmpi` 和 `es_lowdim` 都要测，增长不超过 0.5 GiB。同时报告主机内存（RSS）。

3. **R1-3 `u'` 用缓存特征计算**
   - 用缓存的下一观测特征直接调用 `adapter.sample(θ, cond, xi=0)`，批大小 ≥ 1024。
   - 已完成回合的块内折扣奖励、回报 G、权重 w 在入库时算好并缓存，不再每轮对全回放跑 `returns_and_weights`。
   - 验收：在真实回放上与旧实现的 `u'` 比较，最大绝对差 ≤ 1e-5；报告 63k 个决策时的耗时。

4. **N1 冻结梯度**
   - 加载适配器后，把整个模型的参数设为 `requires_grad_(False)`。θ 仍以函数参数传入，JVP/VJP 只对 θ 求导。
   - 只做前向的路径加 `torch.no_grad()`，包括：
     - `ESLowDim.end_round` 中的 `full(θ)` 与回溯；
     - `make_local_and_full` 中的 prefix 与 base；
     - `rmpi_family` 异常分支中的重放。
   - M1 回归 6 项必须照样通过。报告 ES 计时轮的峰值显存。原来是 1627 MB，rmpi 是 775 MB。

5. **N5 重放一致性（约束）**
   - 无论特征缓存怎么重构，`make_full_map` 都必须与采集时同批、同顺序、同输入。原因：批大小不同时，误差可达 7.7e-6，超过 `Block.finish` 的 2e-6。
   - 可以在采集编码时顺带缓存 `obs` 特征供两边共用，但要保证逐位一致。
   - 每个训练轮记录 `replay_max_abs = max|tape.full(θ) − tape.base|`，ES 和方法 2 也记录。

6. **N2 收窄异常捕获**
   - `rmpi_family.end_round` 只捕获重放不一致这一种 `ValueError`，可按 `Block.finish` 的错误信息匹配。其余 `ValueError` 一律抛出。
   - 重放不一致时：记录最大误差和原因，跳过该轮更新；同一运行累计超过 3 次就报错退出，退出码非零。
   - 新增单元测试：非重放类的 `ValueError` 会抛出；第 4 次重放不一致会退出。

7. **R1-4 按后期回放规模重测耗时**
   - 前 1–6 项改完后，在回放已有约 63k 个决策时，重测 `rmpi`、`es_lowdim`、`fullchain_pg` 的 `train_s`、`direction_s`、`update_s`、`cache_s`。
   - 重测一卡同时跑 2 个作业、回放约 63k 时的整卡显存。
   - 重测 4 并发下 200 场景评估的耗时。评估几乎全是仿真，4 并发下仿真慢化约 1.50×，不要直接套整体系数。
   - M4 估算：
     - 公式中加入随回放增长的一项，例如按小回放和满回放两点线性插值；
     - 给出 103 轮与约 130 轮两档（策略变强后回合变短，轮数会增加）；
     - 改正 ES 评估时长误用 rmpi 数值的问题；
     - 给出推荐并发数和墙钟。
   - 测量时 GPU0 若有他人进程，照实记录。

8. **R1-5 AUC 与评估去重**
   - AUC 只在 `[0, budget]` 上积分，在 budget 处线性插值；summary 另外记录实际结束步数。
   - 循环结束后的强制评估，如果同一步数上已经评估过就跳过。但 `frozen` 在第 0 步的两次确定性评估必须保留。
   - 补 AUC 单元测试。

9. **R1-6 场景复现测试**
   - `test_fresh_and_reuse_match` 改为比较不同历史下 `reset_scene` 之后的轨迹：同一串动作至少 100 步，比较图像、状态、奖励、成功和超时标志，要求逐位相同。不同历史例如“先在别的场景跑若干步”和“新建后直接 reset_scene”。
   - `make_fresh_seeded_env` 删除，或在文档字符串里写明：它与 `reset_scene` 不等价，观测会滞后一个 0.002 s 物理子步（根因见 recheck R1-6），不得用于采集或评估。

10. **R1-7 清理**
    - `rmpi_family.begin_round` 不再第二次调用 `writer_basis`，改用 `calibrated.action_response(batch.full, θ, list(block.directions), fd).reshape(-1, r)` 计算 R。`rmpi_shared` 的 trace ratio 和 ES 的 σ_ES 都用这个 R。
    - 删除 `train.py:324-331` 的多余 `cache_features` 和空循环。
    - 删除 `scripts/m2_timing_pilot.sh` 里过时的并发段，或改为调用 `m2_concurrency.sh`。
    - `score_energy` 换成两项：
      - `osc_overflow_rate_per_channel`：通道 0–5 各自的越界率，越界指执行值绝对值大于 1；
      - 对有方向的方法，记录白化响应能量 `Σ‖S‖²` 在 7 个动作通道上的占比，其中 S 是 calibrate 中使用的 `inverse_root @ R / σ`，在本轮新数据上计算。

11. **N3、N4、N6、N7 中的小修**
    - `render_device_id()`：优先读 `MUJOCO_EGL_DEVICE_ID`；未设置时解析 `CUDA_VISIBLE_DEVICES` 的第一项；都解析不出整数就报错，不静默回退到 0。
    - `train.py`：默认要求 CUDA，不可用就报错退出，退出码非零。新增 `--device cpu` 选项，只供调试使用。
    - ES 诊断：
      - `trace_ratio` 记为 1.0；
      - 夹爪翻转率改为与未扰动 θ 的干净动作比较，`end_round` 中已经算过 `full(θ)`；
      - 透传 `fd`。
    - 方法 2：`calibrate` 透传 `halvings` 与 `fd`。
    - V 训练：`elapsed_frac` 透传 `horizon_steps`。
    - `max_directions`：从配置删除，或断言等于 2 并注明由参考实现固定。
    - 新回合的 `cache_features` 单独计时，记为 `cache_s`。
    - `scripts/m2_*.sh` 中改用 `PY="${PYTHON:-$HOME/anaconda3/envs/RMPI/bin/python}"`。

12. **env/INSTALL.md 追加一节**（用户已批准放宽保护）
    - 在文件**末尾追加**一节“EMA 导出”，写两条命令：运行 `scripts/m2_export_ema.py` 的命令，以及用 `env/ema_export.sha256` 校验的命令（`sha256sum -c`，按实际相对路径写）。
    - 已有内容一个字都不改。

13. **全部改完后重跑并写交付**
    - 依次重跑：
      - 参考自检；
      - `tests/test_m2_*.py`；
      - M1 回归（写到 `runs/M2/regression/`）；
      - 六个方法的冒烟；
      - 第 7 项的计时与并发测量。
    - 旧的 `runs/M2/{smoke,timing}` 及并发日志可以覆盖或另建子目录，写明即可。
    - 新建 `tasks/M2_delivery_r2.md`，不要修改 r1，内容包括：
      - 逐项说明 1–12 的改动与验收数值；
      - 改动文件清单；
      - 运行的命令及环境；
      - 输出摘要；
      - 更新后的 M4 估算与并发方案；
      - 未完成或存疑的点。

## 限制

- **可以修改或新建：**
  - `rmpi_square/**`、`configs/**`、`scripts/m2_*`、`tests/test_m2_*.py`；
  - `env/INSTALL.md`，只能在末尾追加；
  - `tasks/M2_delivery_r2.md`；
  - `runs/M2/**`；
  - 临时文件放在 `/tmp/rmpi_m2_fix/`。
- **不得修改：**
  - `Docs/**`（含参考实现）、`.gitignore`；
  - `env/` 下的其他文件；
  - `tasks/` 下的其他文件；
  - `runs/M1/**`、`third_party/**`、`checkpoints/**`；
  - git 配置。
- 不得执行 git commit，不得安装或卸载包，不得启动 100 万步正式训练。计时和测量只允许短跑。
- 运行环境同 r1：conda 环境 RMPI，`PYTHONDONTWRITEBYTECODE=1`，`WANDB_MODE=disabled`。
- 默认用 GPU1；并发测量需要时可用两张卡。
- 测试或命令以非零退出码结束一律算失败，需要修好。确实无法通过的，在 delivery 中写明原因，不得放宽阈值。
- 完成后用 worker_done 报告。
- 遇到规格没写清、需要做设计决定的地方，先在 delivery 中写明你的选择和理由；影响方法比较公平性的，停下来报告，不要自行决定。
