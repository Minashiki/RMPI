# M1 复核 r1

> 复核人：Antigravity。日期：2026-12-20。
> 复核对象：`tasks/M1_review_r1.md`（以及 `tasks/M1_delivery_r1.md`、基线提交 `c784d2f` 后的全部新增代码与产物）。
> 复核全程只读，一次性验证脚本均保存在 `/tmp/rmpi_recheck_M1/`，未修改除本文件外的任何仓库文件或 `runs/M1/` 产物。

---

## 1. 逐条意见

### 1.1 审查发现 R1-1 至 R1-8

#### R1-1【需修改】纹理补丁不可复现
- **意见**：部分同意（同意核心要求，补充 `env/INSTALL.md` 中的其余换服务器可复现性缺口）。
- **性质**：事实。
- **理由**：
  1. 审查指出的纹理缺口属实：`env/INSTALL.md:17` 仅用文字说明从官方 robosuite `75a4c9f4...` 拷回 30 个 PNG，既无可执行命令也无哈希校验，换服务器照文档执行会在此处失败。
  2. 额外核对 `env/INSTALL.md` 发现还有三处同类可复现性缺口，建议借本次修改一并补齐：
     - `env/INSTALL.md:10-14`：`git clone` 未 `git checkout` 到 `env/third_party.lock` 锁定的 commit（`fpo-control` `8f460e44...`、`dexmimicgen` `940e8a1b...`）；
     - `env/INSTALL.md:62`：`pip install matplotlib seaborn tyro gdown imageio-ffmpeg wandb==0.20.1` 中前 5 个包未钉版本（虽然 `env/requirements-lock.txt` 已记录精确版本）；
     - `env/INSTALL.md:77-80`：未写出 `cd checkpoints/fpo && sha256sum -c ../../env/checkpoints.sha256` 校验命令（且第 93 行硬编码 `/home/minashiki/RMPI`）。
- **证据**：
  - `env/INSTALL.md:10-17,62,77-80,93`；
  - `git -C third_party/fpo-control status --ignored --short` 确认被忽略的新增文件仅为 `dexmimicgen/`、`textures/`（30 个 PNG）、`robosuite.egg-info/` 与 `__pycache__/`；
  - `ls third_party/fpo-control/manipulation_experiments/thirdparty/robosuite/robosuite/models/assets/textures/*.png | wc -l` 输出 `30`。

#### R1-2【记录，移交 M2】并行评估“取最先完成的 N 回合”带来偏差
- **意见**：同意（补充与 FPO 原脚本统计口径的细微差异）。
- **性质**：事实。
- **理由**：
  1. 用 `runs/M1/eval_main/summary.json` 的实际成功回合长度分布（88 条成功回合均值 `259.32`，范围 `138–398`；112 条失败回合全部为 `400`）做独立事件驱动 Monte Carlo 模拟（10,000 次重复，30 并行环境，取最先完成 200 回合，同歩平局按 `env_idx` 顺序截断，与 `scripts/m1_eval_baseline.py:93-105` 一致），结果与审查数值完全一致：真实成功率 `0.40 / 0.42 / 0.44` 时，合并口径 `successes/200` 的期望读数分别为 `0.41382 / 0.43427 / 0.45440`，正偏差约 `+1.38` 至 `+1.44` 个百分点。
  2. 补充事实：FPO 原入口 `eval_checkpoint.py:275,287-291,585,593` 同时计算了合并口径（日志第 296 行）与逐环境等权平均 `mean_success_rate`（第 585/593 行主报告）。在同一模拟中，`per_env` 均值的期望分别为 `0.40015 / 0.42023 / 0.44002`（几乎无偏，因为给完成回合数更多的环境降权），但 `m1_eval_baseline.py` 按派发 spec 3.4 报告合并口径 `88/200` 符合要求。扣除 ~1.4 个百分点偏差后，起点仍稳落 15%–75% 门槛内。同意 M1 不重跑、M2 改固定场景列表。
- **证据**：
  - `/tmp/rmpi_recheck_M1/recheck_04_seeding_throughput_fullobs.py` 输出：
    - `p_true=0.40: pooled=0.41382 (bias=+0.01382, se=0.00035) | per_env=0.40015 (bias=+0.00015)`
    - `p_true=0.42: pooled=0.43427 (bias=+0.01427, se=0.00035) | per_env=0.42023 (bias=+0.00023)`
    - `p_true=0.44: pooled=0.45440 (bias=+0.01440, se=0.00035) | per_env=0.44002 (bias=+0.00002)`
  - `third_party/fpo-control/manipulation_experiments/eval_checkpoint.py:275,287-291`；`scripts/m1_eval_baseline.py:88-105`。

#### R1-3【记录，移交 M2】FPO 包装器不能播种
- **意见**：同意（补充源码根因及 M2 复现固定场景的重播种陷阱）。
- **性质**：事实。
- **理由**：
  1. 除 `src/dexmg_env.py:279-283` 的 `seed()` 是空操作外，进一步核对源码发现：`RobosuiteGymWrapper.__init__`（`src/dexmg_env.py:78`）与 `create_vectorized_env`（`src/dexmg_env.py:634,663-684`）表面上接收了 `seed`/`seeds` 参数，但 `env_kwargs`（`src/dexmg_env.py:148-163`）从未把 `seed` 传给 `robosuite.make`，且 `reset(self, *, seed=None, options=None)`（`src/dexmg_env.py:285-289`）也忽略了 `seed`。
  2. 实测验证 robosuite 底层播种隔离性良好：向 `robosuite.make` 传入 `seed=42` 后，即便改变全局 `np.random.seed(111 vs 99999)`，第 1 次与第 2 次 `reset()` 的状态与图像差均为 `0.000e+00`（`nut_assembly.py:429` 使用 `rng=self.rng`）。但注意 M2 的**重播种陷阱**（见新发现 N4）：不能通过直接替换 `env.env.rng` 来重播种已有环境。
- **证据**：
  - `third_party/fpo-control/manipulation_experiments/src/dexmg_env.py:78,148-173,279-289,634,663-684`；
  - `/tmp/rmpi_recheck_M1/recheck_04_seeding_throughput_fullobs.py`：
    - `Global np.random changed (111 vs 99999), same robosuite seed=42: 1st reset diff: state=0.000e+00, img=0.000e+00; 2nd reset diff: state=0.000e+00, img=0.000e+00`；
    - `Native RobosuiteGymWrapper(seed=42) twice img max diff` 非零（确认 `seed` 参数被忽略）。

#### R1-4【更正事实】`model.safetensors` 不含 EMA 权重
- **意见**：同意（以精确参数顺序一一对应复核，并补测视觉编码器 EMA 与动作预测差）。
- **性质**：事实。
- **理由**：
  1. 审查脚本 `/tmp/rmpi_review_M1/ema_vs_safetensors.py` 按“同形状最近张量”匹配；我按 `list(policy.model.named_parameters())` 的精确顺序（即 `EMAModel.copy_to` 的实际写入顺序）与 `optimizer.pt["ema_state_dict"]["shadow_params"]` 逐一核对，全部 **27/27** 个参数（19 个 ViT 参数 + 8 个速度 MLP 参数）均与 `model.safetensors` 不同，最大绝对差 `0.338339`（`mlp.4.weight`，相对 L2 差 `8.64%`），`mlp.0.weight` 相对 L2 差 `13.69%`，`mlp.6.weight` 差 `0.047134`（相对 L2 `5.91%`），`mlp.6.bias` 差 `0.001887`（相对 L2 `2.52%`）；ViT 编码器也使用了 EMA（如 `vision_encoder.vit.pos_embed` 相对 L2 差 `5.62%`、`norm.weight` 最大差 `0.0223`）。
  2. 在 256 条真实 rollout 观测上，加载 EMA 与直接用 `model.safetensors` 的动作预测存在明显差异（环境单位 `max_abs=0.1255, mean_abs=0.0151, rmse=0.0223`）。
  3. 同时确认 `rmpi_square/fpo_policy.py:load_square_policy(..., load_ema=True)` 与 FPO 原生 `eval_checkpoint.load_policy(..., load_ema=True)` 加载出的全部 35 个 `state_dict` 张量逐元素最大差为 `0.0`。同意要求 delivery r2 更正该事实，并支持 M2 一次性将 EMA 权重导出为 safetensors。
- **证据**：
  - `/tmp/rmpi_recheck_M1/recheck_01_ema_and_loading.py` 输出：
    - `ema metadata: decay=0.9999, optimization_step=110001, power=0.995, min_decay=0.0`
    - `Summary: 27/27 differ, max|diff|=3.383389e-01`
    - `load_square_policy(load_ema=True) vs fpo_load_policy(load_ema=True): max_abs_diff across all 35 state_dict tensors: 0.0`
    - `Action diff EMA vs non-EMA on 256 obs (env units): max_abs=0.1255, mean_abs=0.0151, rmse=0.0223`

#### R1-5【补充实测】fp32 导数精度足够，末步近似偏差大
- **意见**：同意（补充 fp32 中心差分超阈的精确数学根因，以及局部 VJP 方向上的实测诊断量）。
- **性质**：事实。
- **理由**：
  1. 独立复测确认 `torch.backends.cuda.matmul.allow_tf32=False`（纯 fp32 矩阵乘，未启用 TF32），N=32 上干净输出 fp32 相对 fp64 误差 `2.07e-7`，全链 JVP `2.13e-7–2.38e-7`，局部 JVP `3.42e-7–3.77e-7`，全链 VJP `2.06e-7–2.93e-7`，与审查结论完全吻合。
  2. 查明 `test_m1_adapter.py` 中 fp32 中心差分超过 `1e-3` 的精确原因：方向 `p` 按 L2 单位化（`‖p‖_2 = 1`），而 `‖θ‖_2 = √114800 · RMS(θ) = 338.82 × 0.0478 = 16.19`。因此 spec 规定的最大步长 `ε = 1e-2 × RMS(θ) = 4.78e-4` 仅相当于 `2.95e-5 × ‖θ‖_2`，过小而落入 fp32 舍入抵消区（`runs/M1/consistency.json:246-260` 中步长缩小 10 倍误差恰好放大 10 倍）。实测在 fp32 下把 `ε` 放大到 `4.78e-3 / 1.5e-2 / 4.78e-2`，中心差分误差立即降至 `2.48e-4 / 7.89e-5 / 2.53e-5`（远小于 `1e-3`），证实 JVP 本身在 fp32 下无误。
  3. 补充末步近似诊断：在完整回合观测（含抓取与插入阶段）上的 3 个随机方向，`|J_last p|/|J p| = 0.225–0.245`，`cos = 0.653–0.661`；在更接近 RMPI 实际 `writer_basis` 构造的 3 个局部 VJP 方向（`p = vjp(local, θ, g_act)`）上，`|J_last p|/|J p| = 0.210–0.248`，`cos = 0.813–0.861`——余弦高于随机方向但仍有约 30°–36° 偏角、幅值仅约 1/4–1/5。
- **证据**：
  - `/tmp/rmpi_recheck_M1/recheck_03_adapter_and_jvp.py` 与 `recheck_04_seeding_throughput_fullobs.py`：
    - `matmul allow_tf32: False`，`||theta||_2=16.1946, RMS(theta)=0.047797, sqrt(p)=338.82`
    - `rand dir 0: fullJVP=2.38e-07 ... | fp32 FD: eps=4.8e-04:2.52e-03 eps=4.8e-03:2.48e-04 eps=1.5e-02:7.89e-05 eps=4.8e-02:2.53e-05`
    - `local-VJP dir 0..2: |Jlast|/|J|=0.210–0.248, cos=0.813–0.861`

#### R1-6【建议】闭环测试可能空过
- **意见**：部分同意（同意改进建议，更正对分支行为的准确描述）。
- **性质**：事实。
- **理由**：
  - `tests/test_m1_adapter.py:245-252` 在 `if/else` 之前有第 245 行 `self.assertLessEqual(same_obs_max, 1e-4)`，因此即使进入 `else` 分支也并非完全跳过适配器检查，仍会检查逐步同观测的开环一致；不过确实会跳过闭环 `pair_max <= 1e-4` 和 `same_success` 断言。另外若 `native_max <= 1e-4` 但 `same_success` 或 `same_len` 为假，`else` 中的 `assertGreater(native_max, 1e-4)` 会报错而非空过。
  - 本次实测 `native_max = 0.0` 且成败、步数全一致，走严格分支；同意 M1 不改、M2 改为不可重复直接失败。
- **证据**：`tests/test_m1_adapter.py:245-252`；`runs/M1/consistency.json:235-238`。

#### R1-7【记录，移交 M2/M4】吞吐数字口径不一
- **意见**：部分同意（同意主结论，但反驳/纠正审查中“每次重置 0.63 s”的推测，并补充失同步导致的真实瓶颈）。
- **性质**：事实（基于分波次实测；审查中的 0.63 s 推导属于建立在错误前提上的推测）。
- **理由**：
  1. **纠正 0.63 s 推测**：审查按 `(267.9 − 72480/512.5)/200 ≈ 0.63 s` 估算单次重置开销，该公式隐含假设 `512.5 env-steps/s`（12,000 步测量）不包含重置。实际上 30 环境跑 12,000 步 = 400 步/环境，加上 20 步 warmup，几乎所有 30 个环境都在该窗口内至少重置了 1 次。
  2. **实测揭露真实根因**（三组数字为何依次为 `1218.8 -> 512.5 -> 270.6`）：
     - 单环境实测 `env.step` 均值 `9.28 ms`，而单次 `env.reset()` 高达 **`1003.2 ms`**（robosuite 默认 `hard_reset=True`，`nut_assembly.py:184`、`base.py:274-279`，每次重置重建 MuJoCo XML 与 EGL 上下文）。
     - 30 环境 `AsyncVectorEnv` 连续运行 800 向量步（24,000 环境步）分波次实测：
       - **前 67 步（2010 环境步，对应 `throughput.json`）**：`0` 次重置（均在回合前 87 步内，最短成功 138 步）、仅 `4/67` 步调推理，**FPS = 1195.91**（`env.step` 均值 `24.25 ms`）；
       - **第 1 波 0..400 步（12000 环境步，对应 `throughput_extra.json`）**：共 `31` 次重置，但因 30 个环境同步启动，超时失败回合在第 400 步**同时并行重置**，仅占用 **12** 个向量步（`2.58` 次重置/重置步），重置阻塞总计 `15.34 s`，**FPS = 449.17**；
       - **第 2 波 400..800 步（12000 环境步，失同步后）**：重置数相同（`32` 次），但因成功回合长度随机分布（138–398 步）导致 30 环境**失同步**，重置分散到 **23** 个向量步（`1.39` 次重置/重置步），每个含重置的向量步均阻塞全部 30 个环境约 **`1.18 s`**，重置阻塞暴增至 `27.25 s`，**FPS 骤降至 296.06**；
       - 随更多波次完全失同步，`eval_main` 日志（`runs/M1/logs/eval_main.log`）显示累计 FPS 从 `steps=3000` 的 `449.0` 单调衰减至 `steps=72000` 的 `272.8`（最终 `270.56`），`eval_supp_a/b` 呈相同衰减曲线。
     - 同时，失同步使 `select_action` 触发频次从同步时的 `1/16`（6.25%）飙升至第 2 波的 `254/400`（63.5%），推理耗时占 `2.30 s / 12000 步`，折合 100 万步 `191.7 s`（为 delivery 估算 `13.54 s` 的 **14 倍**）。
  3. 同意移交 M2 用真实训练循环重测 M4 耗时，但应明确记录：delivery 选用 `512.54` 做主估算系统性低估了近 2 倍。
- **证据**：
  - `/tmp/rmpi_recheck_M1/recheck_04_seeding_throughput_fullobs.py`：`Single-env mean step time: 9.28 ms, mean reset time: 1003.2 ms`；
  - `/tmp/rmpi_recheck_M1/recheck_05_throughput_decomp.py`：
    - `Steps 0..67: FPS=1195.91, resets=0/0, infer=0.06s (4/67 steps), env.step(no reset)=24.25 ms`
    - `Wave 1 (0..400): FPS=449.17, resets=31 across 12 steps, env.step(w/ reset)=1278.5 ms (sum 15.34s), infer=1.07s (102/400)`
    - `Wave 2 (400..800): FPS=296.06, resets=32 across 23 steps, env.step(w/ reset)=1184.6 ms (sum 27.25s), infer=2.30s (254/400)`
  - `runs/M1/logs/eval_main.log`（`steps=3000 fps=449.02` -> `steps=36000 fps=327.98` -> `steps=72000 fps=272.83`）。

#### R1-8【细节】加载函数改写了配置
- **意见**：部分同意（补充事实：在当前检查点上该分支并未触发）。
- **性质**：事实。
- **理由**：`rmpi_square/fpo_policy.py:48-49` 仅在 `policy.ema_model is None` 时把 `config.ema_power` 改为 `1.0`。但 `trc7rbt0_step_110000` 的 `policy/config.json:72` 为 `ema_power=0.995 > 0`，`FlowMatchingPolicy.__init__`（`src/flow_model.py:108-114`）已构造 `policy.ema_model`，因此 `load_square_policy` 返回后 `policy.config.ema_power` 实测仍为 `0.995`（反而是 FPO 原生 `eval_checkpoint.load_policy(load_ema=True)` 在 `eval_checkpoint.py:433-434` 无条件将 `ema_power` 改写成了 `1.0`）。同意不要求修改。
- **证据**：`/tmp/rmpi_recheck_M1/recheck_01_ema_and_loading.py`：`p_no_ema.config.ema_power: 0.995 (ema_model is None: False)`，`p_fpo_ema.config.ema_power: 1.0`，`p_our_ema.config.ema_power: 0.995`。

---

### 1.2 验收项 A1–A6 复核

#### A1（环境与锁定文件）
- **意见**：同意（附 R1-1 及 `env/INSTALL.md` 补齐要求）。
- **性质**：事实。
- **理由**：`RMPI` 环境中全部模块 import 成功；当前 `pip freeze` 与 `env/requirements-lock.txt` diff 为空；4 个第三方仓库 commit 与 `env/third_party.lock` 一致；`env/checkpoints.sha256` 全部 19 个文件校验 `OK`；conda 环境列表未增删。仅 `env/INSTALL.md` 存在 R1-1 纹理命令/哈希及部分版本未钉死问题。
- **证据**：`diff -u env/requirements-lock.txt /tmp/rmpi_recheck_M1/pip_freeze_now.txt`（退出码 0，空输出）；`(cd checkpoints/fpo && sha256sum -c ../../env/checkpoints.sha256)`（19/19 OK）；`git rev-parse HEAD` 四仓库全匹配。

#### A2（原协议主评估）
- **意见**：同意。
- **性质**：事实。
- **理由**：逐项核实 `scripts/m1_eval_baseline.py`、`rmpi_square/fpo_policy.py` 与 `runs/M1/eval_main/{summary.json,logs}`：
  - **EMA 权重**：`load_square_policy(..., load_ema=True)` 实测与 FPO 原生 `load_policy(load_ema=True)` 全部 35 个状态张量差 `0.0`；
  - **16 步执行**：`load_square_policy` 在 `fpo_policy.py:72` 将 `policy.config.n_action_steps` 设为 `16`，位于 `init_action_buffers` 之前（日志中先打印的 `n_action_steps=8` 来自 `fpo_load_policy` 内部日志），`summary.json` 记录 `n_action_steps: 16`；
  - **全零初值与协议**：`zero_sampling=True`、`sampling_steps=10`、`horizon=16`、仅 `agentview` 相机、200 回合、30 并行环境；
  - **Wilson 区间**：手算 `z=1.96` 得 `[0.372977, 0.509285]`（精确 `norm.ppf(0.975)` 得 `[0.372978, 0.509283]`），与交付完全一致；补充 (a) 64/200、(b) 68/200 与 JSON 产物一致。
- **证据**：`runs/M1/eval_main/summary.json`、`runs/M1/eval_supp_a/summary.json`、`runs/M1/eval_supp_b/summary.json`、`scripts/m1_eval_baseline.py:35-54`、`/tmp/rmpi_recheck_M1/recheck_01` 与 `recheck_02`。

#### A3（一致性检查数值）
- **意见**：部分同意（通过结论成立，但指出 `test_01` 的局部同义反复与三处覆盖盲区，并已独立补测证实适配器确实等价）。
- **性质**：事实。
- **理由**：
  1. `runs/M1/consistency.json` 与审查复跑 `/tmp/rmpi_review_M1/consistency.json` 逐字节一致。
  2. **关于零误差是否同义反复**：
     - `test_01_zero_update_match`（`tests/test_m1_adapter.py:121-123`）计算 `max_abs_norm = 0.0` 时，比较的是 `ad.sample` 与 Cursor 自己在 `rmpi_square/fpo_policy.py:250-277` 复写的 `native_sample_from_noise`（两者共享 `ad.encode` 与同构 Euler 循环，未经过第三方 `predict_action_chunk`），**这一项比较确实属于同义反复**。
     - **但同测试第 124–127 行**直接调用了真正的第三方 `ad.policy.predict_action_chunk(obs, zero_sampling=True, sde_sampling=False)` 与 `ad.to_env(a)` 比较，同样测得 `max_abs_env = 0.0`；第 128–129 行把原生输出反演回归一化空间得 `9.54e-7`（我已证实该残差来自 `fpo_policy.py:247` 分母多加了 `+ 1e-8`，而 `lerobot/common/policies/normalize.py:245` 无 `1e-8`；按精确逆 `(env - mean)/std` 误差仅 `2.38e-7`）。
     - **独立补测验证**：`test_01` 从未直接校验 `ad.make_sampler(cond, xi).full(ad.theta0)`，也未测 `zero_sampling=False`（非零初值 `xi`）与 `n_action_steps=8`。我在 `/tmp/rmpi_recheck_M1/recheck_03_adapter_and_jvp.py` 中补测了全部三项（通过同 `torch.manual_seed(2026)` 对齐 `predict_action_chunk` 内部 `torch.randn`），结果 `|sample - sampler.full| = 0.0`、`|to_env(sampler.full) - predict_action_chunk| = 0.0`（无论 `zero_sampling=True` 还是 `False`），`n_action_steps=8` 切片 `D=56` 误差也为 `0.0`。因此**适配器与原生采样确实等价，零误差不是假象**。
  3. **关于闭环测试是否比较两条独立路径**：核对 `tests/test_m1_adapter.py:150-231`，`"native"` 分支由 `policy.select_action` 独立驱动环境，`"adapter"` 分支由 `ad.encode -> ad.sample -> ad.to_env` 独立驱动新建的同种子环境（虽在 `"adapter"` 循环内额外调用 `policy.select_action` 以计算 `same_obs_max`，但传入 `env.step` 的确为 `adapter_buffers.pop(0)`）。因此 10 种子闭环误差 `0.0`、成败和步数完全一致是两条独立路径的真实结果。
  4. **测试集代表性盲区**：`runs/M1/obs_rollout.npz` 仅含回合第 `0..31` 步（详见新发现 N5），未覆盖抓取/插入阶段；我已在 4 个完整回合观测上复核 JVP 与局部 VJP，数值行为一致。
- **证据**：
  - `diff -u runs/M1/consistency.json /tmp/rmpi_review_M1/consistency.json`（空输出）；
  - `/tmp/rmpi_recheck_M1/recheck_03_adapter_and_jvp.py`：
    - `zero_sampling=True`: `|sample - sampler.full|=0.000e+00`, `|to_env(sampler.full) - native|=0.000e+00`, `|sample - exact_inv(native)|=2.384e-07`
    - `zero_sampling=False`（非零随机 `xi`）: `|sample - sampler.full|=0.000e+00`, `|to_env(sample) - predict_action_chunk|=0.000e+00`, `|sample - exact_inv(native)|=4.768e-07`
    - `n_action_steps=8`: `shape=(256, 8, 7), D=56, max|diff|=0.000e+00`

#### A4（吞吐与耗时估算）
- **意见**：部分同意（各项原始实测与日志齐全，符合 M1 验收交付形式；但交付中的耗时估算公式存在多项实质性错误，不能作为 M4 排期依据）。
- **性质**：事实（代码与实测误差）+ 算术重估。
- **理由**：交付公式（`tasks/M1_delivery_r1.md:140-150`）除审查 R1-7 已指出的问题外，还有四处具体错误：
  1. **稳态 FPS 选值失真**：用第 1 波同步重置的 `512.54 env-steps/s` 低估长程失同步稳态（实测第 2 波 `296.1`、`eval_main` `270.6`），仅仿真耗时即低估近 2 倍（100 万步约 `3696 s` 而非 `1951 s`）；
  2. **推理频次公式忽略失同步**：按 `10^6 / (16×30) = 2083` 批算得 `13.54 s`，实测第 2 波失同步后 `63.5%` 的步需调推理，100 万步约 `191.7 s`（14 倍）；
  3. **更新次数与每轮轨迹数自相矛盾且单步计时口径不对应 RMPI**：FPO 的 `data_collection_steps=1600` 在 `finetune_online_rl.py:949` 是**每环境步数**（`1600×30 = 48,000` 总步），交付误当作总环境步得 `625` 次更新，同时又按每次 `32` 条轨迹（`32×338 ≈ 10,816` 步）算重放——`625 × 10,816 = 676 万步` ≠ 100 万步（按 32 轨迹/轮应约 `92` 轮）。另 `scripts/m1_throughput.py:162-194` 的 `measure_score_replay` 只测了 1 方向 JVP，`measure_jvp` 的 `local_vjp` 未含 `_prefix` 却在循环内调了两次 `local_map`；我实测真实 RMPI 接口 `prepare_block(N=32)` 为 `66.8 ms`、`block.finish(N=672)` 为 `62.1 ms`，合计约 `129 ms/轮`（92 轮仅约 `12 s`，不含评论家训练）；
  4. **完全漏计训练期定期评估**：按 `Docs/PLAN.md` 与 `BENCHMARKS.md §3.3` 需等间隔评估以计算曲线面积，若每 10 万步评估 200 回合（单次 ~268 s），单作业仅 10 次定期评估即需 ~45 min，而交付在 18 作业总计中只加了 1 次冻结评估（268 s）。粗算单作业（不含评论家/SFG）已约 `62 + 45 ≈ 107 min`，两卡 9 波约 `16+ h`，远超交付的 `5.10 h`（亦明显高于保守估计的 `9.5 h`）。
- **证据**：`third_party/fpo-control/manipulation_experiments/finetune_online_rl.py:949`；`scripts/m1_throughput.py:128-194`；`/tmp/rmpi_recheck_M1/recheck_04`（`prepare_block=66.8 ms, block.finish=62.1 ms`）；`/tmp/rmpi_recheck_M1/recheck_05`。

#### A5（事实清单）
- **意见**：部分同意（总体全面，但除 R1-4 外还存在 1 处实质性错误、1 处预处理遗漏和 3 处行号错位）。
- **性质**：事实。
- **理由**：逐项对照源码核查 `tasks/M1_delivery_r1.md:162-171`，发现四处审查未指出的问题：
  1. **实质性错误（夹爪动作机制）**：第 164 行称“夹爪同样 clip 到 [-1, 1]（`panda_gripper.py:55-57`）”，遗漏了 `panda_gripper.py:56` 对输入动作执行了 **`np.sign(action)`**（离散符号控制，正数每步闭合 0.2、负数每步打开 0.2，clip 作用在累积后的内部 `current_action` 上，而非对策略输出线性裁剪）；
  2. **图像预处理与 ViT 结构说明不完整**：第 166 行只写了“输入乘 255 后进入 ViT（`src/flow_net_mlp.py:197-200`）”，漏掉了前置的 `policy.normalize_inputs` 已按 `model.safetensors` 中的均值 `[0.8056, 0.7979, 0.7772]`、标准差 `[0.2744, 0.2792, 0.2849]` 对 `[0,1]` 图像做了 `MEAN_STD` 归一化，且 `vit.py:84` 随即执行 `/ 255.0 - 0.5`（乘除 255 抵消）；此外 ViT 实际走 `PatchEmbed2`（两层卷积，输出 81 patch，`repr_dim=10368`，`vit_patch_size=8` 未被动态读取）且 `vit.py:152` 硬编码 `sdp_kernel(enable_math=False)`（这才是 ViT 不能直接跑 fp64 的直接源码原因）；
  3. **3 处 `policy/config.json` 行号错位**：`n_obs_steps=1` 写 `:2`（实为 `:3`）；`transported_clip_value=null` 写 `:39`（实为 `:42`，第 39 行是 `mlp_output_scale`）；`mlp_dims` 写 `:50-54`（实为 `:52-56`）；
  4. **训练数据补充**：`third_party/fpo-control/manipulation_experiments/docs/reproduce.md:165,169` 注明 Square 预训练使用 `ankile/robomimic-mh-square-image` 且 `max_num_episodes=100`。
- **证据**：
  - `third_party/fpo-control/manipulation_experiments/thirdparty/robosuite/robosuite/models/grippers/panda_gripper.py:54-58`；
  - `third_party/fpo-control/manipulation_experiments/src/vit.py:39-47,84,105-131,152-155`；
  - `checkpoints/fpo/trc7rbt0_step_110000/policy/config.json:2-3,39,42,50-56`；
  - `/tmp/rmpi_recheck_M1/recheck_01_ema_and_loading.py`（`normalize_inputs` 缓冲区实测值）。

#### A6（`tests/test_m1_adapter.py` 退出码为 0）
- **意见**：同意。
- **性质**：事实。
- **理由**：核对 `runs/M1/logs/test_m1_adapter.log` 与 `/tmp/rmpi_review_M1/test.log`，6 项测试全过，退出码 0，未放宽阈值，fp32 FD 未过 `1e-3` 时按 spec 3.6 第 3、5 条补报并以 fp64 验收（`9.85e-11`、`1.28e-11`）。
- **证据**：`runs/M1/logs/test_m1_adapter.log`、`tests/test_m1_adapter.py:297-310,372-391`。

---

## 2. 新发现

### N1：夹爪通道 6 为 `np.sign` 离散符号执行器，外加高斯噪声 99%+ 无物理效应（而 OSC `[-1,1]` 裁剪基本不触发）
- **严重程度**：应在 M2 处理（事实清单更正可在 M1 r2 完成）。
- **描述**：
  - 针对 M2 在归一化动作空间加高斯噪声 `N(0, σ²I)` 的采集方案，我们在 4 个完整 Square 回合（3 成功 + 1 超时，共 72 个动作块 / 1152 动作步）上实测了动作分布、OSC 裁剪率与夹爪翻转率：
    1. **OSC 通道 0–5（`dx, dy, dz, drx, dry, drz`）**：干净动作全部严格落在 `[-1, 1]` 内（`|env|>=1` 为 `0.00%`，最大 `dx=+0.970`、`dz=+0.867`）。加噪后，`σ=0.03/0.05/0.07/0.10` 时 OSC 越界裁剪率均为 **`0.00%`**，`σ=0.15` 仅 `0.01%` 元素（`0.09%` 步），`σ=0.30` 仅 `0.03%` 元素（`0.17%` 步）。**OSC 的 `[-1,1]` 裁剪在常规探索尺度下几乎不构成偏差。**
    2. **夹爪通道 6**：`PandaGripper.format_action`（`panda_gripper.py:55-57`）对动作取 `np.sign(action)`。干净策略的通道 6 呈强双峰（`p05=-1.017`, `p95=+1.080`，`|env|<0.1` 仅占 `0.61%`），且 `std[6]=0.9998`。叠加归一化高斯噪声后，`σ=0.07` 时夹爪符号翻转率仅 **`0.09%`**，`σ=0.20` 仅 `0.43%`，`σ=0.30` 仅 `1.13%`。即通道 6（占全部 112 维中的 16 维 = **14.3%**）注入的噪声超过 **99%** 对仿真器无任何物理作用，仅增加得分估计方差；同时在 `0` 处呈阶跃不连续，违背 `matched.py:4-5` “所有维度为连续可控指令”的前提。
- **证据**：
  - `panda_gripper.py:55-57`；
  - `/tmp/rmpi_recheck_M1/recheck_04_seeding_throughput_fullobs.py`：
    - `ch6 (gripper): env min=-1.053 p05=-1.017 med=-0.659 p95=+1.080 max=+1.437 | |env|<0.1: 0.61%`
    - `sigma=0.07: OSC |a|>1 elem=0.00% | grip_flip=0.09%`
    - `sigma=0.15: OSC |a|>1 elem=0.01% any-of-6=0.09% | grip_flip=0.35%`
    - `sigma=0.30: OSC |a|>1 elem=0.03% any-of-6=0.17% | grip_flip=1.13%`
- **建议处理方式**：
  1. 在 M1 r2 的事实清单中更正夹爪通道为 `np.sign` 符号控制；
  2. M2 遵循 `README.md:144` 不随意手写通道权重，但在训练日志中增加逐通道裁剪率、夹爪符号翻转率与得分方差诊断；若 M3 开发种子显示夹爪噪声导致严重方差浪费或翻转抖动，再由协调者与用户决定是否调整探索范围。

### N2：95.5% 的成功回合在 16 步动作块中途提前终止，M2 需严格区分得分、折扣与 `SAME_STEP` 末态观测
- **严重程度**：应在 M2 处理。
- **描述**：
  - `runs/M1/eval_main/summary.json` 中 88 个成功回合有 **84/88（95.5%）** 长度不是 16 的倍数（`eval_supp_a` 95.3%，`eval_supp_b` 95.6%），即几乎所有成功都在动作块中途触发 `terminated=True`；而全部失败回合均在 400 步超时（`400 = 25×16`，恰对齐块边界）。
  - 这在 M2 带来三个极易写错的实现点：
    1. **RMPI 得分与回放（`calibrated.py:51,88`、`policy_update.py:58`、`README.md:101`）**：对中途终止的动作块，必须保留当初采出的**完整 16 步** `base` 与 `eps`，**严禁**按实际执行步数 `k<16` 事后把未执行步的 `eps` 或 `S` 置零——在相关协方差 `C^{-1/2}` 跨步耦合下，事后按终止结果掩码会破坏高斯得分无偏性，且会触发 `Block.finish` 形状断言；
    2. **折扣与半马尔可夫 TD（`policy_update.py:95-122`、`README.md:148`）**：必须记录每个决策块的实际执行步数 `ℓ ∈ {1..16}`，块内折扣回报对 Square 成功块为 `r^(ℓ) = γ^(ℓ-1) · 1.0`；成功终止与 400 步有限时域超时均不应 bootstrap（`policy_update.py:97`）；
    3. **`AsyncVectorEnv(autoreset_mode=SAME_STEP)` 观测错位**（`src/dexmg_env.py:701`）：在 `done=True` 的那一步，返回的 `obs` 已经是**下一回合 reset 后的初始观测**而非旧回合末态。M2 构造 TD 转移和轨迹切片时，不能误把该 `obs` 当作旧回合的终止下一状态。
- **证据**：`/tmp/rmpi_recheck_M1/recheck_02_r1_2_bias_sim.py`（`succ_lens % 16 != 0: eval_main 84/88 (95.5%), eval_supp_a 61/64 (95.3%), eval_supp_b 65/68 (95.6%)`）；`src/dexmg_env.py:311-324,701`；`Docs/response_matched_policy_improvement/README.md:101,148`。
- **建议处理方式**：把上述三条口径明确写入 M2 派发 spec，并要求单元测试覆盖“动作块第 `k<16` 步成功终止”与“400 步超时”的回报、权重、得分与 TD 目标。

### N3：30 环境失同步 + `hard_reset=True`（1.0–1.2 s/次）使真实稳态吞吐只有交付估算的一半，且漏计定期评估时间
- **严重程度**：应在 M2 处理。
- **描述**：见 R1-7 与 A4。30 环境失同步后，单次 1.0–1.2 s 的 `hard_reset` 串行阻塞全部 worker，长程稳态 FPS 为 ~270–296（而非交付主估算用的 `512.54`），`select_action` 推理调用增至 63.5% 的步数；加上交付公式误读 FPO `data_collection_steps` 并完全漏计训练期定期评估，M4 实际总墙钟时间预计为 `16–20+ h`（不含评论家训练与 SFG），远高于交付的 `5.10 h`。
- **证据**：`/tmp/rmpi_recheck_M1/recheck_04` 与 `recheck_05`；`runs/M1/logs/eval_main.log`。
- **建议处理方式**：M2 在真实训练循环中实测单轮（含失同步 rollout、评论家训练、RMPI 更新与定期评估）耗时并重算 M4 预算；如需加速，可在 M2 单独做 `hard_reset=False` 的物理/渲染一致性测试（注意 `robosuite/environments/base.py:267` 有黑屏 TODO，未经验证不得直接关闭）。

### N4：Robosuite 复用环境重播种存在 `placement_initializer.rng` 缓存陷阱
- **严重程度**：应在 M2 处理。
- **描述**：`NutAssembly._load_model`（`nut_assembly.py:415-430`）仅在 `self.placement_initializer is None` 时将 `self.rng` 传给 `UniformRandomSampler`。若 M2 复用已有环境实例并在每次评估前直接执行 `env.env.rng = np.random.default_rng(scene_seed)`，物体摆放器仍持有旧 `rng` 对象引用，无法复现固定场景。
- **证据**：`/tmp/rmpi_recheck_M1/recheck_05_throughput_decomp.py`：
  - `Replacing env.rng = default_rng(100): img max diff vs 1st reset = 9.020e-01`
  - `In-place bit_generator.state restore: img max diff vs 1st reset = 0.000e+00`
- **建议处理方式**：M2 实现固定场景列表时，采用原地更新 `env.env.rng.bit_generator.state = np.random.default_rng(scene_seed).bit_generator.state`（或同步重置 `placement_initializer`），并用单测验证同一环境重复加载同一场景种子时首帧差为 `0.0`。

### N5：`obs_rollout.npz` 仅覆盖回合前 32 步，`test_01` 未测 `Sampler.full` 与非零初值
- **严重程度**：建议（已在本次复核中独立补测确认无 bug，不阻塞 M1）。
- **描述**：`scripts/m1_collect_obs.py:45-56` 在 8 个并行环境上连续记录前 256 条观测，只覆盖每回合前 32 步（夹爪全开 `[-1.07, -0.90]`，`eef_z ∈ [0.901, 1.023]`），未包含抓取与插入阶段（`eval_main/observations.npz` 同理仅覆盖前 9 步）。同时 `test_01_zero_update_match` 未覆盖 `make_sampler().full(theta0)` 与 `zero_sampling=False`。
- **证据**：`/tmp/rmpi_recheck_M1/recheck_03`、`recheck_05`（`obs_rollout.npz: eef_z min/max=0.901/1.023, grip_qpos0 min/max=0.0208/0.0396`）。
- **建议处理方式**：M1 无需重跑；M2 扩充适配器/训练单测时，改为从完整回合均匀抽样观测，并将 `Sampler.full` 与非零 `xi` 纳入回归测试。

---

## 3. 总结

**基本同意“M1 门槛通过、无需改动 M1 代码或重跑评估”的核心结论**，但对“只需修改 R1-1 与 R1-4”提出两项低成本补充，建议一并纳入本次 `M1_delivery_r2`（均为文档与锁文件修订，不改代码、不重跑实验）：

1. **门槛与核心代码均站得住**：
   - 原协议主基线 `88/200 = 44.0%`（Wilson 95% `[37.30%, 50.93%]`），即便扣除 R1-2 约 `1.4 pp` 的并行完成偏差，仍稳落 15%–75% 区间内；
   - 经非同义反复独立复核（含 `Sampler.full`、`zero_sampling=False` 非零初值、`n_action_steps=8` 及两条独立闭环路径），适配器与 FPO 原生采样逐位一致（`0.0`），fp32 导数精度约 `2e-7`（fp32 FD 超阈仅源于 `RMS(θ)` 步长在 `p=114800` 下过小导致的舍入抵消），可安全进入 M2。
2. **建议随 R1-1 / R1-4 在 r2 顺手补齐的文档项**：
   - **随 R1-1 改 `env/INSTALL.md`**：除纹理拷贝命令与 `env/robosuite_textures.sha256` 外，一并补全第三方仓库 `git checkout`、第 62 行 5 个未钉版本包和 `checkpoints.sha256` 校验命令；
   - **随 R1-4 改 `tasks/M1_delivery_r2.md`**：除更正 EMA 事实外，一并更正事实清单中夹爪通道 6 的 `np.sign` 机制、补全图像 `MEAN_STD` 与 ViT `PatchEmbed2` 预处理链路、修正 3 处 `policy/config.json` 行号，并在 A4 备注长程失同步稳态吞吐（~270 env-steps/s）及原公式未计定期评估的局限。
3. **移交 M2 派发说明的新增要点**：N1（夹爪 `np.sign` 翻转率与方差监控）、N2（95.5% 动作块中途成功终止的得分/折扣/`SAME_STEP` 末态口径）、N3（失同步 `hard_reset` 吞吐与定期评估预算重测）、N4（robosuite `bit_generator.state` 原地重播种）。
