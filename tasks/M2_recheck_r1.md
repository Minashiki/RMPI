# M2 复核 r1

> 复核人：Antigravity（Gemini Neon High）。日期：2026-12-21。
> 复核对象：`tasks/M2_review_r1.md`（参照 `tasks/M2_dispatch.md`、`tasks/M2_delivery_r1.md`、`Docs/PLAN.md`、`Docs/TEAMFLOW/WORKFLOW.md` 及基线提交 `9e7c0d4` 之后的全部改动）。
> 复核全程只读，一次性脚本与输出均在 `/tmp/rmpi_recheck_M2/`，未修改仓库代码、配置、测试与 `runs/`。

---

## 1. 逐条意见

### 1.1 审查发现 R1-1 至 R1-9

#### R1-1【评论家 TD 目标整轮固定，目标网络不起作用】
- **意见**：**同意**。
- **理由**：源码确认 `train_critics` 在进入步循环前一次性用当前目标网络计算整个回放的 `targets`，随后 500/2000 步全部回归这组冻结目标，`_soft_update` 的结果整轮都不会被读取。实测 10 步合成链证实：旧实现每轮严格只能向前传播 1 个决策步，单轮 3000 步后仅末块接近真值，前 9 块全为随机目标网络的负噪声；即使跑满 6 轮（2000 + 5×500 步），也只传播到 `t=4..9`，`t=0..3` 仍无有效信号。改为每步按当前目标网络实时计算小批 TD 目标后，单轮 3000 步即可将全链 10 步收敛到接近真值。
- **证据（事实）**：
  - 源码：`rmpi_square/critics.py:124-147`。
  - 实测命令：`/tmp/rmpi_recheck_M2/check_r1_1_td.py`（GPU1，10 步链，末步第 16 子步奖励 1，`γ=0.995`，`τ=0.005`，`lr=3e-4`，`batch=64`）：
    - 真值 `Q(s_0..9)`：`[0.4507, 0.4883, 0.5291, 0.5733, 0.6211, 0.6730, 0.7292, 0.7901, 0.8561, 0.9276]`
    - 旧实现（1 轮 × 3000 步）：`[-0.3962, -0.1900, -0.2019, -0.0345, -0.2912, -0.1712, -0.2517, -0.3068, -0.1001, 0.9235]`
    - 旧实现（6 轮：2000 + 5×500 步）：`[-0.1415, -0.1956, -0.2329, -0.1026, 0.5692, 0.6643, 0.7242, 0.7863, 0.8569, 0.9276]`
    - 新实现（每步用当前目标网络，1 轮 × 3000 步）：`[0.4361, 0.4671, 0.5152, 0.5644, 0.6167, 0.6621, 0.7238, 0.7902, 0.8479, 0.9251]`
- **性质**：核心问题与传播机制为**事实**；对方法 4–7 与方法 2 公平性的影响为由机制推出的**合理推测**。

#### R1-2【回放特征常驻 GPU，100 万步时每卡 2 作业会显存溢出】
- **意见**：**同意**（并修正两处显存细节：实际情况比首轮审查估算更严峻）。
- **理由**：
  1. 特征维数与决策数核对无误：条件特征 10,377 维 fp32（`feat` + `next_feat` = 83,016 B/决策）；`runs/M2/timing/rmpi/summary.json` 为 58,766 步 / 3,710 决策（15.84 步/决策），100 万步约 63.1k 决策。
  2. **修正机制与实测值**：审查文中称 `train_critics` 传 `feat`+`next_feat` 约 4.9 GiB、且 `train_value` 另有 2.4 GiB 留在缓存分配器里。实测 63k 决策直接跑 `train_value` 后紧接 `train_critics` 发现：PyTorch 缓存分配器实际上**复用**了 `train_value` 释放的 2.44 GiB，但 `critics.py:125` 的 `self.q_values(next_feats, next_u, target=True)` 在 `critics.py:59` 对整块 63k 行做 `torch.cat([next_feats, next_u], -1)`（+2.46 GiB）并全批前向，使单作业 PyTorch 显存峰值达到 **8.024 GiB allocated / 8.105 GiB reserved**（较 4k 决策时的 0.760 / 0.822 GiB 净增 **+7.28 GiB**，高于 4.9 GiB 估算）。
  3. **修正起始占用**：`runs/M2/logs/conc_6_overlap_gpu.log` 显示，在小回放（仅 2–5 轮）下每卡 2 作业时，GPU0 已达 **21,053 MiB**（含 878 MiB 显示占用），GPU1 已达 **19,140 MiB**（含 37 MiB 闲置占用），单作业起步实际约 **9.1–9.5 GiB**，在 RTX 4090（PyTorch 可用 23.52 GiB，`conc_6_overlap_job3.log:404`）上仅剩约 3–5 GiB 裕量。不改 R1-2 的话，2 作业/卡远不到 100 万步（约 25–50 万步）就会 OOM；到 63k 时两作业总需约 33–35 GiB。
  4. **主机内存**：本机总内存 251 GiB（可用 230 GiB），4 作业各存原始观测（~2.7 GiB）+ 去重特征（~2.5 GiB）总计约 21 GiB，本机可承受；但若换到 32–64 GiB 内存服务器，建议在 R1-3 改为用 `next_feat` 后同步对 `next_obs` 去重或不再保留 `next_obs`。
- **证据（事实）**：
  - 源码：`rmpi_square/critics.py:59,86,117-129`。
  - 实测命令：`/tmp/rmpi_recheck_M2/check_r1_2_3_mem_speed.py`（GPU1）：
    - `feat_dim = 10377, feat+next bytes/dec = 83016`
    - `4k GPU`: `train_value` alloc `0.443 GiB` / res `0.490 GiB`；`train_critics` alloc `0.760 GiB` / res `0.822 GiB`
    - `63k GPU`: `train_value` alloc `2.853 GiB` / res `2.938 GiB`；`train_critics` alloc `8.024 GiB` / res `8.105 GiB`
  - 原始日志：`runs/M2/logs/conc_6_stagger_gpu.log`（单作业 GPU1：37 → 9,130 → 9,556 MiB）、`runs/M2/logs/conc_6_overlap_gpu.log`（`00:02:49` 时 4 作业分别占 GPU0 21,053 MiB、GPU1 19,140 MiB）。
- **性质**：实测显存与日志为**事实**；33–35 GiB 的双作业后期总量及提前 OOM 为**推算**。

#### R1-3【每轮把全部回放的下一观测重新过 ViT】
- **意见**：**同意**（并补充一条关键实测细节：仅跳过 ViT 不够，必须同步加大批大小）。
- **理由**：
  - 源码 `rmpi_square/methods/common.py:186-197` 确以 `bs=32` 对全部 `next_obs` 重新做 uint8 转换与 ViT 编码。
  - 实测 4096 决策旧实现耗时 `0.975 s`（0.238 ms/决策，外推 63k 约 **15.0 s/轮**，与审查 1.20 s / 18 s 同量级）。
  - **关键发现**：若仅改为用缓存 `next_feat` 调 `adapter.sample` 但保持 `bs=32`，4096 决策仍需 `0.737 s`（63k 约 **11.34 s/轮**），因为 10 步 Euler MLP 的小批核启动开销占了大头；只有把批大小提高到 `bs=1024`，实测 **63k 全量仅需 `0.955 s`**，且与旧实现 `max_abs_diff = 7.51e-6 ≤ 1e-5`（`bs=2048` 时 `0.90 s`、`5.54e-6`），满足审查验收阈值。
  - `compute_returns_weights` 实测 63k 真实单调回合序列耗时 **`1.473 s`**（每轮调用 2 次约 2.95 s），证实审查的 1.4 s 估算，入库缓存合理。
- **证据（事实）**：
  - 源码：`rmpi_square/methods/common.py:186-197`、`rmpi_square/data.py:63-79`、`rmpi_square/critics.py:88,123`。
  - 实测命令：`/tmp/rmpi_recheck_M2/check_r1_2_3_mem_speed.py`（使用 `runs/M1/obs_rollout.npz` 的 256 帧真实图像循环构造 4096 / 63000 决策）。
- **性质**：全部为**事实**。

#### R1-4【M4 耗时估算要按后期回放规模实测】
- **意见**：**同意**（并补充原估算的两处额外偏差）。
- **理由**：
  1. 确认 delivery §6.1 的顺序计时数据与 `runs/M2/timing/*/metrics.jsonl` 吻合（`rmpi` 暖启动均值 11.47 s、首训 29.72 s、后训均值 18.67 s；`es_lowdim` 11.84 / 33.61 / 23.78 s；`fullchain_pg` 11.97 / 16.16 / 14.81 s），且并发测量仅跑了 1 轮暖启动 + 1 轮训练（`configs/m2_concurrency.yaml`，`critic_steps=200`，`--no-eval`），均未覆盖满回放。
  2. **补充偏差 A（评估慢化系数低估）**：delivery §6.2 将 `s_4 = 1.391`（22.89 / 16.46）统一乘在包含评估的总作业时间 `T_job` 上。但 200 场景评估占 `T_job(rmpi)` 的 **48.6%**（1809 s / 3721 s），且几乎全是仿真；实测 `conc_1` vs `conc_4` 中 `sim_s` 从 `12.14 s` 增至均值 `18.15 s`（慢化 **`1.495×`**），而 `train_s` 几乎未变（1.82 s → 1.66 s）。因此评估段在 4 并发下的真实慢化更接近 1.50× 而非 1.39×，建议 R1-4 重测时也覆盖并发下的评估耗时或分项套用慢化系数。
  3. **补充偏差 B（固定轮数假设与轻微公式小误）**：delivery §6.2 设 `N_round = 103`（按初始 47% 成功率下每轮 9,794 步推算）；若正式训练中策略成功率提升，平均回合变短，达到 100 万步需要更多轮次（如均值降至 260 步则需 ~128 轮），从而增加非仿真轮次开销。另外 delivery §6.2 计算 `T_job(es_lowdim) = 4233 s` 时沿用了 `rmpi` 的评估时长（95.3 + 21×81.6），未用表中的 94.4 / 82.3（差 ~13 s，微小）。
- **证据（事实）**：`runs/M2/timing/{rmpi,es_lowdim,fullchain_pg,conc_1,conc_2,conc_4}/**/metrics.jsonl`；核对脚本 `/tmp/rmpi_recheck_M2/check_new_findings.py` 输出。
- **性质**：日志统计与公式核对为**事实**；策略变强后轮数增加及评估慢化接近 1.50× 为**推算/推测**。

#### R1-5【AUC 积分超出预算，结束时重复评估】
- **意见**：**同意**（并补充一条防回归提醒）。
- **理由**：
  - `rmpi_square/eval.py:90-101` 的 `trapezoid_auc` 确实在 `pts[-1][0] > budget` 时积分越界并除以 `budget`，不同方法因末轮超支步数不同会导致最多约 1% 的不公平偏差。
  - `rmpi_square/train.py:341`（跨过 1,000,000 步触发评估）与 `train.py:372`（循环结束后 `maybe_eval(state, force=True)`）确实会在同一步数上重复评估一次（浪费 ~82 s，并在 `eval.jsonl` 写两条重复记录）。
  - **防回归提醒**：`train.py:214-216` 对 `frozen` 方法在 `env_steps == 0` 时连续调用两次 `maybe_eval(state, force=True)` 以验证确定性（派发 3.8 明确要求）。去重逻辑切忌在 `maybe_eval` 内部无条件按 `steps == last_eval_steps` 跳过，而应只对循环结束后的最终强制评估去重（或在 `force=True` 时单独区分 `allow_duplicate`）。
- **证据（事实）**：`rmpi_square/eval.py:90-101`、`rmpi_square/train.py:50-86,214-216,341,372`。
- **性质**：全部为**事实**。

#### R1-6【场景复现测试只比首帧】
- **意见**：**同意**（并**查实了首轮审查未查实的精确根因**）。
- **理由**：
  1. 独立复现了 `reset_scene` 在三种不同历史（跑 150 步、跑 40 步再 reset 其他场景、新建后直接 `reset_scene`）下 120 步随机动作轨迹：图像、状态、奖励、终止标志全部 **0.0 逐位一致**（`flag_mismatch: 0`）。
  2. 独立复现了 `make_fresh_seeded_env` 与 `reset_scene` 的差异：首帧差 `(0.0, 0.0)`，但从 `step 0` 起出现 `img_diff = 92.0`（522 像素）、`state_diff = 9.64e-4`，而物理状态 `qpos`、`qvel` 以及 `step 0` 后调用 `_get_observations(force_update=True)` 得到的图像与状态差均为 **`0.0`**。
  3. **查实精确根因（事实）**：`RobosuiteGymWrapper.__init__` 在 `_setup_spaces()`（`dexmg_env.py:197`）已调用一次 `self.env.reset()`，其内部调了一次 `_get_observations(force_update=True)`，使所有 `Observable._time_since_last_sample` 递增了一个物理子步 `0.002 s`（`observables.py:226`）。随后 `make_fresh_seeded_env` 又调用 `env.current_obs()`（`envs.py:120`），再次调用 `_get_observations(force_update=True)`，把 `_time_since_last_sample` 多加了一次 `0.002 s`（变成 `0.004 s` 而非 `0.002 s`）。此后每一步 `step()` 包含 25 个 `0.002 s` 物理子步（0.05 s 控制周期）：`reset_scene` 在第 25 个子步（步末）采样，返回与步末 `qpos` 一致的观测；而 `make_fresh_seeded_env` 提前 1 个子步在第 24 个子步采样，此后每步都返回**滞后 1 个物理子步（2 ms）**的观测（`step 0` 后实测 `_time_since_last_sample` 为 `0.006` vs `0.004`）。
- **证据（事实）**：
  - 实测命令：`/tmp/rmpi_recheck_M2/check_r1_6_seeding.py`：
    - `reset_scene 120-step max diff A-B: (0.0, 0.0) A-C: (0.0, 0.0) flag_mismatch: 0`
    - `make_fresh_seeded_env` vs `reset_scene`：`step 0: img_diff=92.0, npix=522, state_diff=9.639e-04, qpos_diff=0.000e+00, qvel_diff=0.000e+00`；`after step 0 force_update raw img diff: 0.0`、`eef_pos diff: 0.0`；`observable robot0_eef_pos / agentview_image _time_since_last_sample: fresh=0.006 vs reuse=0.004`。
  - 源码：`rmpi_square/envs.py:119-124,145-153`、`third_party/fpo-control/manipulation_experiments/src/dexmg_env.py:197`、`third_party/fpo-control/manipulation_experiments/thirdparty/robosuite/robosuite/utils/observables.py:224-259`。
- **性质**：全部为**事实**。

#### R1-7【清理与断言】
- **意见**：**同意**（对第 1 项提出更优实现建议）。
- **理由**：
  1. `rmpi_family.py:59-62` 确为了取 `R` 而额外再调一次 `writer_basis`。比起重调 `writer_basis` 后加 `allclose` 断言，**直接用 `calibrated.action_response(batch.full, self.theta, list(block.directions), self.settings.fd).reshape(-1, len(block.directions))`** 更简洁、省掉 2 次 VJP、且从根源上保证 `R` 与 `block.directions` 严格对应（实测两者 `max_abs_diff = 7.15e-7`）。
  2. `train.py:324-331` 确有一处多余的 `cache_features` 和一处 `pass` 空循环，应删。
  3. `scripts/m2_timing_pilot.sh:30-60` 确残留了过时的并发段（与 `m2_concurrency.sh` 重复），应清理。
  4. `common.py:176` 的 `score_energy = mean(eps²)` 对高斯噪声法恒约 1.0、对 ES 恒 0.0，确实无信息量；改为 6 维逐通道 OSC 越界率 + 7 通道白化响应能量占比更有诊断价值。
- **证据（事实）**：`rmpi_square/methods/rmpi_family.py:57-64`、`rmpi_square/train.py:324-331`、`scripts/m2_timing_pilot.sh:30-60`、`rmpi_square/methods/common.py:159-183`；实测 `/tmp/rmpi_recheck_M2/check_new_findings.py`（`R from writer_basis (52.3 ms) vs action_response (47.8 ms): max_abs_diff=7.153e-07`）。
- **性质**：全部为**事实**。

#### R1-8【建议：评估检查点仅存 `mlp.6`；ES 共享前缀批量推理】
- **意见**：**同意**（作为可选优化）。
- **理由**：核实 `runs/M2/timing/rmpi/theta_step_*.safetensors` 单文件确为 52 MB（22 次 × 21 作业约 24 GB），本机磁盘充足但精简后利于迁移与归档；`runs/M2/timing/es_lowdim/metrics.jsonl` 中 `infer_s` 确为 `4.13–4.57 s/轮`（约占后训轮 18%，`rmpi` 仅 `0.27–0.31 s/轮`），优化后每作业可省约 6–7 分钟。
- **证据（事实）**：`ls -lh runs/M2/timing/rmpi/`（52M）；`runs/M2/timing/es_lowdim/metrics.jsonl`（round 3–5 `infer_s`: `4.169, 4.574, 4.127 s`）。
- **性质**：全部为**事实**。

#### R1-9【记录：起点成功率与 M1 不可直接比较】
- **意见**：**同意**。
- **理由**：核实 M1 基线 `runs/M1/eval_main/summary.json` 为 `88/200 = 44.0%`（Wilson `[37.3%, 50.9%]`，无固定场景种子且有先完成偏差），M2 三个计时试跑的起点评估 `runs/M2/timing/*/eval.jsonl` 均为 `94/200 = 47.0%`（Wilson `[40.2%, 53.9%]`，固定种子 `10_000_000..10_000_199`，同步轮次），差 3 个百分点属正常采样波动且均在 15%–75% 门槛内。
- **证据（事实）**：`runs/M1/eval_main/summary.json:5-11`、`runs/M2/timing/{rmpi,es_lowdim,fullchain_pg}/eval.jsonl`。
- **性质**：全部为**事实**。

---

### 1.2 审查 §2 的各项“一致”判断

#### 1. 方法 4（`rmpi_iso`）、5（`rmpi_shared`）、7（`rmpi`）与参考实现
- **意见**：**同意**（算法公式逐式一致；但 `rmpi_family.py:101-108` 异常处理有隐患，见新发现 N2）。
- **理由**：
  - 方法 7 `rmpi` 直接调 `policy_update.prepare_block` 与 `Block.finish`，其度量 `RᵀR/len(R) + 0.01 I`、`match_covariance(R, 32, floor=0.25, ridge=0.01)`、`inverse_root=law.inverse`、`action_rms_cap=σ√(2κ/D)` 与 `online_probe.py` 的 `replay_matched_rmpi`（`cap=True`）逐式一致。
  - 方法 4 `rmpi_iso` 仅将 `law` 替换为 `Law(I, I, 1.0)`、保留 `block.metric`（`H0`），调用 `Block.finish` 时传 `inverse_root=I`、`replay_gram=H0`，与 `online_probe.py` 的 `replay_rmpi`（`inverse_root=None`）数学等价。
  - 方法 5 `rmpi_shared` 的 `shared_time_law`（`common.py:38-45`）和 `replace_law_trace`（`common.py:48-55`）与 `rotation_control.py:16-47` 的 `control("shared")` 和 `replace_law` 逐式一致，且 `test_shared_covariance` 验证了 `tr(C)=112`、`root@inv=I` 以及时间在前通道在后的展平顺序。
- **证据（事实）**：`rmpi_square/methods/rmpi_family.py:44-113`、`rmpi_square/methods/common.py:38-55`、`Docs/response_matched_policy_improvement/{policy_update.py,checks/online_probe.py,checks/rotation_control.py}`。
- **性质**：**事实**。

#### 2. 方法 2（`fullchain_pg`）与 `online_probe.py` 的 `score` 分支
- **意见**：**部分同意**（实现与派发 3.7 一致，但**反对审查 §2 第 53 行的数学表述**）。
- **理由**：
  - 代码实现 `fullchain_pg.py:20-22,54-66` 构造 `Y_t = w_t · A_t · ε_t / (σ · n_episodes)`，取 `g = vjp(tape.full, θ, Y)`、归一化后以 `inverse_root=None, replay_gram=None` 调 `calibrate`，严格符合派发 3.7，并有 fp64 自动求导单测 `test_gradient_matches_autodiff` 验证（相对误差 ≤ 1e-5）。它是 `online_probe.py:105-114`（单决策 contextual bandit，`w_t ≡ 1`）向多决策折扣 MDP 的正确推广。
  - **反驳审查表述**：`M2_review_r1.md:53` 称“归一化后，多出的 `w` 与 `1/n` 只改长度，不改方向”。其中 `1/n` 是全局标量，归一化后确实消去；但 `w_t = γ^{T_t}` **随决策步变化**（从 `w_0 = 1.0` 衰减到 `w_{24} = 0.995^{384} ≈ 0.146`），对不同决策的得分项加不同权重会**改变合向量 `g` 的方向**，并非“只改长度”。实现是对的，但审查给出的等价理由不准确。
  - 另注：`fullchain_pg.py:55-66` 未将配置中的 `halvings` 和 `fd` 传给 `calibrate`（见新发现 N6）。
- **证据（事实）**：`tasks/M2_review_r1.md:53`、`rmpi_square/methods/fullchain_pg.py:20-22,55-66`、`Docs/response_matched_policy_improvement/checks/online_probe.py:104-114`、`tasks/M2_dispatch.md:177-182`。
- **性质**：**事实**。

#### 3. 方法 6（`es_lowdim`）与 `equal_motion.es_trial` 及派发 3.7
- **意见**：**同意**（核心数学公式与更新规则一致；但存在显存与诊断实现缺陷，见新发现 N1、N6）。
- **理由**：
  - 核对 `es_lowdim.py:45-53`：`chol = cholesky(H0)`，`U = solve_triangular(chol, P, upper=False).T`（即 `P_cols L^{-T}`），`whitened = solve_triangular(chol, R.T, upper=False).T`（即 `R L^{-T}`），`σ_ES = σ / sqrt(mean_rows ||R L^{-T}||²)`，与 `equal_motion.py:110-113` 逐式一致。
  - 核对 `es_lowdim.py:57-62,81-97,104-124`：回合内固定 `z_e`、不加动作噪声、`g_e = (G_{e,0} - V(o_{e,0}, 0)) z_e / σ_ES`、`V' = Σ||g_e - g||²/(n(n-1))`、`Δx = σ_ES g √(2κ/(||g||²+V'))`、`Δθ = U Δx`、按参数 RMS 与新观测线性化动作 RMS 上限确定初始缩放并最多减半 3 次、不做 `actual ≥ 0.5 pred` 检查、回报全同或 `g=0` 跳过，全部与派发 3.7 一致。
- **证据（事实）**：`rmpi_square/methods/es_lowdim.py:45-124`、`Docs/response_matched_policy_improvement/checks/equal_motion.py:106-123`、`tasks/M2_dispatch.md:168-176`。
- **性质**：**事实**。

#### 4. 回报、权重与 TD 目标口径（派发 3.5）
- **意见**：**同意**（除 R1-1 外一致）。
- **理由**：
  - 块内折扣奖励 `discounted_chunk_reward`、演员回报 `returns_and_weights`（成功与超时均不 bootstrap）、权重 `w_t = γ^{T_t}`、中途成功保留完整 16 步 `base`/`eps`、`advantage = G_t - V(o_t, T_t/400)` 均核对一致。
  - `envs.py:137-138` 与 `rollout.py:165-172` 中，若第 400 步恰好成功，`success=True, timeout=False`（TD 不 bootstrap）；若第 400 步超时未成功，`success=False, timeout=True`（TD bootstrap，且 `next_obs` 为无 autoreset 下的真实第 400 步末态观测）。
  - 核对了训练顺序（`train.py:315-338`）：`train_models` 与 `begin_round` 严格只使用 `round_idx` 之前的旧数据，`end_round` 才将本轮新数据入库，评论家和 `V` 在本轮内冻结，**未混入本轮新数据**。
- **证据（事实）**：`rmpi_square/data.py:48-93`、`rmpi_square/envs.py:133-139`、`rmpi_square/rollout.py:159-195`、`rmpi_square/train.py:314-338`。
- **性质**：**事实**。

#### 5. 公共随机数（CRN）
- **意见**：**同意**。
- **理由**：
  - `crn.py:17-36` 使用 `np.random.SeedSequence([train_seed, round_idx, env_idx, stream])`（`stream = 1, 2, 3`）分别派生场景种子、`eps_bank[25, 16, 7]` 和 `z_bank[2]`，完全独立于方法、决策顺序及回合提前终止，且显式避开评估种子段 `[10_000_000, 10_010_000)`。
  - 核对了多波场景（`n_episodes > num_envs`）：`rollout.py:81-100` 使用全局环境序号 `env_indices = wave * num_envs + i`，对 `scene_seeds`、`banks`、`z_list`、`es_params` 与 `episode_id` 索引一致。
  - 实测 `reset_scene` 在不同历史下 120 步逐位一致（见 R1-6）。
  - 核对 `runs/M2/timing/{rmpi,es_lowdim,fullchain_pg}/metrics.jsonl`：三方法在 3 轮暖启动中的 `env_steps`（9044, 19205, 29456）和 `successes`（17, 12, 11）完全相同，验证了同起点同暖启动。
- **证据（事实）**：`rmpi_square/crn.py:1-44`、`rmpi_square/rollout.py:81-101`、`runs/M2/timing/*/metrics.jsonl`。
- **性质**：**事实**。

#### 6. 其他验收项（B1–B4、B6 与参考自检）
- **意见**：**同意**（独立复跑参考实现自检 32/32 通过、2.54 s；`test_m2_core.py` 7/7 通过、0.64 s；`sha256sum -c env/ema_export.sha256` OK；`git diff 9e7c0d4` 确认仅改了 `rmpi_square/fpo_policy.py` 与 `tests/test_m1_adapter.py`）。唯一小瑕疵是交付记录中的 `timing` 与 `test_m1_adapter` 跑在 `train.py`/`data.py` 末次编辑之前（见新发现 N7）。
- **性质**：**事实**。

---

## 2. 新发现

### N1：`ESLowDim.end_round`（及 `make_local_and_full`）未关闭梯度，导致 `es_lowdim` GPU 显存峰值翻倍
- **描述**：
  - `FPOSquareAdapter` 初始化时仅调用了 `.eval()`，未对冻结模型参数设 `requires_grad_(False)`（实测 `adapter.model` 全部 27/27 个参数 `requires_grad=True`）。
  - `calibrate` 和 `Block.finish` 均有 `@torch.no_grad()`，但 `ESLowDim.end_round`（`es_lowdim.py:69-123`）**没有 `@torch.no_grad()`**。因此 `base = full(self.theta)` 和回溯循环中的 `shift = full(candidate) - base` 均在 GPU 上保留完整的 10 步 Euler 反向计算图（覆盖本轮约 600 个决策）。
  - 这导致在 `runs/M2/timing/` 仅跑 5 轮时，`es_lowdim` 的 `gpu_mem_peak_mb` 已飙升至 **1,627.1 MB**，超过 `rmpi`（775.3 MB）的两倍。若 M3 调大 `n_episodes`（例如 60/90），该无用计算图显存会线性放大，在 2 作业/卡并发下（仅有 3–5 GiB 裕量）极易引发 `es_lowdim` 独有的 OOM。
  - 同理，`common.py:87-104` 的 `make_local_and_full` 未包 `torch.no_grad()`，使 `base = full(theta)` 带有活跃 `grad_fn`。
- **证据（事实）**：
  - 源码：`rmpi_square/methods/es_lowdim.py:69,98-115`、`rmpi_square/methods/common.py:87-104`。
  - 原始日志：`runs/M2/timing/es_lowdim/metrics.jsonl`（round 3–5 `gpu_mem_peak_mb`: `1167.7, 1627.1, 1627.1 MB`）对比 `runs/M2/timing/rmpi/metrics.jsonl`（`555.5, 695.3, 775.3 MB`）。
  - 实测命令：`/tmp/rmpi_recheck_M2/check_new_findings.py`（600 决策、20 组 × 30，单次 `full(theta)` + `full(cand)-base`）：
    - 无 `no_grad`：`base.grad_fn=True`，峰值 **`822.7 MB`**；
    - 有 `no_grad`：`base.grad_fn=False`，峰值 **`91.3 MB`**（降为 1/9，净省 **731 MB**）；
    - `make_local_and_full`：`base.grad_fn is not None: True`。
- **严重程度**：**应在本轮修改**（直接关系到 R1-2 验收与 M4 并发显存安全）。
- **建议处理方式**：在 `ESLowDim.end_round`（以及 `make_local_and_full` 计算 `prefix`/`base` 处）使用 `torch.no_grad()`（`response` 内部自带 `no_grad` 且仅对 `theta` 做前向 JVP）。

### N2：`rmpi_family.py:101-108` 宽泛捕获全部 `ValueError` 并静默跳过更新
- **描述**：
  - `RMPIFamily.end_round` 对 `self.block.finish(tape)` 用 `except ValueError as exc:` 捕获了**所有** `ValueError`，统一记作 `reason=f"replay failed: {exc}"` 后静默返回原 `theta` 且进程退出码为 0。
  - `Block.finish` 和 `calibrate` 会对形状/dtype/设备不匹配、负权重、非法超参等代码 bug 抛出 `ValueError`（`policy_update.py:59-66`、`calibrated.py:85-95`）；宽泛捕获会把真实 bug 伪装成“某轮跳过”，使 100 万步实验在静默失效状态下跑完。
  - 即使确实发生重放检查失败，静默吞掉继续训练也会破坏实验有效性（派发 §7 要求报告实测误差，不得放宽或隐瞒）。此外 `except` 块内的 `replayed = tape.full(self.theta)` 也缺少 `torch.no_grad()`。
- **证据（事实）**：`rmpi_square/methods/rmpi_family.py:101-108`、`Docs/response_matched_policy_improvement/policy_update.py:58-66`。
- **严重程度**：**应在本轮修改**。
- **建议处理方式**：移除静默吞错；若需在重放不匹配时打印最大绝对误差，仅在 `"could not replay"` 匹配时（在 `torch.no_grad()` 下）计算 `err` 并记录/抛出带误差信息的异常，令训练快速失败而非静默继续。

### N3：`envs.py:236-240` `render_device_id()` 忽略 `MUJOCO_EGL_DEVICE_ID` 且在 GPU UUID 下崩溃
- **描述**：
  - `render_device_id()` 只读取 `CUDA_VISIBLE_DEVICES` 的第一个逗号项并转 `int`，完全忽略 `MUJOCO_EGL_DEVICE_ID`；而 `RobosuiteGymWrapper.__init__`（`dexmg_env.py:165`）会用传入的 `render_gpu_device_id` **覆盖** `os.environ["MUJOCO_EGL_DEVICE_ID"]`。
  - 换服务器后，如果出现以下任一常见情况就会出错：(a) `CUDA_VISIBLE_DEVICES=0,1` 且希望指定 `MUJOCO_EGL_DEVICE_ID=1`（会被静默覆盖回 `0`）；(b) SLURM/容器环境将 `CUDA_VISIBLE_DEVICES` 设为 GPU UUID（如 `GPU-xxxx`），`int(...)` 直接抛 `ValueError` 崩溃；(c) 服务器上 EGL 设备编号与 CUDA 编号不一致。
- **证据（事实）**：`rmpi_square/envs.py:236-240`、`rmpi_square/train.py:178`、`third_party/fpo-control/manipulation_experiments/src/dexmg_env.py:165`。
- **严重程度**：**应在本轮修改**（影响换服务器可迁移性）。
- **建议处理方式**：优先读取 `os.environ.get("MUJOCO_EGL_DEVICE_ID")`，未设置时再回退解析 `CUDA_VISIBLE_DEVICES`（若非整数则回退 `0` 并提示），避免静默覆盖用户显式指定的 EGL 设备。

### N4：`train.py:156` 在 CUDA 初始化失败时静默回退 CPU
- **描述**：
  - `train.py:156` 写的是 `device = "cuda" if torch.cuda.is_available() else "cpu"`。当 GPU 显存紧张、驱动异常或新服务器环境变量配错导致 CUDA 不可用时，程序不会报错退出，而是静默落到 CPU 极慢运行。
  - 这在本次并发测试中已经真实发生过（`conc_6_overlap_job5.log:7-8`：`Device 'cuda' is not available. Switching to 'cpu'.`）。M4 用 tmux 无人值守跑 100 万步时，静默回退 CPU 会无声浪费数十小时。
- **证据（事实）**：`rmpi_square/train.py:156`、`runs/M2/logs/conc_6_overlap_job5.log:7-8`、`tasks/M2_delivery_r1.md:178`。
- **严重程度**：**应在本轮修改**。
- **建议处理方式**：默认要求 CUDA（`if not torch.cuda.is_available(): raise RuntimeError(...)`），仅当显式传入 `--device cpu`（供纯 CPU 调试/单测）时才允许用 CPU。

### N5：`Block.finish` 重放检查对批大小敏感——R1-2/R1-3 改动不得破坏 `make_full_map` 的按组重放
- **描述**：
  - 实测 ViT + Euler 在不同批大小下存在 fp32 舍入差异：`bs=30` vs `bs=64` 的 `max_abs = 1.311e-6`（已逼近 `Block.finish` 的 `atol = 2e-6`），`bs=30` vs `bs=1` 达 **`7.749e-6 > 2e-6`**。
  - 当前 `make_full_map`（`common.py:58-84`）按采集时的 `replay_group` 分组重算 `adapter.encode` 与 `adapter.sample`，保持了与 `rollout.py:108` 完全一致的批大小与样本顺序，因此重放检查能够稳定通过。
  - **风险提示**：在按 R1-2 / R1-3 重构特征缓存时，如果为了“省一次 ViT”而把 `make_full_map` 改为直接读取 `ReplayBuffer.cache_features`（以 `batch_size=64` 混合 `obs`/`next_obs` 编码）缓存的特征，在 100 轮正式训练中极有可能因批大小差异偶尔超过 `atol=2e-6` 导致 `Block.finish` 重放失败。
- **证据（事实）**：
  - 实测命令：`/tmp/rmpi_recheck_M2/check_new_findings.py`（`Batch-size sensitivity (ViT+Euler): bs30 vs bs64 max_abs=1.311e-06, bs30 vs bs1 max_abs=7.749e-06`）。
  - 源码：`rmpi_square/methods/common.py:58-84`、`rmpi_square/data.py:140-163`、`Docs/response_matched_policy_improvement/policy_update.py:65`。
- **严重程度**：**应在本轮修改（作为 R1-2/R1-3 的明确约束）**。
- **建议处理方式**：在发给 Cursor 的修改要求中写明：`make_full_map` 必须继续保证与采集时同批大小/同输入（要么保持按 `replay_group` 编码，要么在 `rollout.py` 采集编码时直接顺带缓存 `obs` 特征供两者共用，后者既省编码又保证逐位一致）。

### N6：`es_lowdim` 诊断字段失真，以及多处配置项未透传或未生效
- **描述**：
  1. **`es_lowdim` 的 `trace_ratio` 失真**：`ESLowDim` 继承 `RMPIFamily` 且设 `law_mode = "matched"`（`es_lowdim.py:28`），`super().begin_round` 将 `self.last_info["trace_ratio"]` 写为 `matched` 协方差的值（如 `0.094`），随后 `es_lowdim.py:65` 把 `self.law` 换成 `isotropic_law` 却未更新 `self.last_info["trace_ratio"]`。结果 `runs/M2/timing/es_lowdim/metrics.jsonl` 记录了无意义的 `trace_ratio ≈ 0.094`。
  2. **`es_lowdim` 的 `gripper_sign_flip_rate` 恒为 0.0**：`rollout.py:126-131` 中 ES 的 `request = base`（已是扰动参数 `θ_e` 的动作），因此 `env_actions == clean_env_actions`，导致 `action_diagnostics`（`common.py:174`）算出的 `gripper_sign_flip_rate` 在所有训练轮恒为 `0.0`（而非与未扰动 `θ` 的动作比较）。
  3. **配置参数未透传/未读取**：
     - `fullchain_pg.py:55-66` 调 `calibrate` 时未传 `halvings` 和 `fd`（若 M3 调整配置不会生效）；
     - `es_lowdim.py:104` 调 `response(full, self.theta, unit)` 未传 `fd`；
     - `critics.py:87` `replay.elapsed_frac()` 未传 `cfg["horizon_steps"]`（硬编码默认 400）；
     - `configs/m2_square.yaml:9` 中的 `max_directions: 2` 在全部代码中未被读取（`writer_basis` 固定 2 个探针）。
- **证据（事实）**：`rmpi_square/methods/es_lowdim.py:28,40,65-67,104`、`rmpi_square/rollout.py:126-131`、`rmpi_square/methods/fullchain_pg.py:55-66`、`rmpi_square/critics.py:87`、`runs/M2/timing/es_lowdim/metrics.jsonl`。
- **严重程度**：**应在本轮修改**（小改，避免 M3/M4 日志分析误读或调参不生效）。
- **建议处理方式**：ES 中将 `trace_ratio` 设为 `None` 或 `1.0`（与实际探索律一致），并对 ES 的 `gripper_sign_flip_rate` 明确标为 `None`/不适用或基于未扰动 `θ` 计算；透传 `fd`、`halvings`（`fullchain_pg`）与 `horizon_steps`（`train_value`）；对 `max_directions` 断言为 2 或注明由参考实现固定。

### N7：计时漏计 `cache_features`、部分交付日志早于代码末次编辑、以及换服务器脚本/文档细节
- **描述**：
  1. **漏计阶段时间**：`train.py:333` 对新回合做 `replay.cache_features`（实测 630 决策约 `0.209 s/轮`，103 轮约 `21 s`）位于所有分项计时器之外；加上启动与存盘开销，导致 `timing_rmpi` 分项之和为 `278.3 s` 而墙钟为 `291 s`（差 `12.7 s`）。（注：若按 N5 建议在采集推理时顺带缓存 `obs` 特征，还可免去重复编码 `obs`。）
  2. **日志版本不一致**：文件时间戳显示 `runs/M2/timing/`（23:17–23:32）与 `runs/M2/logs/test_m1_adapter.log`（22:59）运行于 `rmpi_square/data.py`（23:42）与 `rmpi_square/train.py`（00:00:56）末次编辑之前，致使 `runs/M2/timing/*/metrics.jsonl` 的 warmup 行缺少 `osc_overflow_rate`、`gripper_sign_flip_rate`、`score_energy` 等字段（而 `00:22–00:28` 跑的 `smoke` 含有这些字段）。下一轮改完后重跑即可统一。
  3. **换服务器可迁移性细节**：`scripts/m2_{smoke,timing_pilot,concurrency}.sh` 硬编码 `PY="$HOME/anaconda3/envs/RMPI/bin/python"`，换机若用 miniconda/mambaforge 需改脚本；另外 `env/INSTALL.md`（M2 期间受保护，Cursor 无权改）尚未记录 `scripts/m2_export_ema.py` 与 `env/ema_export.sha256` 校验步骤，换机部署时容易漏掉。
- **证据（事实）**：`stat` 时间戳检查、`runs/M2/timing/rmpi/metrics.jsonl` vs `runs/M2/smoke/rmpi/metrics.jsonl`、`/tmp/rmpi_recheck_M2/check_r1_2_3_mem_speed.py`（`cache_features for 630 decisions: 0.209s`）、`scripts/m2_*.sh`、`env/INSTALL.md`。
- **严重程度**：**建议**（计时与脚本可在 R1-4/R1-7 顺手修；`env/INSTALL.md` 待 Claude 验收提交时补充）。
- **建议处理方式**：把 `cache_features` 计入 `train_s` 或单独记为 `cache_s`；shell 脚本改用 `PY="${PYTHON:-$HOME/anaconda3/envs/RMPI/bin/python}"`；M2 验收后由 Claude 更新 `env/INSTALL.md` 第 6/8 节补充 EMA 导出与哈希校验。

---

## 3. 总结

1. **对结论“框架主体正确，R1-1、R1-2 阻塞，R1-3、R1-4 影响 M4 估算，其余为小修”的意见**：
   - **基本同意主体判断，但有两点重要补充与修正**：
     - **R1-1、R1-2 确为硬阻塞**，且经实测 R1-2 比首轮审查估算更严重（63k 决策时因 `critics.py:125` 全批拼接 `next_feats` 与 `next_u`，PyTorch 显存峰值达 8.11 GiB reserved；配合 2 作业起步已占 18.7–20.6 GiB，未到半程即会 OOM）。
     - **新发现 N1–N4 不属于可忽略的小修**：N1（`es_lowdim` 缺 `no_grad()` 导致 1.63 GB 峰值，随 `n` 线性增长）直接威胁并发显存安全；N2（宽泛捕获 `ValueError`）会静默吞掉代码 bug 或重放失败；N3（忽略 `MUJOCO_EGL_DEVICE_ID` / GPU UUID 崩溃）与 N4（CUDA 失败静默落 CPU）直接影响换机与 M4 无人值守训练的可靠性。
     - 审查 §2 中关于 `fullchain_pg` 的论断“多出的 `w` 与 `1/n` 只改长度，不改方向”对 `w` 不成立（`w_t = γ^{T_t}` 会改方向，不过代码实现本身符合派发 3.7）。

2. **对 §4 修改清单是否足够的意见**：
   - **不够**。除保留 R1-1 至 R1-7 外，建议在发给 Cursor 的修改清单中补充以下条目：
     - **补入 N1**：给 `ESLowDim.end_round`（及 `make_local_and_full`）加上 `torch.no_grad()`，并在 R1-2 显存验收中覆盖 `es_lowdim`。
     - **补入 N2**：收窄 `rmpi_family.py:101-108` 的 `except ValueError`，禁止静默吞错继续训练。
     - **补入 N3、N4**：修复 `render_device_id()` 优先尊重 `MUJOCO_EGL_DEVICE_ID` 并兼容非整数 `CUDA_VISIBLE_DEVICES`；移除 `train.py:156` 的静默 CPU 回退。
     - **补入 N5 约束**：明确要求 R1-2/R1-3 不得破坏 `make_full_map` 与采集时的批大小一致性（避免触发 `Block.finish` `atol=2e-6` 失败）；R1-3 明确需增大 `adapter.sample` 批大小（如 `bs=1024`）才能真正降到 ~1 s/轮。
     - **补入 R1-5 约束与 N6**：R1-5 去重最终评估时不得破坏 `frozen` 在步数 0 的两次评估；修正 `es_lowdim` 的 `trace_ratio`/`gripper_sign_flip_rate` 诊断，并透传 `fd`、`halvings`、`horizon_steps`。
     - **补入 R1-4 细节**：并发重测时评估段须单独实测或按仿真慢化系数（~1.50×）估算，避免低估 M4 墙钟。
