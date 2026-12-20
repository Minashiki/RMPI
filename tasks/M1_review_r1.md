# M1 首轮审查 r1

> 审查人：Claude。日期：2026-12-20。
> 审查对象：`tasks/M1_delivery_r1.md`，以及相对基线提交 `c784d2f` 的全部改动。
> 审查期间只读。复跑测试和一次性脚本的输出都写在 `/tmp/rmpi_review_M1/`，没有覆盖 `runs/M1/` 中的任何产物。

## 0. 结论

- **起点门槛通过**：原协议成功率 88/200 = 44.0%，Wilson 95% 区间 [37.30%, 50.93%]。即使按 R1-2 扣除约 1.1–1.4 个百分点的统计偏差，也在 15%–75% 内。
- **A1–A6 全部复核通过。** 所有一致性数值在我复跑后逐位复现。
- **需要 Cursor 修改的只有一项（R1-1）**，涉及换服务器后的可复现性。其余各条是更正、补充实测或移交 M2 的要求，不需要改 M1 的代码。

## 1. 防越界核对（事实）

| 项目 | 结果 |
|---|---|
| 受保护文件 `Docs/**`、`.gitignore`、`tasks/M1_dispatch.md` | `git diff c784d2f` 为空，未改动 |
| 新增的已跟踪文件 | 仅 `env/`、`rmpi_square/`、`scripts/m1_*.py`、`tests/`、`tasks/M1_delivery_r1.md`，均在允许范围内 |
| `third_party/fpo-control` | Python 源码未改。`git status --ignored` 只列出 `thirdparty/dexmimicgen/` 和 `robosuite/models/assets/textures/`（30 个 PNG） |
| conda 环境 | 列表与派发前相同，没有新建环境 |
| git 提交 | Cursor 没有提交 |

## 2. 逐项复核

| 编号 | 复核方式 | 结论 |
|---|---|---|
| A1 | 复跑测试时 import 全部成功；四个锁定文件存在 | 通过 |
| A2 | 读 `runs/M1/eval_main/summary.json`：200 回合，88 次成功，失败回合长度全为 400，成功回合平均 259.3 步。按公式手算 Wilson 区间为 [0.37298, 0.50928] | 通过 |
| A3 | 把测试复制到 `/tmp` 并只改结果路径后复跑：6 项全过，用时 256.9 s。零更新误差 0.0，闭环误差 0.0，fp32 FD 最差 2.537e-3，fp64 9.85e-11，伴随误差 7.56e-14，与 delivery 逐位一致 | 通过 |
| A4 | 数值与日志一致，但用于 M4 估算时口径需要统一，见 R1-7 | 通过，附说明 |
| A5 | 抽查了网格方向、`zero_sampling`、最大步数 400、成功即终止、动作 7 维 OSC_POSE、MEAN_STD 归一化，均与源码一致。EMA 一条需要更正，见 R1-4 | 通过，附更正 |
| A6 | 复跑退出码 0。阈值没有放宽，fp32 未达标时转用 fp64 判定，符合 spec 3.6 第 3、5 条 | 通过 |

适配器 `rmpi_square/fpo_policy.py` 与 `src/flow_model.py:predict_action_chunk` 逐项对照：时间网格 `linspace(1,0,K+1)`、负步长、`mlp_output_scale`、可选的 `transported_clip_value`、`u`/`x0` 两种参数化、`actor_scale`、全零初值。结论一致。

## 3. 发现

### R1-1【需修改】纹理补丁不可复现

- **事实**：`env/INSTALL.md` 第 0 节只写了“从官方 robosuite `75a4c9f4…` 拷回 30 个 PNG”，没有给出可执行的命令，也没有记录这些文件的哈希。不补这 30 个 PNG，Square 打不开 `light-gray-floor-tile.png`（delivery 第 1 节）。
- **影响**：WORKFLOW §5“可迁移”条款要求被忽略的大文件能按入库记录重新获取。换服务器后照着 `INSTALL.md` 安装会在这一步卡住。纹理还会直接影响策略看到的像素。
- **要求**：在 `INSTALL.md` 中写出可直接执行的命令（获取该 commit 的 robosuite，复制 `robosuite/models/assets/textures/*.png` 到 vendored 路径）。另建 `env/robosuite_textures.sha256`，记录 30 个 PNG 的 sha256，并在命令末尾加 `sha256sum -c` 校验。按新命令在临时目录实际执行一遍，确认校验通过。不得改动已在使用的 `third_party` 文件。

### R1-2【记录，移交 M2】并行评估“取最先完成的 N 回合”带来偏差

- **事实**：`scripts/m1_eval_baseline.py` 与 FPO 原入口 `eval_checkpoint.py:193-253` 一样，30 个环境连续运行，取最先完成的 200 个回合。成功回合提前终止（平均 259 步），失败回合固定为 400 步，所以截止时还在进行的回合更可能是失败。
- **实测**：以本次评估的成功回合长度分布做模拟（30 环境、每个配置重复 4000 次）。真实成功率为 0.40、0.42、0.44 时，该取法的期望读数分别为 0.414、0.434、0.454，偏高约 1.1–1.4 个百分点。
- **判断**：Cursor 如实复现了原协议，M1 不需要重跑。偏差远小于区间宽度，不改变门槛结论。
- **M2 要求**：训练期评估改为固定场景列表。每个评估场景由预先固定的环境种子决定，每个场景都跑到结束，所有方法使用同一列表，以便配对比较。

### R1-3【记录，移交 M2】FPO 包装器不能播种

- **事实**：`src/dexmg_env.py:279-283` 的 `seed()` 是空操作，`eval_checkpoint.py` 默认 `seed=None`。测试是靠给 `robosuite.make` 传 `seed` 才得到可重复闭环的（原生重复两次差 0.0）。
- **M2 要求**：在本项目代码中提供可播种的环境构造，不改第三方源码。用测试证明并行环境下同种子可重复。R1-2 的固定场景列表依赖这一点。

### R1-4【更正事实】`model.safetensors` 不含 EMA 权重

- **实测**：用 `/tmp/rmpi_review_M1/ema_vs_safetensors.py` 比较 `optimizer.pt` 中的 `ema_state_dict.shadow_params`（27 个张量，decay 0.9999，optimization_step 110001）与 `policy/model.safetensors` 中的 27 个 `model.*` 张量。按形状逐一取最接近的张量比较，27 个全部不同，最大绝对差 0.338。可训练层 `mlp.6.weight` 的差为 0.047，`mlp.6.bias` 为 0.0019。
- **结论**：Drive README 中“includes EMA weights”的说法与实测不符。FPO 微调协议 `--load-ema True` 使用的 EMA 权重只能从 `optimizer.pt` 读取。Cursor 用 `weights_only=True` 读取的做法正确，也是必要的。
- **要求**：delivery r2 的事实清单中“视觉编码器 / EMA”一条，改为引用上述实测结论。
- **M2 建议**：一次性把 EMA 权重导出为 safetensors，sha256 入库，后续代码只读该文件，不再触碰 pickle。

### R1-5【补充实测】fp32 导数精度足够，末步近似偏差大

- **实测**：`/tmp/rmpi_review_M1/jvp_fp32_vs_fp64.py`，N=32 个真实观测，3 个随机方向，fp32 与 fp64 共用 fp32 的 ViT 编码。

| 量 | fp32 相对 fp64 的误差 |
|---|---|
| 干净输出 | 2.1e-7 |
| 全链 JVP | 2.1e-7 – 2.7e-7 |
| 局部 JVP | 3.5e-7 – 3.7e-7 |
| 全链 VJP | 2.0e-7 – 2.3e-7 |

- **结论**：fp32 中心差分达不到 1e-3 是有限差分自身的误差，JVP 没有问题，delivery 第 5.5 条的解释成立。M2 可以直接用 fp32 计算导数。
- **诊断量**：三个方向上 ‖J_last p‖/‖J p‖ 为 0.178–0.240，J_last p 与 J p 的余弦为 0.62–0.65。在该检查点上，只对最后一步求导得到的动作响应不仅幅度约为全链的五分之一，方向也有明显偏差。这一点支持后续“局部响应对照”的必要性，但只是 3 个随机参数方向的诊断，不是 RMPI 实际方向上的结论。

### R1-6【建议】闭环测试可能空过

- **事实**：`tests/test_m1_adapter.py` 第 246–252 行规定，若原生路径自身不可重复，就只断言 `native_max > 1e-4`，此时适配器与原生的比较不再被检查。本次原生重复误差为 0.0，走的是严格分支，结论不受影响。
- **建议**：M2 中涉及播种的测试应在原生不可重复时直接失败，不要换成另一条断言。M1 不要求修改。

### R1-7【记录，移交 M2/M4】吞吐数字口径不一

- **事实**：三个吞吐数字分别是 1218.8 env-steps/s（2010 步窗口，仅 1.65 s）、512.5（12000 步）、270.6（200 回合评估，含回合重置）。
- **推测**：若评估中的步进速度与 12000 步测量相同，则 (267.9 − 72480/512.5)/200 ≈ 0.63 s 是每次重置的平均开销。这一点没有单独测量。
- **另外**：delivery 的 RMPI 额外计算按“每 1600 环境步更新一次”估算，这是 FPO PPO 的设置，不是 RMPI 的设计。RMPI 每轮的新轨迹数由 M2 决定。评论家训练和 SFG（每个环境步更新一次，且需对多步链求导）的开销也都没有计入。
- **M2 要求**：用真实训练循环（含重置、评论家、评估）实测一轮的用时，再据此重新估算 M4。

### R1-8【细节】加载函数改写了配置

`load_square_policy` 在 `policy.ema_model is None` 时把 `policy.config.ema_power` 改成 1.0。这不影响推理，但 M2 不应依赖 `config.ema_power` 的值。不要求修改。

## 4. 修改清单（待用户审批后发给 Cursor）

1. **R1-1**：补全 `env/INSTALL.md` 中纹理补丁的可执行命令，新增 `env/robosuite_textures.sha256`，在临时目录实际执行一遍校验。
2. **R1-4**：在 `tasks/M1_delivery_r2.md` 中更正 EMA 一条事实，引用本审查的实测数值。
3. 交付 `tasks/M1_delivery_r2.md`，列出改动和验证输出。

R1-2、R1-3、R1-4（导出 EMA）、R1-6、R1-7 写进 M2 派发说明。
