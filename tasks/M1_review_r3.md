# M1 验收 r3

> 审查人：Claude。日期：2026-12-20。
> 对象：按 `tasks/M1_review_r2.md` 第 4 节（已经用户审批）所做的修改，即 `tasks/M1_delivery_r2.md`。
> 验收只读，验证命令的输出写在 `/tmp/rmpi_accept_M1/`。按 WORKFLOW，验收不再送复核。

## 1. 改动范围

- 派发前后哈希对比显示，只有 `env/INSTALL.md`（修改）、`env/robosuite_textures.sha256`（新建）、`tasks/M1_delivery_r2.md`（新建）三个文件有变化，与获准范围一致。
- `third_party/`、`checkpoints/` 的文件清单（路径、大小、mtime）没有变化。
- 受保护文件相对 `c784d2f` 的改动只有 `Docs/PLAN.md` 的两行，那是 Claude 记录用户决定时写入的。

## 2. 与审批清单逐条核对

| 审批项 | 核对 | 结果 |
|---|---|---|
| 纹理补丁可执行，新增哈希清单并加 `sha256sum -c` | `INSTALL.md` 第 0 节；清单共 30 行 | 符合 |
| clone 后 checkout 到锁定的 commit | fpo-control `8f460e4…`、dexmimicgen `940e8a1…`，与 `env/third_party.lock` 一致 | 符合 |
| 5 个包钉死版本 | `matplotlib==3.11.2`、`seaborn==0.13.2`、`tyro==1.0.17`、`gdown==5.2.0`、`imageio-ffmpeg==0.6.0`，与 `requirements-lock.txt` 一致 | 符合 |
| 检查点校验命令 | `INSTALL.md` 第 6 节 | 符合 |
| 去掉绝对路径 | 一律改为 `REPO=$(pwd)` | 符合 |
| delivery r2 更正事实清单 | EMA（27/27 不同）、夹爪 `np.sign`、图像 MEAN_STD 预处理链、`PatchEmbed2`、`vit.py:152`、三处行号。抽查 `config.json:4-8`、`flow_model.py:259`、`vit.py:46,84,152`，均正确 | 符合 |
| A2 补注 | 写明 FPO 主报告是逐环境均值，合并口径偏高约 1.4 个百分点 | 符合 |
| A4 补注 | 写明稳态约 270 env-steps/s、`data_collection_steps` 被误读、漏计定期评估，并注明原估算不能用于 M4 排期 | 符合 |

## 3. 验证命令（Claude 实测）

| 命令 | 输出 |
|---|---|
| 在 `/tmp/rmpi_accept_M1/` 从 GitHub 浅拉取 robosuite `75a4c9f4d242c1b7fe7c7fc247b564ec5d8550a2`，用 `env/robosuite_textures.sha256`（路径改写到该目录）执行 `sha256sum -c` | HEAD 为 `75a4c9f4…`，共 30 个 PNG，30/30 OK |
| `sha256sum -c env/robosuite_textures.sha256`（正在使用的 third_party） | 全部 OK |
| `( cd checkpoints/fpo && sha256sum -c ../../env/checkpoints.sha256 )` | 19/19 OK |

## 4. 结论

**M1 验收通过。** 原协议起点成功率为 44.0%，Wilson 95% 区间 [37.30%, 50.93%]，在门槛内。适配器与原生采样逐位一致，fp32 导数精度足够，环境可以按 `env/INSTALL.md` 复现。

可以提交 M1。是否进入 M2 由用户批准。移交给 M2 的事项见 `tasks/M1_review_r2.md` 第 5 节；用户已决定的事项见 `Docs/PLAN.md` 决策表，包括夹爪统一加噪和超时截断的处理。
