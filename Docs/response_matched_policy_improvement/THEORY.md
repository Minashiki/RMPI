# RMPI 的推导、可证结论与边界

以下是研究草案。第 1–6 节固定动作生成器的可训练参数方向和旧批次度量。第 7 节解释如何生成方向，第 8 节给出实际步长和回溯。所有保证都有条件，不蕴含机器人任务的排名。

## 1. 从动作扰动到参数空间的投影梯度

条件在本轮开始前的全部历史上。$\theta$ 是当前权重，$P\in\mathbb R^{p\times r}$ 与 $C\in\mathbb R^{D\times D}$ 已经固定，$H_0\succ0$ 是旧数据的响应 Gram 矩阵加阻尼。$C$ 与 $\theta$ 在数学上可以来自同一策略，但本次估计中对 $C$、$P$、$H_0$ 均停止求导。只考虑沿 $\theta+Pc$ 的局部变化。

令 $\mathcal H_t$ 为生成当前外加噪声前的历史，包含本次观测及原生随机种子 $\xi_t$。$R_t=\partial_\theta f_\theta(\mathcal H_t)P$ 为 $D\times r$ 矩阵。在扩展的采样空间记录外部解码前的请求 $u_t$。

$$
u_t\mid\mathcal H_t\sim\mathcal N\big(f_{\theta+Pc}(\mathcal H_t),\sigma^2 C\big).
$$

假定原生噪声分布不依赖参数，环境、奖励、终止和解码器在给定请求与历史后无额外的参数依赖。可微过程满足可交换微分与积分等通常正则条件。对使用递归记忆的策略，必须重建依赖 $\theta$ 的历史缓存。即使动作前缀相同，若未执行尾部通过后续缓存影响未来，也不能直接丢弃这条路径。

写 $S_t=C^{-1/2}R_t/\sigma$，则

$$
\nabla_c\log p_c(u_t\mid\mathcal H_t)|_{c=0}
=\frac{1}{\sigma^2}R_t^\top C^{-1}(u_t-f_\theta)
=S_t^\top\epsilon_t .
$$

条件得分均值为零。乘以全轨迹回报后，以条件期望消去当前决策之前的奖励和不依赖当前外部创新的基线，得到

$$
\nabla_c J_C(0)
=\mathbb E\sum_t\gamma^{T_t}(G_t-b_t)S_t^\top\epsilon_t.
$$

$J_C$ 是**带本轮探索**的折扣回报，$G_t$ 由整个环境步奖励序列回算，$T_t$ 是此前已经过去的原始步数。若块长 $\ell_t$，则 $G_t=\sum_{j<\ell_t}\gamma^j r_{T_t+j}+\gamma^{\ell_t}G_{t+1}$。求和后在独立轨迹之间平均。提前终止的最后一个动作块仍用当初采出的完整请求计算得分。

只要能记录潜在请求，外部确定性裁剪、控制器饱和与不可微奖励均允许。若以裁剪后的数值反推白噪声、从成功轨迹反选本轮方向、用同一批次多次调整演员并继续当作新鲜数据、漏记随机初值或给有限差分赋予精确导数含义，上式的无偏结论便没有相同依据。新轨迹上的自适应缩放与回溯同样没有无偏性声明。

## 2. 固定响应下优化什么

在系数坐标中，$\|c\|^2_{H_0}=c^\top H_0c$ 表示旧观测预测动作变化的均方加阻尼。因此相应的梯度范数是 $\|g\|^2_{H_0^{-1}}$。令

$$
x=H_0^{1/2}c,\quad T_i=R_iH_0^{-1/2},\qquad
A=\tfrac1N\sum_i T_i T_i^\top.
$$

本节 $T_i$ 表示白化后的响应，与第 1 节的环境时刻 $T_t$ 分开。对参考批等概率抽一个样本，再抽白噪声，$x$ 坐标中的得分为 $s_i=T_i^\top C^{-1/2}\epsilon_i/\sigma$。直接利用 $\mathbb E\epsilon\epsilon^\top=I$ 得

$$
\mathbb E\|s_i\|^2=\frac{\operatorname{tr}(AC^{-1})}{\sigma^2}.
$$

我们限制每轮只用一个协方差，$\operatorname{tr}C=D,\ C\succeq fI,\ 0<f\le1$。若 $A=U\mathrm{diag}(a_j)U^\top$，在该基底取 $C$ 的对角部分保留可行性。由 $(C^{-1})_{jj}\ge1/C_{jj}$ 可知去掉非对角项不会增大目标。因此存在与 $A$ 共用特征向量的最优解。

标量问题为 $\min\sum_j a_j/c_j$，满足 $\sum_j c_j=D,\ c_j\ge f$。自由坐标满足 $a_j/c_j^2=\mu$，下界坐标满足 $a_j/f^2\le\mu$。从而

$$
c_j^\star=\max(f,\alpha\sqrt{a_j}),\qquad\sum_j c_j^\star=D .
$$

若 $A=0$ 或 $f=1$，使用 $I$。无下界且满秩时这个平方根解已有先例，见 [Farokhi 与 Sandberg，推论 6，问题 4](https://arxiv.org/pdf/1808.09565#page=9)。本项目研究哪一组可训练动作响应应进入 $A$，以及如何用同一坐标做在线更新。

谱下界不起作用时，最优得分能量相对各向同性的比值为

$$
\rho=\frac{(\sum_j\sqrt{a_j})^2}{D\sum_j a_j}\le1 .
$$

各方向响应相近时几乎没有可得收益。若 $A$ 只有一个非零特征值且 $f>0$，比值是 $1/[D-(D-1)f]$。即使 $r=1$，跨观测的 $A$ 也可以满秩。不能把两个参数方向直接解释成动作空间有效秩为 2。

## 3. 从得分能量到回报估计的方差

### 3.1 固定中点基线

考虑单次决策，$Y\in[0,1]$，基线 $1/2$，独立样本数 $n$。记 $B_C=\mathbb E\|s\|^2$。用 $\operatorname{trCov}(X)=\mathbb E\|X-\mathbb EX\|^2$ 表示总方差。由 $(Y-1/2)^2\le1/4$，

$$
\operatorname{trCov}\left(\frac1n\sum_i(Y_i-1/2)s_i\right)
\le\frac{B_C}{4n}.
$$

若 $Y$ 为独立公平硬币，取等号。在固定响应分布、允许任意有界奖励的范围内，第 2 节的协方差最小化这一特定估计器的最坏总方差。二值奖励时二阶矩恒等于上式右侧乘 $n$，总方差还要扣除均值项。这个最坏情形可能没有任何可学信号。

### 3.2 留一基线及其紧上界

代码的单决策实验使用留一基线。下述计算也适用于独立同分布的完整轨迹、无折扣、只有终端奖励 $Y\in[0,1]$ 的情况，此时 $s$ 为轨迹中得分之和。用 $p=\mathbb EY,\ \mu=\mathbb E[Ys],\ M=\mathbb E[(Y-p)^2\|s\|^2]$，并令 $n\ge2$。

$$
\hat g_x=\frac1n\sum_i\left(Y_i-\frac{\sum_{j\ne i}Y_j}{n-1}\right)s_i
=\frac1{n-1}\sum_i(Y_i-\bar Y)s_i .
$$

这是回报与得分的无偏样本协方差。展开两个索引的乘积，彼此独立且只出现一次的中心化因子消失，得到

$$
\operatorname{trCov}(\hat g_x)=
\frac{M-\|\mu\|^2}{n}+
\frac{\operatorname{Var}(Y) B_C+\|\mu\|^2}{n(n-1)}.
$$

这个恒等式也可直接由 [Baselines and Score Centering in Policy Gradient Estimation 的命题 9，式 49](https://arxiv.org/html/2610.22263v1) 得到。$\operatorname{Var}(Y)\le p(1-p)$，$M\le\max(p^2,(1-p)^2)B_C$，而 $\|\mu\|^2$ 的总系数非正。因此

$$
\operatorname{trCov}(\hat g_x)\le B_C/n .
$$

**何时这个界是紧的？** 限单次决策，只指定白化响应二阶矩 $\mathbb E[TT^\top]=A$，允许稀有状态拥有任意大的有限响应。任取满足该二阶矩的 $T_0$，另抽独立 $Z\sim\mathrm{Bernoulli}(p)$，令 $T=ZT_0/\sqrt p,\ Y=Z$，二者均在外部噪声生成前决定。此时 $\mu=0$，$M=(1-p)^2B_C$。方差为

$$
\frac{B_C}{n}\left((1-p)^2+\frac{p(1-p)}{n-1}\right)
\xrightarrow[p\downarrow0]{}\frac{B_C}{n}.
$$

因此，在**仅固定二阶矩的分布类和这一留一估计器**内，平方根分配最小化最坏总方差上确界。若固定的是有限回放集每个响应，或者响应有统一上界，该紧性构造通常不再可用。这不是任意估计器的下界。若新数据与回放分布不同，还要引入下一节的偏差。

## 4. 闭环访问分布的变化

限制到第 3.2 节的终端回报场景。每条轨迹至多 $L$ 次决策，提前结束后令得分与响应为零。因为白化得分对采样前的历史条件均值为零，跨决策的交叉项在期望下消失。设

$$
A_C=\mathbb E_{\pi_C}\sum_{t=1}^L R_tH_0^{-1}R_t^\top,\qquad
B_C=\frac{\operatorname{tr}(A_CC^{-1})}{\sigma^2}.
$$

旧批次给出的 $A$ 只是预测量。若对候选分配有 $\|A_C-m A\|_*\le\delta$，其中 $m$ 是预先指定的共同参考决策数，$\|\cdot\|_*$ 是核范数，则由迹的对偶范数界，

$$
\left|B_C-\frac{m\operatorname{tr}(AC^{-1})}{\sigma^2}\right|
\le\frac{\delta}{f\sigma^2}.
$$

特别地，相对各向同性分配，$B_I-B_{C^\star}$ 至少为

$$
\frac{m\{\operatorname{tr} A-\operatorname{tr}(A C_\star^{-1})\}-\delta(1+1/f)}
{\sigma^2}.
$$

可在实验中用新轨迹记录 $\sum_t R_tH_0^{-1}R_t^\top$ 及实际得分能量，检查回放预测是否失效。$\delta$ 小是需要检验的假设。遇到高接触任务或早终止变化很大时，这个界可能没有信息。

## 5. 部署时关掉探索会怎样

令 $\mathcal J(x,u)$ 表示参数变为 $\theta+PH_0^{-1/2}x$，每个时间步原生生成结果外加预先给定的偏移序列 $u\in\mathbb R^{LD}$ 时的期望回报。保留策略内部随机性和历史反馈。记 $m_0(u)=\nabla_x\mathcal J(0,u)$。如果可交换积分与梯度，且该向量函数的 Jacobian 关于 $u$ 是 $\beta$-Lipschitz 的，则对零均值高斯偏移序列，

$$
\|\mathbb E m_0(u)-m_0(0)\|
\le \tfrac{\beta}{2}\mathbb E\|u\|^2
=\tfrac{\beta}{2}\sigma^2 LD.
$$

证明只需在 $0$ 处一阶展开 $m_0$，线性项均值为零。这个上界要求整个闭环有足够光滑的期望响应。硬阈值或碰撞可能破坏它，尤其当观测和环境几乎确定时。

结合同样的终端奖励条件和留一估计器，

$$
\mathbb E\|\hat g_x-\nabla_x\mathcal J(0,0)\|^2
\le
\underbrace{\frac{m\operatorname{tr}(AC^{-1})+\delta/f}{n\sigma^2}
+\frac{\beta^2\sigma^4L^2D^2}{4}}_{\mathcal B(C)} .
$$

如果所有候选共享同一 $\delta,\beta$ 上界，迹固定使第二项不依赖 $C$，于是 $C^\star$ 也最小化该误差上界。该结论既未比较不同方向集 $P$ 的近似误差，也未说明真实噪声尺度应取多少。

进一步，若 $x\mapsto\mathcal J(x,0)$ 在候选步长范围内是 $L_x$-光滑的，Markov 不等式与光滑函数下界给出一个**充分条件**。至少以 $1-\eta$ 的概率，对于同一条射线上任意数据依赖的 $a\ge0$ 均有

$$
\mathcal J(a\hat g_x,0)-\mathcal J(0,0)
\ge a\|\hat g_x\|\left[(1-L_xa/2)\|\hat g_x\|-\sqrt{\mathcal B(C)/\eta}\right].
$$

实际更新是这条射线上的一个点。$\delta,\beta,L_x$ 在机器人任务上未知，现有检查也不保证右边为正。不能把它当成可上线的改进证书。

**反例**　单个标量请求，成功概率为 $q(a)=1/2+[\sin(2a/s)-\sin(a/s)]/4$，$s>0$。不加噪声时 $q'(0)=1/(4s)>0$。外加标准差为 $s$ 的高斯噪声后，平滑导数为 $(2e^{-2}-e^{-1/2})/(4s)<0$。即使带噪声得分估计完全准确，部署目标也可能向相反方向移动。

## 6. 为什么需要对照

减小得分能量同时可能减小信号。一个简单例子是 $Y=b^\top u$，单决策、无环境噪声，用均值处的回报作基线，固定白化响应 $T$。由高斯四阶矩恒等式，单样本得分估计的总方差为

$$
(b^\top C b)\operatorname{tr}(TT^\top C^{-1})+\|T^\top b\|^2 .
$$

可见协方差同时进入回报波动和得分两项。若只有一个响应方向且奖励也只依赖它，在该方向增加探索方差可能完全不降低梯度方差。实验需要同时报告真回报、方向误差、行为成功率、实际动作步幅和得分能量。

## 7. 两个方向的能力上限

精确导数、非退化、固定线性化下，第二个方向来自第一次响应在目标垂直方向上的分量。忽略无关的非零缩放，有

$$
\operatorname{span}(P)=\operatorname{span}\{Bd,BJBd\},\qquad
\operatorname{span}(JP)=\operatorname{span}\{JBd,(JB)^2d\}.
$$

这个子空间与 [AB-GMRES](https://arxiv.org/abs/2110.01481) 一类方法有关。这里使用回报选择系数，没有声称实际在线系数解出了最小残差。对理想目标 $d$，可拟合程度的上限是 $\|\Pi_{JP}d\|^2/\|d\|^2$。这说明子空间覆盖率和其中的方向估计应当分开研究。

- **两步可修正。** 令共享生成器 $x_1=\theta,\ x_2=(A-I)x_1+\theta$。局部 $B=I$，完整 $J=A$。若 $A$ 是平面旋转 $90^\circ$，第一次响应与 $d$ 垂直，第二次响应与 $-d$ 共线。允许有符号系数即可表示 $d$。此例完整反传也能找到正确方向。
- **全链标量梯度仍有偏移。** 取单步生成器 $K=1$，此时 $B=J^\top$。令 $J=\mathrm{diag}(3,1)$、$d=(1,1)^\top$。沿全链梯度更新诱发的位移与 $JBd=(9,1)^\top$ 共线，最佳标量步长的位移拟合程度为 $100/164$。按 RMPI 的构造，从第一次响应中减去它在 $d$ 上的投影，得到 $v_2\propto(1,-1)^\top$。第二次响应 $JBv_2\propto(9,-1)^\top$，与第一次响应线性无关，故两者的线性组合能精确表示 $d$。这里比较的是位移拟合能力，与标量目标最速上升的正确性相容。
- **两步仍会完全失败。** 回到第一个例子的共享生成器，取三维循环置换 $Ae_1=e_2,Ae_2=e_3,Ae_3=e_1$，$d=e_1$。两列响应是 $e_2,e_3$，目标投影为零。方向选择必须和完整反传、随机方向、仅一个方向比较。
- **单步退化。** $K=1$ 时局部与完整 VJP 一致，两方向局部方案与两方向全链方案相同。$D=1$ 时协方差无法重分配。最后一步导数为零时不会凭空得到可用方向。

## 8. 实际更新的细节

参见 [calibrated.py](calibrated.py)。设 $g=n^{-1}\sum_e g_e$。实际使用的 $V$、$F$ 和方向为

$$
V=\frac{\sum_e(g_e-g)^\top H_0^{-1}(g_e-g)}{n\max(n-1,1)},\quad
F_0=\frac{\sum_t w_t S_t^\top S_t}{\sum_t w_t},\quad
F=F_0+\lambda\max\{\operatorname{tr}(F_0)/r,10^{-12}\}I_r,
$$

$$
z=H_0^{-1}g,\quad E=g^\top z,\quad
c=z\sqrt{\frac{2\kappa E}{(E+V)z^\top F z}} .
$$

留一项彼此相关，$V$ 是收缩启发量。用同一标量 $s$ 限制 $sPc$ 的参数 RMS 和 $sR_tc$ 的整批动作 RMS，接着检查 $s,s/2,s/4,s/8$。同原生噪声重放

$$
\Delta_t=f_{\theta+sPc}(\mathcal H_t)-f_\theta(\mathcal H_t),\qquad
l_t=C^{-1/2}\Delta_t/\sigma.
$$

只接受有限且满足以下三条的第一项，否则跳过。

1. $\mathrm{RMS}(\Delta)\le\sigma\sqrt{2\kappa/D}$。
2. $\sum_t w_t\|l_t\|^2/(2\sum_t w_t)\le\kappa$。这只是在记录历史上的平均条件高斯 KL，两个分布固定使用同一 $C$。下一轮若重算 $C$，额外方差变化没有受此式约束。
3. $n^{-1}\sum_t w_t(G_t-b_t)\epsilon_t^\top l_t\ge 0.5s\,g^\top c>0$。左侧将线性动作位移换成了实际整链位移，仍然只是旧样本上的得分代理量。它不等于新策略回报，也没有做重要性重加权。

若单次决策整批同奖，留一优势恒为零。多步场景若使用非零冻结价值基线，所有轨迹回报为零也可能造成一次噪声更新。该方法依赖预训练策略有一定成功覆盖，或已有数据足以给出相关方向。
