# 理论审查记录：疑似问题

审查日期：2026 年 12 月 20 日。范围：[IMPROVEMENT.md](IMPROVEMENT.md) 和 [THEORY.md](THEORY.md) 中的推导。

以下两条都是**疑似问题**，主要涉及表述是否完整。目前没有证据表明它们是推导错误，审查时也没有发现它们影响已复核的结论。是否修改、如何修改，请作者判断。

## 疑似问题 1：IMPROVEMENT.md 第 4 节，$\rho_\pm$ 的展开可能省略了交叉项

**位置**　IMPROVEMENT.md 第 4 节，从“因为 $M$ 的像在 $\mathcal S$ 内，$M^\top b_\pm=\sqrt u\,h$”开始的那一段（第 102 行）及随后的不等式。

**疑点**　正文由 $M^\top b_\pm=\sqrt u\,h$ 直接写出 $\min(\rho_+,\rho_-)$ 的上界，没有给出 $\rho_\pm$ 本身的表达式。第 1 节允许“利用子空间外的得分来决定子空间内的动作”，也就是说 $M$ 可以把 $\mathcal S^\perp$ 映入 $\mathcal S$，$Mw$ 一般不为零。展开分子得

$$
b_\pm^\top M b_\pm=\sqrt u\,h^\top b_\pm=u\,h^\top q\pm\sqrt{uv}\,h^\top w,\qquad h^\top w=q^\top Mw ,
$$

从而

$$
\rho_\pm=\frac{\sqrt u\,h^\top q\pm\sqrt v\,h^\top w}{d_\pm\sqrt{h^\top C^{-1}h}} .
$$

正文没有出现 $\pm\sqrt v\,h^\top w$ 这一项。读者可能因此以为 $\rho_+$ 与 $\rho_-$ 只在分母 $d_\pm$ 上不同，或者怀疑 $h^\top w\ne0$ 时上界是否仍然成立。

**为什么目前看不影响结论**　按 $d_\pm$ 加权求和时，交叉项正负抵消：

$$
d_+\rho_++d_-\rho_-=\frac{2\sqrt u\,h^\top q}{\sqrt{h^\top C^{-1}h}} .
$$

又有 $\min(\rho_+,\rho_-)\,(d_++d_-)\le d_+\rho_++d_-\rho_-$，所以正文给出的上界成立，后续步骤不受影响。审查时手推了这一步，另对 4000 组随机 $(M,C)$ 做了最坏方位搜索，其中包括非对称、会把 $\mathcal S^\perp$ 映入 $\mathcal S$ 的 $M$，没有发现超过 $\rho_\star$ 的情形。[test_improvement.py](checks/test_improvement.py) 中的 `test_adversarial_orientation` 也覆盖了 $M=\Pi L$ 这类情形。

**建议**　写出 $\rho_\pm$ 的完整表达式，并说明交叉项在加权平均中相互抵消。这也解释了为什么要取 $d_\pm$ 加权的平均。

## 疑似问题 2：THEORY.md 第 7 节第二个例子，可能需要给出 $B$

**位置**　THEORY.md 第 7 节，“全链标量梯度仍有偏移”一条（第 195 行）。

**疑点**　例子给出 $J=\mathrm{diag}(3,1)$、$d=(1,1)^\top$，并说“两个独立方向可精确表示目标”，但没有给出固定最后一步输入后的局部导数 $B$。按本节的构造，

$$
\operatorname{span}(JP)=\operatorname{span}\{JBd,\ (JB)^2d\},
$$

两次构造得到的响应是否线性无关取决于 $B$。这句话因此可能有两种读法：

- 指任意两个线性无关的位移方向。在二维中这自然成立，与 RMPI 的具体构造无关。
- 指 RMPI 两次构造得到的方向。这需要先指定 $B$，才能检验它们是否线性无关。

**具体情形**

- $K=1$ 时 $B=J^\top$，$JB=\mathrm{diag}(9,1)$，两个响应为 $(9,1)^\top$ 和 $(81,1)^\top$，线性无关，原句成立。
- 某些 $B$ 下第二个方向构造不出来。例如取 $B=\begin{pmatrix}1/3&1/3\\0&0\end{pmatrix}$，则 $JB=\begin{pmatrix}1&1\\0&0\end{pmatrix}$，$JBd=(JB)^2d=(2,0)^\top$。按 README 第 2.2 节的步骤，$v_2\propto(1,-1)^\top$，$Bv_2=0$，只剩一个方向，拟合程度为 $1/2$。第 7 节开头的“非退化”前提已经排除了这种情形，所以这里不构成矛盾。问题只在于，例子没有给出 $B$，读者无法验证该前提是否满足。这个 $B$ 只用来说明依赖关系，没有检验它能否由某个具体的多步生成器实现。

**已核对无误的部分**　全链梯度 $J^\top d=(3,1)^\top$，诱发位移 $JJ^\top d=(9,1)^\top$，最佳标量拟合程度 $(d^\top w)^2/(\|d\|^2\|w\|^2)=100/164$。

**建议**　在例子中注明 $B$，例如写明取 $K=1$、$B=J^\top$。或者把原句改成“两个线性无关的响应即可精确表示目标”，并注明这依赖非退化前提。
