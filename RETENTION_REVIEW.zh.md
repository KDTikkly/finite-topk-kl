# 审稿报告 | When the Cutoff Moves

核查基线为 605470f 的 retention.tex 第 3–7 节。本报告采用独立重推和 Lean 核查，由同一 AI 助手完成，未经外部同行评审。建议修订后再投。未发现推翻定理 2、3 或推论 2 的数学反例。优先修订的是量词、下界的适用范围以及证明的可复核性。没有核定学术优先权。

## 1. 先独立推出临界指数

令 m 为保留数，n 为总数，r=m/n，w=√m/n，F=nw^(1+2α)。有精确等式

$$F=(nw^2)w^{2\alpha-1}=r\,w^{2\alpha-1}.$$

当 α≥1/2 时 F≤r→0。特别是临界点 F=r。这个结论只能控制上界中的额外项。原稿没有证明真实风险与名义近似的比值趋于 1。

反向用纯整数计划避开取整。给定 0<α<1/2，选正整数 p>2α/(1−2α)。对整数 k→∞ 令

$$m=k^{2p},\quad n=k^{2p+1},\quad r=k^{-1},\quad w=k^{-(p+1)}.$$

于是 F=k^{p(1−2α)−2α}→∞。这一步证明惩罚项能够发散。要证明风险也会出现相应倍率，仍需以下构造。

## 2. 匹配下界的独立检查

1. 先选计划，再从中递归选取子序列，保证 $r_{j+1}<r_j/4$、$n_jr_{j+1}<2^{-j}$ 且 F 发散。所有区间确定后才定义一个共同的特征函数。它不依赖本轮数据、参数或本轮随机截止点。若原计划只有无界性，先取 F 发散的子序列即可。
2. 因 m≥16，区间宽度至多为 r/4，各区间互不相交。到补集的距离是 1-Lipschitz，非负实数的 α 次幂满足 $|s^\alpha-t^\alpha|\le |s-t|^\alpha$。因此即使区间在零点聚集，平滑常数仍是 1。固定的大区间保证总体二阶矩 Σ>0。
3. 在一个窄区间内，距离等于距左右端点的较小值。两半对称积分得到 $c_\alpha F$，其中 $c_\alpha=2^{-2\alpha}/(1+2\alpha)\in(0,1]$。故 $I=nA(r)\ge c_\alpha F$，$D=\Sigma/(1+I)\to0$。
4. 令 E 为第 m+1 个分数不超过 r−w，B 为至少一个分数小于下一个 r。干净事件 E∖B 上所有入选特征为零。E 和 B 不需要独立，联合界足以给出 $\Pr(E\setminus B)\ge\Pr(E)-n r_{\mathrm{next}}$。实际第 m 个分数也可用于更大事件。表 1 只计算 E。
5. 对参数 ±1/4，使用同一组设计、生成标签的均匀随机数、以及估计器的内部随机数。在干净事件上，连同未入选设计在内的两组可见数据完全相同。任意共同输出 z 的平均平方误差为 $z^2+1/16$。在事件外丢弃非负损失。先取两点平均再对估计器取下确界，因而无需在看到 T 后再选参数。
6. 写 $p_j=\Pr(E)$，$q_j=n_jr_{j+1}$。对充分大的 j 有

$$\mathcal R_j\ge\Sigma(p_j-q_j)/16,\qquad
\frac{\mathcal R_j}{D_j}\ge\frac{(p_j-q_j)c_\alpha}{16}(1+F_j).$$

二项计数均值为 m−√m，方差为 (m−√m)(1−r+w)∼m。标准化门槛为 (√m+1)/标准差→1。独立有界的三角阵满足 Lindeberg 条件，因此 $p_j\to\Phi(-1)$。最终可取倍率常数 $c_\alpha\Phi(-1)/32$。这是沿子序列的阶匹配，不能推出每一步或每一种设计的正下界。

## 3. 上界和统计桥梁

- T 为第 m+1 个次序统计量，条件于 T 后将前 m 行随机打乱才是独立截断样本。S 对排序不敏感。未入选设计的分布不依赖 β。贝叶斯下界使用一个共同的先验，避免交换上确界与期望。积分分部前可把估计器按 Σ 范数投影回紧参数球以保证有界。先验单坐标信息为 π²/b²，标签信息因子至多 16/3。岭估计试探向量产生的方差项至多为 hᵀBh，故上界常数 2 成立。
- 对 t∈[r/2,r]，把 [t,r] 左移 δ=r−t 后完全落在 [0,t]。逐方向积分给出 A(r)≼3A(t)+2L²δ^(1+2α)I。因 m/t≥n，添加单位阵后可用逆序性，再对 Σ 取迹，无需假设两个矩阵可交换。
- 二项上尾的指数可由均值 μ=m−nx 和偏差 nx 得到，分母 2(μ+nx)=2m。积分后对 1≤s≤3 可用统一常数，因为 $s u^{s-1}\le3(1+u^2)$。尾部用 $D\ge\mathrm{tr}(\Sigma)/(1+m)$ 吸收。下界事件 [r/2,r] 的一致正概率可按原稿的三种子序列证明。
- 结论依赖固定维度、外生评分、有界特征、条件均方根在分位坐标中的正则性。若改成二阶矩本身满足 Hölder 条件，指数不能直接沿用。

## 4. 建议作者修改

把定理 3 后的直接两点法提前作为主证，并显式写出上面的倍率不等式。正文摘要应强调最坏情形下的同阶保证。推论 2 的反向允许固定设计依赖预先指定的计划。原稿的“one fixed distribution”不表示有单个设计能击败所有计划。表中 15.87% 是充分事件的极限概率，不是预测错误率或算力浪费率。

## 5. Lean 验证范围与复现

[证明文件](Retention.lean) 在 Lean 4.24.0、mathlib v4.24.0（f897ebcf72cd16f89ab4577d0c826cd14afaafc7）通过。共 12 个公开检查入口，依赖只有 propext、Classical.choice、Quot.sound。编译未使用 sorry、admit 或自定义公理。

| 定理入口 | 实际覆盖 |
|---|---|
| upper_half, schedule, below_half, sharp_iff | 实数幂分解、整数计划恒等式、低于临界点时存在发散计划，以及在所有整数幂计划上 F≤1/k 与 α≥1/2 等价 |
| translate | 从平移后的点态模界推出方向积分上界，取 e=Lδ^α 即得论文的误差项 |
| tent, thin, gap | 半区间双倍积分、给定收敛和发散序列时的递归抽稀、相邻空隙排除全部窄区间 |
| clean_event, matching, coupled_ratio | 给定两组耦合估计在干净事件上一致，积分出两点下界，推到任意支配两个风险的 R 的倍率下界 |
| asymptotic | 给定概率极限、信息量下界、干净事件风险界及 F 发散，证明 D→0，最终风险至少为 ΣP/32，倍率至少为 Pc(1+F)/32 |

**仍由纸笔证明承担的部分。** 原始随机设计的测度构造、次序统计量分布与正态极限、从特征构造到全局 Hölder 性及信息积分的连接、具体估计器的耦合和取极小极大值、矩阵逆与 van Trees 不等式、Chernoff 尾积分均未端到端形式化。asymptotic 形式化的是最终正常数下界，正文更强的 liminf 常数 ΣP/16 由极限直接推出。编译成功不等于原论文全部定理已机器认证。

将证明文件放在 mathlib 目录外层，在已安装 Lean 4.24.0 的环境中运行以下命令。复现不需要 GPU。

```sh
git clone --branch v4.24.0 --depth 1 https://github.com/leanprover-community/mathlib4.git mathlib
cd mathlib
lake exe cache get Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics Mathlib.Analysis.SpecialFunctions.Integrals.Basic Mathlib.Tactic.Linarith Mathlib.Tactic.FieldSimp Mathlib.Tactic.Positivity Mathlib.Tactic.Ring Mathlib.Tactic.NormNum
lake env lean ../Retention.lean
cd ..
python review_tail.py
python paper_checks.py
```

[独立重算脚本](review_tail.py) 从二项分布众数向两边递推再归一化，避免原实现大数 log-gamma 相减。35 位和 60 位精度计算的差值都小于 10⁻²⁵。五行保留五位小数均符合原表。该复核只检查数值，不代替极限证明。
