# Low-rank control variates for BPE language model backpropagation

Haoyuan Lin · exploratory experiment

A rank-8 projection plus 128 residual rows improved held-out bits per token at a fixed arithmetic budget in eight paired runs. It lost at equal CPU time on average. This is a candidate algorithm for the output layer. The experiment does not establish a hardware speedup or priority.

## Where low rank appears

For N tokens, width D and vocabulary V, let $X\in\mathbb R^{N\times D}$, $W\in\mathbb R^{V\times D}$, $P=\mathrm{softmax}(XW^\top+b)$ and $Y$ be the one-hot labels. The gradient of mean cross entropy with respect to logits is $(P-Y)/N$. Define $r_{90}$ as the least number of singular values accounting for 90% of squared Frobenius norm. Offline diagnostics on one ordinary trajectory (401) give

|Updates|0|16|48|96|144|192|
|---|---:|---:|---:|---:|---:|---:|
|Logit gradient r90|212|204|206|217|205|197|
|P r90|32|2|2|2|5|4|
|Actual rank-8 projection energy retained (%)|77.2|99.8|98.5|96.7|92.7|92.3|
|Input gradient variance relative to row sampling (%)|63.5|0.37|4.60|12.13|21.39|20.01|

The label term can be evaluated exactly by gathering and accumulating rows. This exposes the more compressible matrix P before either large backward product. The SVD is diagnostic only. The JSON spectrum entries give r90, r99 and stable rank in that order.

## Estimator and proof

Take a thin QR basis Q of the constant vector and the r−1 columns of P with greatest column sums. Set $C=Q^\top P$, $H=QQ^\top$, $E=(I-H)P$. The projection $QC$ preserves row sums because $P\mathbf1=\mathbf1$ and $H\mathbf1=\mathbf1$. It preserves column sums by symmetry, and reproduces each selected column. Its entries can be negative. Its squared error is $\|P\|_F^2-\|C\|_F^2$ by orthogonality.

Draw m distinct row indices S uniformly after fixing Q. Write $J$ for the matrix selecting these rows, and $R=(N/m)(JP-(JQ)C)$. The forward loss is unchanged. Compute only

$$
N\widehat G_X=Q(CW)+J^\top(RW)-YW,
\qquad
N\widehat G_W=C^\top(Q^\top X)+R^\top(JX)-Y^\top X.
$$

The bias gradient is exact. Neither QC nor the dense residual needs to be formed. Each row has inclusion probability $m/N$, hence $\mathbb E[(N/m)J^\top J]=I$. Conditional on the batch, parameters and basis, the expected prediction term is $HP+E=P$. Both gradients are unbiased. With the forward trace fixed, a vector-Jacobian product is linear, so the guarantee propagates through the body up to clipping. AdamW and clipping are nonlinear. Equality of expected updates does not follow.

**Variance guarantee.** Each diagonal entry of $(N/m)J^\top J-I$ has mean zero and second moment $N/m-1$. Summing squared row errors gives

$$
\mathbb E\|\widehat G_X-G_X\|_F^2
=\frac{N/m-1}{N^2}\|(I-H)PW\|_F^2
\le \frac{N/m-1}{N^2}\|PW\|_F^2.
$$

The right side is the variance of sampling P directly with exact labels at the same m. Orthogonality removes exactly the corresponding multiple of $\|HPW\|_F^2$. This bound holds even for a poor basis. It does not pay for the extra projection work. For $A_i=E_i^\top X_i$ and $\bar A=N^{-1}\sum_i A_i$, the weight estimator instead has error equal to the sampled mean of A minus its population mean. The distinct-row joint inclusion probability $m(m-1)/(N(N-1))$ gives

$$
\mathbb E\|\widehat G_W-G_W\|_F^2
=\frac{N/m-1}{N(N-1)}\sum_i\|A_i-\bar A\|_F^2.
$$

There is no analogous contraction argument here because X varies by row. The checks enumerate all 28 subsets for N=8, m=2 and verify both identities, the mean and dense limits.

## Arithmetic and CPU results

The two standard backward products cost $4NDV$ counting a multiply-add as two operations. The leading projected products cost $2rNV+4rVD+4NrD+2mrV+4mVD$. There are more small products. The saving is in total arithmetic. The script also charges QR, selected reductions, scatter arithmetic and residual operations. The shared proxy is $N[6(20D^2+4TD)+2DV]+18(388864)$ including an optimizer estimate (see exact expression in rank_trial.py). This uses a dense attention convention and omits some elementwise work, comparisons, random generation and memory traffic. Random bases receive the same nominal projection charge. No hardware counters were used.

At N=512, D=96, V=1024, r=8 and m=128 the modeled backward cost of the head falls from 201,326,592 to 67,188,224 operations. Total step cost falls from 950,717,952 to 816,579,584. The common ceiling is 182,537,846,784 operations. Unused fractions of a step are discarded. The 14.1% reduction is specific to this substitution and architecture. It cannot identify a universal fraction of wasted training compute.

All entries are mean held-out bits per BPE token, lower is better. Steps refers to the work ceiling. Time uses the last completed update within 2.5 seconds. Each group contains four paired seeds.

|Seeds|Method|Steps|At 192 steps|At work ceiling|At time limit|
|---|---|---:|---:|---:|---:|
|501–504|Standard|192|6.39985|6.39985|6.37852|
||Rank 8 alone|238|7.21855|7.39476|7.24524|
||Rank 24 alone|230|6.50841|6.47109|6.50965|
||Random 8 alone|238|11.22446|12.19052|11.27937|
|601–604|Standard|192|6.40093|6.40093|6.40081|
||8 + 128|223|6.41426|6.29258|6.45866|
||16 + 128|219|6.41026|6.31181|6.43147|
||16 + 256|205|6.40401|6.35018|6.43821|
|701–704|Standard|192|6.40238|6.40238|6.37697|
||8 + 128|223|6.41828|6.32706|6.43284|
||128 rows alone|228|6.45595|6.34775|6.44812|
||Random 8 + 128|223|6.47026|6.39084|6.45515|

The pilot exposed severe projection bias. The second group guided configuration selection. On four additional seeds the chosen configuration beat standard at matched work in 4/4 pairs and row sampling in 3/4. Much of the gain was available from sampling alone. The candidate trained on 114,176 targets versus 98,304 for standard. Equal-step results favor standard. At 192 steps mean training time for the last group was 2.555 s versus 2.393 s. Short CPU timings are sensitive to load. The cost of QR, gathers, scattered writes and smaller kernels merits profiling before extrapolating to GPUs.

## Reproduction

Use Python 3.12, torch 2.8.0 and tokenizers 0.22.2. Save [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) as ../tiny.txt relative to the scripts. The loader checks SHA-256. Run from this directory. Training scripts replace their own result files.

    python rank_probe.py
    python rank_trial.py
    python rank_trial.py --corrected
    python rank_trial.py --ablate
    python rank_checks.py

Byte-level BPE uses the first 800,000 bytes. Evaluation uses 16,384 target tokens beginning from the slice at byte 1,040,000, reused across experiments. This is a development comparison on one corpus. The two-block RoPE Transformer has 388,864 parameters, four heads and context 64. Training uses eight sequences per step, AdamW with learning rate 0.002, betas (0.9, 0.95), norm clipping at 1 and four CPU threads. Each seed shares initialization and shuffled data prefixes across methods. Order rotates. Timing includes model and optimizer creation and training steps, excluding shared data preparation, warmup, snapshot copies and evaluation. JSON checkpoints contain step, accumulated seconds and bits per token.

Related approaches include [meProp](https://proceedings.mlr.press/v70/sun17c/sun17c.pdf) for sparse backward propagation and [Randomized Automatic Differentiation](https://lips.cs.princeton.edu/pdfs/oktay2021randomized.pdf) for unbiased randomized derivatives. The combination tested here uses exact sparse labels, a probability-column basis and a common row correction for both backward products. Establishing novelty requires a broader review.
