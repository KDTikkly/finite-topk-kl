# Can rolling forecast errors tell us when to skip backpropagation?

Haoyuan Lin · paired GPU experiment

## Prediction before backward

Only the prefix comprising token embeddings, learned positions and blocks 1–4 can skip backward. The last two blocks and head always get exact backward passes. Even steps are anchors. For odd t ≥ 7, let $g_t$ concatenate raw prefix gradients before clipping. Let

$$
X_t=[g_{t-1},g_{t-3},g_{t-5}],\qquad \hat g_t=X_t a.
$$

These three columns are actual observations. Predictions never feed back as anchors. Their span has dimension at most three. All prefix tensors share three scalar coefficients. A skipped step disables prefix gradients before forward, and inserts the forecast before joint norm clipping and fused AdamW. The estimator is biased. Restarting exact differentiation restores observations, without undoing earlier parameter changes.

## Estimating prediction risk

On an observed odd step s, sample a strided subset of coordinates using the same offset across each tensor and each of the four vectors. The offset changes with s. Each tensor contributes one value per 256 coordinates. Form a 4 by 4 normalized Gram matrix

$$
M_s=\frac{[S_s X_s,S_s g_s]^T[S_s X_s,S_s g_s]}{\max(\|S_sg_s\|^2,10^{-24})}
=\begin{pmatrix}A_s & b_s\\ b_s^T&c_s\end{pmatrix}.
$$

Then $e_s(a)=[a;-1]^T M_s [a;-1]$ equals relative squared prediction error on this subset. The zero prediction gives one for nondegenerate targets. This proxy may miss coordinates, and a small relative error need not imply good optimizer progress.

Use the most recent 16 observed odd steps. The objective is mean relative squared error plus $0.05\|a\|^2$. Setting its gradient to zero gives

$$
a_*=(\bar A+0.05I)^{-1}\bar b.
$$

Positive regularization guarantees invertibility. As a separate guard, rescale $a_*$ radially to norm at most 0.3. This guard is a heuristic. Start with (0.1,0,0). Update once per ten training steps. Compute each recorded error with coefficients fixed **before** the observation, then refit. Rolling errors thus track past causal forecasts, not in-sample fit of the newest model.

## Decision

For errors $e_s$ in the window, compute their mean $\mu$ and sample standard deviation $\sigma$. One motivation is robustness to changes in the weights on the last n observations. For weights $p_i=1/n+d_i$ with zero-sum deviations, Cauchy–Schwarz gives

$$
\sum_i p_i e_i \le \mu+\|d\|_2\sqrt{n-1}\,\sigma.
$$

Consequently a radius $0.35/\sqrt{n-1}$ gives the upper score $\mu+0.35\sigma$. We enable prediction only when this score is below the zero predictor's score of 1. The bound concerns reweighting observed errors. It provides no guarantee for future batches, skipped steps, or wall time. The radius, window length, regularization, coefficient cap and audit cadence were selected heuristically before running the trial.

After at least 40 steps and 16 observations, the rule decides for the next ten steps. When enabled, steps ending in 1, 3, 5 and 7 skip prefix differentiation. Steps ending in 9 force exact backward to refresh risk estimates. When disabled, all five odd steps become observations. The window can therefore span up to 160 training steps while enabled. This selective monitoring can lag changes. Validation data never enter the rule.

## Evaluation protocol

Same [model and data](GPU.md) as the [stage-only experiment](TEMPORAL.md). RTX 5070 Ti, torch 2.8.0+cu128, BF16 autocast, 21,039,104 parameters, BPE 2048 fit to the first 800,000 bytes of Tiny Shakespeare. Evaluation uses 16,384 held-out targets from byte 900,000. Each run uses 320 updates of 2,048 tokens. Eight paired seeds 951–958 share initializations and batches across methods. Order rotates twice. Four 60-step warmups use a separate seed. All methods train the same dense model.

- Standard differentiates all layers.
- Stage uses the previous fitted per-block scalar at odd steps 41–119. Its earlier dense calibration is reused without charging it again.
- Rolling uses the three-anchor forecast with the risk score above. It requires no pilot calibration.
- Mean only sets the penalty to zero. All other forecasting operations are kept intact.

Primary endpoint is training time at the first observed validation BPT ≤ 7.25. Secondary thresholds are 7.50 and 7.00. Checkpoints every ten updates. We also interpolate linearly for a sensitivity check. Synchronized training time includes anchor copies, gradient sampling, estimation, CPU transfers, decision logging, prediction, clipping and optimizer. Setup, preloaded windows, warmup, evaluation and result serialization are excluded. Reported memory is peak allocated PyTorch memory including evaluation. Paired t intervals are approximate, with 7 degrees of freedom and no multiplicity adjustment. Device load and the small corpus limit generalization.

## Reproduce

Follow GPU.md for the Python environment and corpus. Keep the original time_probe.json for the stage coefficients. From this folder run the following commands. The trial replaces rolling_results.json. The summary and chart use saved data without a GPU.

    python rolling_gate.py
    python rolling_trial.py
    python rolling_summary.py
    python rolling_plot.py

## Results

All eight seeds reached 7.50 and 7.25 with each method. Equal-time BPT is interpolated at 2.59292 seconds. Time columns are mean training seconds. End refers to step 320.

|Method|Skipped prefix steps|Tokens/s|320 steps|To 7.50|To 7.25|Steps to 7.25|End BPT|Equal-time BPT|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Standard|0|230115|2.848|0.735|1.215|136.25|7.0428|7.0428|578.9|
|Stage|40|240701|2.723|0.760|1.267|156.25|7.0525|7.0598|584.9|
|Rolling|95.5|246639|2.658|0.761|1.344|157.50|7.1013|7.0968|753.9|
|Mean only|104|250194|2.620|0.774|1.333|160.00|7.0993|7.1004|753.5|

At 7.00 only two Standard and two Stage runs crossed. Neither online method crossed. Interpolated times to 7.25 in table order are 1.170, 1.239, 1.307 and 1.303 seconds.

![Paired crossing times and rolling decisions](rolling.svg)

|Rolling minus comparator at 7.25|Mean seconds|Approximate paired 95% interval|Rolling wins|
|---|---:|---:|---:|
|Standard|+0.129|[-0.013, +0.271]|3/8|
|Stage|+0.077|[+0.008, +0.146]|1/8|
|Mean only|+0.011|[-0.037, +0.059]|2/8|

The observed throughput gain did not deliver a time-to-target gain. The 15.6% increase in mean updates to target exceeded the 7.2% increase in whole-run throughput. Four of eight rolling runs stayed enabled after first activation. For seed 958 the rule enabled after step 40, disabled after 210 and re-enabled after 310. A low monitored risk relative to a zero gradient does not show that a forecast is competitive with a true gradient. The volatility penalty removed 8.5 skips on average with no clear time advantage. A better criterion would estimate progress per second from training-only observations and check its correlation with downstream improvement on fresh seeds.
