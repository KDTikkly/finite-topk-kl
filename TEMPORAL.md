# When can the last gradient stand in for a backward pass?

Haoyuan Lin · local GPU experiment

## One-step prediction

Let $g_{i,t}$ be the flattened raw loss gradient of block i before clipping. The previous minibatch defines a one-dimensional subspace in parameter coordinates shared across training batches. This avoids assuming that token rows correspond across batches. For squared prediction error over a calibration set of times A, expanding the quadratic gives

$$
\sum_{t\in A}\|g_{i,t}-a g_{i,t-1}\|^2
= C-2a\sum_{t\in A}\langle g_{i,t},g_{i,t-1}\rangle +a^2\sum_{t\in A}\|g_{i,t-1}\|^2.
$$

With positive denominator the minimizer constrained to [0,1] is

$$
a_i^*=\mathrm{clip}_{[0,1]}
\frac{\sum_{t\in A}\langle g_{i,t},g_{i,t-1}\rangle}
{\sum_{t\in A}\|g_{i,t-1}\|^2}.
$$

At an interior optimum the fractional reduction in squared error relative to a zero forecast equals the squared cosine between the two stacked calibration vectors. This is a fitted linear forecast, generally biased. It reuses direction and estimates magnitude. It cannot recover new orthogonal components or guarantee lower validation loss under AdamW.

Use one separate dense trajectory (seed 901, same corpus). Fit only odd targets. Stage 1 covers steps 41–120, stage 2 covers 121–240. Probe rows store step, group ID, squared norms of current, previous and historical EMA, then current dot previous and current dot EMA. EMA uses 25% new weight and is measured before updating. It showed weaker mean cosine in the early stage. Calibration costs a dense 240-step trajectory plus diagnostics. Timing comparisons below exclude this one-time cost and describe reuse on the same task.

|Group|Stage 1 coefficient|Stage 2 coefficient|Stage 1 error reduction|Stage 2 error reduction|
|---|---:|---:|---:|---:|
|Token and position embeddings|0.0523|0.0421|0.28%|0.18%|
|Block 1|0.1166|0.0936|1.41%|0.88%|
|Block 2|0.1189|0.0926|1.45%|0.84%|
|Block 3|0.1182|0.0847|1.44%|0.71%|
|Block 4|0.1167|0.0906|1.41%|0.80%|

## Paired trial

The [previous benchmark](GPU.md) supplies the same model, data and optimizer. NVIDIA RTX 5070 Ti, torch 2.8.0+cu128, BF16 autocast, fused AdamW, 21,039,104 parameters, Tiny Shakespeare, BPE 2048, 2048 targets per update. Five fresh seeds 921–925 rotate method order. Each seed uses identical initialization and random windows. The first 40 updates are dense. On even steps cache scaled raw gradients before clipping. On the next odd step skip backward through the embeddings and first four of six blocks by disabling parameter gradients there before forward. The last two blocks and readout always backpropagate. Restore the cached prediction before global norm clipping and AdamW. Forecasts are always based on an exact preceding step. All alternatives skip 100 of 240 prefix passes.

Freeze leaves prefix gradients absent, so AdamW skips their updates and decay. Zero injects zero tensors, so optimizer state and decay still advance. Replay uses coefficient one. Zero and Replay perform the same cache operations as Forecast. Standard stays dense throughout.

Synchronized training time includes caching, flag changes and optimization. Setup, warmup, preloaded data and evaluation are excluded. Mean throughput is the average of run rates. BPT is held-out bits per token, lower is better. Equal-time BPT is linearly interpolated at 1.64583 s, the shortest run. Crossings use the first checkpoint at or below each threshold, with resolution ten updates. No run reached 7.0.

|Method|Tokens/s|240 steps (s)|Peak MiB|End BPT|Equal-time BPT|To 7.50 (s)|To 7.25 (s)|
|---|---:|---:|---:|---:|---:|---:|---:|
|Standard|231431|2.125|574.9|7.1182|7.1428|0.753|1.250|
|Forecast|272908|1.801|639.2|7.2011|7.2018|0.730|1.340|
|Freeze|296130|1.660|574.9|7.1796|7.1830|0.689|1.214|
|Zero|269644|1.823|639.2|7.1964|7.2099|0.724|1.349|
|Replay|271560|1.810|639.2|7.2167|7.2265|0.814|1.406 (4/5)|

Forecast beat Replay on final BPT in 5/5 pairs but lost to Freeze and Standard in 5/5. It beat Standard to 7.25 in 2/5. The early time advantage to 7.50 is small compared to the checkpoint interval. Skipping work improved throughput. Prediction added no clear advantage over simpler controls.

![Learning curves](time_curves.svg)

## Follow-up on four fresh seeds

Exploratory schedule chosen after the main comparison. Seeds 931-934, 360 steps. Continuous forecasts use the late coefficient through step 360, skipping 160 prefix passes. The early methods skip 40 prefix passes on odd steps from 41 to 119, then resume dense training. Equal-time interpolation uses 2.70314 s across all 16 runs.

|Method|Tokens/s|Seconds|Equal-time BPT|End BPT|Mean best BPT|To 7.25 (s)|
|---|---:|---:|---:|---:|---:|---:|
|Standard|228397|3.229|7.07947|7.06028|7.02549|1.272|
|Continuous forecast|270612|2.725|7.12604|7.12732|7.09447|1.390|
|Early forecast|237370|3.107|7.08124|7.05327|7.02917|1.292|
|Early freeze|242050|3.046|7.08941|7.06442|7.04546|1.293|

Early forecast finished sooner and with lower final loss in each pair against Standard. The improvement in final loss ranged from 0.00066 to 0.01871 BPT. It won 2/4 at equal time and 2/4 to 7.25. Only one seed reached 7.0 in each of Standard and Early forecast. Short desktop timings, repeated evaluation on a small corpus, limited seeds and sensitivity to checkpoint choice preclude a general time-to-quality claim. The isolated pilot calibration would outweigh the savings on a single run.

## Reproduction

Follow GPU.md for dependencies and the corpus. Run from this directory. Training and diagnostics replace the matching JSON files. The two summary scripts can also verify saved results without training.

    python time_probe.py
    python time_trial.py
    python time_summary.py
    python time_plot.py
    python time_long.py
    python time_followup.py
