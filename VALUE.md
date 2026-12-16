# Choosing backward work by predicted learning per second

Haoyuan Lin · paired CUDA experiment

## Target and estimator

For a ten-update block starting from state s, let $L_p$ be mean next-token loss in bits on a fixed training probe. For action a define $G_a=L_p(s)-L_p(s'_a)$ and let $T_a$ be its elapsed time. We want a high conditional ratio $\mathbb E[G_a|x]/\mathbb E[T_a|x]$. For a sequence of blocks the cumulative loss changes telescope. A rate r is exceeded exactly when $\sum_i(G_i-rT_i)>0$. Maximizing the one-block ratio is a myopic approximation because today's action changes tomorrow's state. It also substitutes training-probe progress for validation progress.

All actions use the full model on every forward pass. Full backward differentiates all parameters for all ten steps. Forecast and freeze do full backward on the first update of each pair. On the second update they omit the prefix graph (embeddings, positions and first four of six blocks). Forecast inserts 0.10 times the preceding raw prefix gradients before joint clipping, a rounded heuristic motivated by the [previous fitted coefficients](TEMPORAL.md). Freeze leaves prefix gradients absent, so AdamW skips their updates. The remaining two blocks and readout always use backpropagation. Each action consequently defines an entire sequence of optimizer transitions.

### Offline calibration

Three dense trajectories (seeds 1001–1003) give 72 states at ten-update intervals. Copy model and fused AdamW state, apply all three alternatives using identical training windows, measure their costs and before/after probe loss, and continue along the dense branch. Rotate branch order. Each seed uses a fixed probe of 16,384 targets from independently drawn windows of the same training pool. These may overlap training examples. No validation data are used to fit or choose actions. The measured calibration cost is 22.18 s excluding data preparation and warmup. It includes probes, copying and 216 ten-update branches. This is substantial relative to a single run.

### Online choice

Before the next forward pass, use context $x=(j,l)$, completed updates and previous block's mean training BPT. Initialize l to 11, the uniform entropy. With pilot contexts $x_i$ use normalized weights

$$
w_i \propto \exp\left(-\tfrac12[(j-j_i)^2/20^2+(l-l_i)^2/0.22^2]\right).
$$

The minimizer of $\sum_i w_i(G_{ia}-g)^2$ is $\hat g_a=\sum_i w_iG_{ia}$. Use the action's global median measured time $\tau_a$ as a robust approximation to expected time. The three medians were 90.45, 75.36 and 67.32 ms for full, forecast and freeze. For paired rate gaps $d_{ia}=G_{ia}/\tau_a-G_{iD}/\tau_D$ relative to dense D, define $\bar d_a=\sum_i w_i d_{ia}$ and choose the largest score

$$
U_a=\frac{\hat g_a}{\tau_a}
-0.35\sqrt{\sum_i w_i(d_{ia}-\bar d_a)^2}\sqrt{\sum_i w_i^2}.
$$

The penalty approximates local uncertainty. Correlated training states preclude interpreting it as a confidence bound. Bandwidths and penalty are heuristic. Decision work scales with 72 rows and three actions, independent of model width. No current backward pass or extra online probe is required. Every block includes selection, mean training loss extraction, forecasting, clipping, optimizer and CUDA synchronization in its timer.

### Context guard

After observing failures in the first experiment, restrict cheaper actions to states resembling calibration. Always use full backward first. At j>0, allow all actions only if the prior training BPT lies between the smallest and largest calibration values at j expanded by 0.025 BPT on each side. Otherwise use full backward. This extension is exploratory and uses fresh seeds. It cannot fully account for differences in optimizer or representation state.

## Protocol

Same [BPE Transformer](GPU.md) as before. NVIDIA RTX 5070 Ti, 21,039,104 parameters, BF16 autocast, Tiny Shakespeare, 2048-token vocabulary, 240 updates of 2048 targets. Within each seed use the same initialization and preloaded batches, rotate method order and warm up each action. Exclude validation, loading and warmup. The primary endpoint is the first checkpoint at or below 7.25 validation BPT. Resolution is ten updates. Secondary thresholds are 7.50 and 7.00. Report success counts alongside means over successful runs. Paired differences use common successes. Linear interpolation provides a sensitivity check. Time comparisons exclude the reusable pilot unless specified. One small development corpus and short, non-isolated desktop runs limit generalization.

## First trial

Eight paired seeds 1011–1018. Fixed actions repeat the exact same ten-step policy throughout.

|Method|Tokens/s|End BPT|7.25 successes|Mean seconds for successes|
|---|---:|---:|---:|---:|
|Full|225552|7.1202|8/8|1.293|
|First policy|304794|7.2786|5/8|1.278|
|Fixed freeze|304002|7.5204|3/8|1.329|
|Fixed forecast|275494|7.2147|8/8|1.453|

All eight first-policy runs chose freeze, forecast, then freeze for every subsequent block. On the five common successes the policy was 72 ms slower on average than full backward. Comparing only the two unpaired means would hide failures. No run reached 7.00. In a leave-one-trajectory-out calibration diagnostic the rule selected the best observed one-block rate 67/72 times. Always choosing freeze scored 68/72. This diagnostic provides no evidence that the policy generalizes to repeated cheap actions.

## Guarded policy on nine new seeds

Seeds 1031-1039. All nine paired guarded and dense runs reached 7.25. For the original rule, only 5/9 succeeded. It is excluded from the following paired comparison.

|Method|Tokens/s|240 steps (s)|Time to 7.50|Time to 7.25|Updates to 7.25|Final BPT|
|---|---:|---:|---:|---:|---:|---:|
|Full|226075|2.176|0.754|1.351|148.89|7.1173|
|Guarded|256077|1.920|0.771|1.294|161.11|7.1375|

Mean paired time difference at 7.25 was -56.99 ms, approximate paired 95% t interval [-118.51, 4.54] ms, six wins in nine. Interpolation gave 1.251 vs 1.310 s. The guarded method chose 116 full blocks, 96 freeze blocks and four forecast blocks. It had slightly worse end loss at equal steps. No method reached 7.00. The observed time saving at 7.25 alone would need about 390 comparable uses to recover calibration cost if it persisted.

![Nine paired times and policy actions](value.svg)

## Independent replication design

After seeing the first nine guarded runs, keep the policy, calibration, thresholds and all training settings fixed. Use 12 unseen seeds 1051-1062. Rotate full, guarded and a simplified control which selects freeze whenever permitted by the same context guard and full otherwise. This control needs only the calibration envelope at deployment. It checks whether the score adds value beyond the guard. No new calibration or tuning.

## Reproduction

Follow GPU.md for the environment, corpus and placement. Training overwrites the corresponding results. To reproduce the archived policy keep value_cal.json. Optionally run python value_trial.py --calibrate first to time a new pilot, which can change the policy. Use a separate folder if keeping the archived measurements.

    python value_trial.py
    python value_trial.py --support
    python value_trial.py --replicate
    python value_check.py
    python value_report.py
    python value_replica.py
    python value_plot.py
    python value_plot.py --replicate

The report scripts replay the decisions using prior training losses and recompute the first crossings. To reproduce results from stored traces without training start at value_check.py. All reported time comparisons use paired runs within the same phase. Comparisons across phases have different seeds and may have different device load.

## Replication results

All 12 seeds reached 7.25 in each arm. None reached 7.00. Equal-time loss is interpolated at 1.77827 seconds.

|Method|Tokens/s|240 steps (s)|To 7.50|To 7.25|Steps to 7.25|Equal-time BPT|End BPT|
|---|---:|---:|---:|---:|---:|---:|---:|
|Full|229680|2.141|0.790|1.3142|146.67|7.1587|7.1035|
|Guarded|262770|1.872|0.767|1.2579|157.50|7.1387|7.1428|
|Simple|261700|1.879|0.771|1.2555|156.67|7.1436|7.1427|

![Twelve paired times and pre-forward actions](replica.svg)

Guarded won 7/12 pairs against Full, averaging 56.29 ms less to target (approximate paired 95% t interval for the difference -136.50 to +23.92 ms). Against Simple it won 4/12 and took 2.44 ms longer on average (-13.98 to +18.87 ms). Guarded selected 148 full, 136 freeze and four forecast blocks. In eight runs it exactly reproduced the simplified schedule. Replaying the score function alone took about 60 microseconds per ten-update decision on CPU, excluding training loss extraction. End-to-end timings include extraction.

Pooling the two guarded experiments descriptively gives 1.27328 vs 1.32987 s across 21 pairs, a 4.26% time reduction and 13 wins. The unadjusted paired t interval for the difference is -105.04 to -8.14 ms. Linear interpolation gives 1.23788 vs 1.28863 s. At 7.50 the pooled difference is only -5.98 ms (-34.15 to +22.19 ms). The pooled analysis was added after the first guarded trial. Both phases reuse one calibration and evaluation slice, and each phase alone has an interval spanning zero. Gains are threshold-specific. Results do not isolate an advantage from forecasting or rate scoring. The simple control matches the guarded method at this scale. A 22.18-second calibration cost would take about 392 comparable runs to amortize at the pooled mean saving, ignoring setup. For one standalone run full backward is cheaper overall.
