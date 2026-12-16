# How much training work can we avoid?

This local experiment measures three distinct quantities. All results concern one small BPE transformer, one text and one CPU. See [the protocol](#protocol) before interpreting the numbers.

## A measurable loss of gradient agreement

At one set of weights, let $g_1,g_2$ be the output-weight gradients from two equally sized groups of sequences, each averaged within its group. Define

$$
g=(g_1+g_2)/2,\qquad E=\|g\|^2,\qquad H=\|(g_1-g_2)/2\|^2 .
$$

The parallelogram identity gives $(\|g_1\|^2+\|g_2\|^2)/2=E+H$. The fraction $H/(E+H)$ measures the squared gradient energy removed by averaging. It can reflect differences in length of the vectors even if they point in the same direction. A zero denominator conveys no signal. We report the ratio of sums across probes, so large gradients count more. This fraction measures neither lost FLOPs nor the percentage of examples to discard. Independent, unbiased gradients on a flat objective can give a value near one half. Averaging can be beneficial.

The implementation probes only the final weight matrix before gradient clipping. It reuses the normal backward pass and multiplies half of the logit gradients by their hidden activations, doubling the result to recover $g_1$. Subtracting $g$ gives the half difference. Other layers may behave differently.

## Two candidate controllers

Suppose individual sequences have independent gradients with mean $\mu$ and covariance trace $V$, and put $S=\|\mu\|^2$. For $B$ sequences, the expectations of $E$ and $H$ are $S+V/B$ and $V/B$. Thus $E-H$ and $BH$ estimate $S$ and $V$. With sampling without replacement, changing weights and correlated text these are local approximations. Every eight updates accumulate both estimates with decay 0.8, clamping the signal at a positive floor after accumulation. The common scale cancels.

For an L-smooth objective and a plain stochastic gradient step with learning rate $\eta$, the expected local decrease is at least

$$
\eta S-\tfrac12 L\eta^2(S+V/B).
$$

Maximizing this bound over $\eta$ gives $S^2/[2L(S+V/B)]$. With $G=V/S$ for positive $S$, ranking candidate batches by bound per second yields the first rule below. For an approximately fixed-length step, progress to first order instead depends on directional alignment. Replacing the random gradient norm by its root mean square suggests the second rule. This last substitution is heuristic. AdamW is neither of these idealized updates.

$$
B^*=\arg\max_{B\in\{4,8,16,32\}}
\frac{[B/(B+G)]^\gamma}{t(B)},\qquad
\gamma=1\ \text{or}\ 1/2.
$$

We call these adaptive and direction in the logs. Start at 16. Change only if the score improves by more than 3%. Time per update $t(B)$ is a median on the same machine. The clocks used to score the runs include the diagnostics. For $t(B)=a+cB$, differentiation gives a stationary point $B^2+(1-\gamma)GB=\gamma Ga/c$. The directional rule caps the continuous optimum at $a/c$ as noise grows, whereas the first grows as $\sqrt{Ga/c}$. The code uses measured times directly.

This is an experimental variant of the [gradient noise scale](https://arxiv.org/abs/1812.06162) and [adaptive batch scheduling](https://arxiv.org/abs/2412.21124). See also [small-batch language model training](https://arxiv.org/abs/2507.07101). No priority claim or convergence guarantee for AdamW is implied.

## Protocol

Run the following commands in order in the [existing BPE setup](EFFICIENCY.md), with Python 3.12, CPU PyTorch 2.8.0, tokenizers 0.22.2 and the same verified Tiny Shakespeare file. Rerunning replaces the two local JSON logs. Timing is machine dependent.

```sh
python budget.py
python confirm.py
python summarize_budget.py
```

Use the same 388,864-parameter two-layer model with rotary attention, a 1,024-entry vocabulary, length 64, four CPU threads and AdamW at 0.002 with betas (0.9, 0.95), default weight decay and unit global gradient clipping. The tokenizer is fit on the first 800,000 bytes. All runs of one seed start from identical parameters and see the same ordered stream up to their stopping point. The selected batch changes the number of parameter updates. Hyperparameters are held fixed rather than optimized separately for every batch.

- Pilot runs use five seeds and 16,384 held-out positions starting at byte 800,000. Compare the same training time and the same 196,608 target tokens. The direction rule was devised after reviewing pilot behavior.
- Follow-up runs use three fresh seeds and 16,384 positions from byte 1,040,000. Checkpoint curves score only the first 2,048 of these positions every roughly 8,192 training tokens. We chose 7.25 and 7.0 bits per token as exploratory targets. Never compare absolute losses between the two different text regions.
- Time is the last complete step within 2.5 seconds, including model/optimizer setup and online probes, excluding data preparation, common warm-up, scoring, checkpoint snapshots and one-time calibration. The latter is charged separately. The reported duration is a training timer, not end-to-end runtime.
- The second budget counts approximate arithmetic. For width $d$, vocabulary $K$, context $T$, two layers and $P$ parameters, charge $6(20d^2+dK+4Td)$ per target, $18P$ per AdamW update including clipping, and $BTdK+6dK$ per diagnostic. This counts dense attention and major matrix products plus approximate elementwise costs. Fused kernels, norms, softmax, embeddings, data movement and scalar control are not fully modeled. This is a reproducible proxy, not hardware-measured FLOPs. Stop before exceeding 181,865,889,792 modeled operations. Two comparisons share one trajectory. The time endpoint and work endpoint can occur in either order.
- For a target loss, let $C_i$ be work at the first observed checkpoint at or below target. The observed saving against a specified baseline is $1-C_i/C_{\rm baseline}$. This is relative to a tested alternative, not a universal lower bound. A missed target is censored. Coarse checkpoints, order effects and repeated tests limit precision.

## Results and limitations

Across 25 pilot runs the pooled output-gradient disagreement for the adaptive controller was 43.50%. At 196,608 training targets, fixed batches 4, 8, 16 and 32 and adaptive obtained 6.0580, 6.1297, 6.3146, 6.6861 and 6.4131 bits per token. The time winner was 8 at 6.5970. The time budget and the data budget favor different solutions.

Follow-up means over three seeds. Lower bits per token are better.

| Batch | 181.87 Gop cap | 2.5 second cap | Time to 7 bits | Gop to 7 bits |
|---|---:|---:|---:|---:|
| 4 | 6.2282 | 6.3968 | 1.487 | 81.725 |
| 8 | 6.3939 | 6.3897 | 1.541 | 111.551 |
| 16 | 6.7249 | 6.4080 | 1.669 | 166.710 |
| 32 | 7.2723 | 6.6515 | missed | missed |
| Adaptive | 6.7528 | 6.4518 | 1 miss | 1 miss |
| Direction | 6.2438 | 6.4008 | 1.469 | 82.329 |

Against 16, fixed 4 saved 50.98% of modeled work and 10.86% of measured training time to the 7-bit checkpoint. The analogous savings to 7.25 bits were 55.06% and 18.05%. These are checkpoint comparisons on the smaller scoring slice. Some checkpoint observations can occur after one endpoint because trajectories continue to the other budget. The 2.206 s shared calibration is excluded. Charging it entirely to one short controller run would erase its timing advantage versus 16. Fixed 4 requires no calibration when selected manually.

The directional controller chose 4 on all 141 probes. Neither controller beat the strongest fixed setting at either budget. The small differences between 4 and 8 by time should not be overinterpreted. A later one-off rerun of seed 101 reproduced the batch-4 work score exactly but gave 6.9791 at 2.5 seconds instead of 6.3968. CPU timing is sensitive to system conditions.

## Removing probes by dominance

For a fixed time table the ratio of score for size b to score for size a is
(t(a)/t(b)) times [b(a+G)/(a(b+G))] raised to gamma. The bracket is monotone in nonnegative G, with endpoints 1 and b/a. Therefore if t(b)/t(a) exceeds max(1,(b/a)^gamma), b cannot win for any noise value. For independent timing uncertainty of up to e in relative terms, multiply the required ratio by (1+e)/(1-e). This proof concerns the surrogate only. It does not prove that the selected size minimizes real loss.

With gamma = 1/2, only 4 survives for the recorded times and even for 2% uncertainty. At 5%, sizes 4, 8 and 16 survive. With gamma = 1 all four survive. The singleton dispatch in confirm.run_pruned skips every probe and follows the existing fixed path. Its results are the fixed row, not an extra independent sample. With multiple survivors it retains the full direction controller.

Run python prune.py to check the dominance calculation, python check_budget.py to verify split-gradient calculations and budget accounting, and python summarize_budget.py for all means and seed results.
