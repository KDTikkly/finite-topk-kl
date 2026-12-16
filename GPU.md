# Rank-guided weight gradients on a GPU

Haoyuan Lin

## Experiment

We compare five training rules with identical forward architectures. The dense run uses ordinary PyTorch autograd. Head uses the earlier [projected cross entropy](RANK.md) with rank 16 and 512 residual rows. Dynamic changes only the linear weight gradients in the body. Both combines these interventions. Fixed uses the same number and shapes of compressed body GEMMs as Dynamic, always choosing blocks 1, 3 and 5. All body methods leave the causal attention kernel, its softmax, and activation derivatives intact.

For each body linear map $Z=XW^T$, let $G=\partial L/\partial Z$. Flatten batch and time into N=2048 rows. Define H as the orthogonal projector replacing every 32 consecutive rows with their mean. Its rank is 64. This simple basis needs no QR and has no optimality guarantee. With S a uniform selector of m distinct rows and $E=(I-H)G$, use

$$
\widehat{\nabla_W L}=(HG)^T X + \frac{N}{m}(SE)^T(SX),\qquad
\nabla_X L=GW.
$$

The first term multiplies group means of G by group sums of X. Only the selected residuals are formed. Conditioning on X, G and the schedule chosen from prior batches, $\mathbb E[S^TS]=(m/N)I$ proves unbiasedness in exact arithmetic. The unchanged input derivative prevents body sampling noise propagating upstream during this backward pass. In Both, the head already supplies a random input gradient. The argument applies conditionally and then by iterated expectation. BF16 rounding, gradient clipping and AdamW limit this guarantee.

Writing $A_i=E_i^T X_i$ and $\bar A=N^{-1}\sum_i A_i$, sampling without replacement gives

$$
\mathbb E\|\widehat{\nabla_W L}-G^TX\|_F^2
= \frac{N(N-m)}{m(N-1)}\sum_i\|A_i-\bar A\|_F^2.
$$

This follows by expanding the squared sum with pair inclusion probability $m(m-1)/(N(N-1))$. The variance depends on the residual and activations. Low effective rank alone cannot guarantee low variance for this projector.

## Allocation and cost

On steps 1, 33, ... gather 128 uniformly sampled rows per layer. Compute eigenvalues of the sample Gram matrix on CPU after GPU construction. Estimate r90 by counting the fewest leading eigenvalues covering 90% of the trace. This is a subsample statistic capped at 128. Also record the fraction of full gradient energy captured by H. Within each of QKV, attention output, FFN expansion and FFN contraction, select three of six layers with smallest r90, breaking ties by larger captured energy. Apply the schedule from the following step. Lower ranks get m=1024, the rest use ordinary dense multiplication. This is a heuristic binary budget assignment. The projection rank stays fixed.

For a selected weight product the contracted dimension falls from 2048 to 64+1024. The corresponding GEMM work falls 46.875%. Half the body projections are selected by shape. Including the forward and input-gradient products gives a nominal 7.8125% reduction across the body linear GEMMs on scheduled steps. This excludes all sketch overhead, the attention kernel, embeddings, output head and optimizer. End-to-end results use measured time.

## Protocol

Tiny Shakespeare at [the original source](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt), SHA-256 checked. Byte-level BPE vocabulary 2048 fit to the first 800,000 bytes. Random training windows with replacement from that prefix. Evaluation uses 16,384 targets from the slice at byte 900,000. The corpus is small and reused, so late overfitting is possible. This is a development comparison.

Six pre-norm Transformer blocks, learned positions, width 512, 8 heads, GELU FFN width 2048, untied readout, context 128, batch 16. BF16 autocast, FP32 parameters, fused AdamW at 0.0005, betas (0.9, 0.95), default decay 0.01, global norm clipping at 1. Each of seeds 811–815 uses the same initialization and training windows across methods. Method order rotates. Five warmup steps per method on separate models. Each measured run trains 240 steps (491,520 targets). Training wall time includes online probes, CPU transfers, scheduling, backward, clipping and optimizer. CUDA synchronized every ten updates. Excludes setup, preloading windows, evaluation and warmup. Peak allocated PyTorch memory includes evaluation. No claim of isolated GPU usage.

History triples are update, cumulative seconds and validation bits per token. Equal-time comparisons linearly interpolate between checkpoints at the shortest total duration across runs. First crossing uses the first observed checkpoint at or below the threshold. Resolution is ten updates. Averages for partial crossings include only successful runs. Throughput is the arithmetic mean of individual run rates.

## Reproduce

Use Python 3.12 and CUDA PyTorch 2.8.0+cu128 with tokenizers 0.22.2. Put the unmodified corpus at ../tiny.txt relative to the scripts. Training overwrites the corresponding results file.

    python gpu_layer.py
    python gpu_trial.py --smoke
    python gpu_trial.py
    python gpu_summary.py

## Results on NVIDIA GeForce RTX 5070 Ti

21,039,104 parameters. Five paired seeds per row. Time in seconds. Peak memory in MiB. Equal-time BPT uses 2.11894 s. Lower BPT is better.

|Method|Tokens/s|240 steps|Peak|Final BPT|Equal-time BPT|To 7.50|To 7.25|
|---|---:|---:|---:|---:|---:|---:|---:|
|Standard|223359|2.204|574.9|7.1032|7.1208|0.832|1.353|
|Head|210607|2.342|605.2|7.1475|7.2023|0.905|1.752|
|Fixed|163940|3.013|574.9|7.1279|7.2438|1.138|1.935|
|Dynamic|152529|3.227|576.4|7.1185|7.2516|1.213|2.178|
|Both|141516|3.513|606.7|7.1395|7.3229|1.465|2.547|

No run reached the original 7.0, 6.5 or 6.0 thresholds. We added 7.5 and 7.25 after seeing early runs. All 25 reached both. Dynamic lost on throughput and equal-time BPT to Standard in all five pairs. Dynamic beat Fixed on final BPT in three pairs and lost on throughput in all five. Durations are short and sensitive to desktop load. Results apply to this implementation and regime.

![Validation curves](gpu_curves.svg)

## What did the projection capture?

Averages across the 40 Dynamic probes, each selecting three blocks per family. Energy is squared Frobenius norm of projected G divided by that of G, before residual correction. Rank uses a 128-row subset. Energy uses the full matrix.

|Family|Selected r90|Dense r90|Selected energy|Dense energy|
|---|---:|---:|---:|---:|
|QKV|27.15|35.75|23.15%|24.79%|
|Attention output|51.39|63.08|3.71%|3.58%|
|FFN up|65.89|74.10|3.46%|3.41%|
|FFN down|56.28|64.51|3.84%|3.59%|

The selector found lower sample ranks by construction. The group basis captured very little FFN energy, close to the 1/32 isotropic reference. The next selection criterion should measure projection residuals weighted by activation norms and account for measured kernel time.

## Component timings

Run python gpu_cost.py for a separate synthetic BF16 microbenchmark, then python gpu_plot.py to regenerate the training chart. Median microseconds per weight gradient over eight synchronized batches of 128 calls. Half-only multiplies preexisting slices and omits correction. Cached reuses row indices but still gathers and corrects. These controls isolate costs and cannot replace the estimator without changing its properties.

|Family|Dense|Half only|Cached|Full sketch|
|---|---:|---:|---:|---:|
|QKV|54.37|30.10|129.18|190.29|
|Attention output|22.40|21.41|134.16|192.48|
|FFN up|52.32|29.87|123.34|184.32|
|FFN down|54.33|28.87|124.26|181.71|

Even with precomputed row indices the eager tensor operations cost more than dense multiplication for all four shapes. These timings include Python dispatch and CUDA execution, and cannot be added directly to predict end-to-end times. A fused kernel would need its own benchmark.
