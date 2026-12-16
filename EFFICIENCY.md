# Can a fixed-size model learn faster?

Exploratory experiments on Tiny Shakespeare, 16 December 2026. The target is mean negative log probability of held-out text in bits per token. Lower is better. Compare within a row only.

| Experiment | Baseline | Shift | Steps | Baseline / shift training seconds |
|---|---:|---:|---:|---:|
| Characters, unigram initialization | 3.2653 | 3.0778 | 256 | 4.638 / 4.714 |
| Characters, default initialization | 3.3020 | 3.1573 | 192 | 3.044 / 3.152 |
| BPE, default initialization | 6.5925 | 6.6025 | 192 | 3.871 / 3.863 |

Both sides have the same two-layer causal transformer, rotary attention plus learned positions, training tokens, minibatch order and trainable parameter count within an experiment. At every feedforward input, the shift version replaces the last third of normalized channels with the corresponding channels one position earlier, using zero at the start. This adds memory traffic. The idea is related to [RWKV token shifting](https://arxiv.org/abs/2305.13048). No priority claim is made.

With default initialization the character shift reached 3.2996 at 96 steps versus 3.3020 at 192 for baseline. This comparison is an observed checkpoint match on average, not a fitted speedup. BPE did not reproduce the benefit. The 65-character and 1,024-subword models have 203,777 and 388,864 parameters respectively, and see different numbers of raw bytes. Tokenization is a plausible moderator but this design cannot isolate its causal effect.

## First experiment

In the initialization pilot on the last 16,384 targets, randomly initialized training ended at 3.6853 bits per character. Starting with smoothed bigram probabilities gave 3.8754 before training and 3.7983 after 256 steps. Unigram initialization ended at 3.6511. The flat control ended at 3.6722. The three nonstandard initializations use orthogonal input rows and zero residual outputs. The bigram arm alone also sets output weights from centered log conditional-to-marginal probability ratios. With embedding matrix E satisfying EEᵀ = dI and centered log ratio matrix R, W = RᵀE/d gives EWᵀ = R exactly. The script checks initial probabilities to within 0.000002. The quick start did not persist.

## Reproduction

Use Python 3.12, CPU torch 2.8.0 and tokenizers 0.22.2. Put [input.txt](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) at ../tiny.txt. The script checks the file hash. Run each command separately.

```sh
python init_trial.py
python init_trial.py --shift
python init_trial.py --bpe
python init_trial.py --matched
```

Each JSON trace records step, cumulative training seconds and evaluation bits. Means use three seeds (11, 22, 33). CPU timings include setup and optimizer steps but exclude evaluation, tokenization, preprocessing and framework warmup. Time is measured, not capped. No FLOP equality is claimed. Each step scores 1,024 next tokens, with length 64 and batch size 16. All arms use the same AdamW settings. The character alphabet comes from the corpus, and frequency estimates use training pairs only. The BPE vocabulary is fitted to the first 800,000 bytes. Training uses the first shuffled blocks from the designated pool after selecting the required prefix. Evaluation begins at byte 500,000 for the shift pilot and 900,000 for both default-initialization comparisons. These are exploratory splits of one corpus. The initial pilot's evaluation region may overlap the BPE evaluation text. No cross-domain or large-model validation has been performed.
