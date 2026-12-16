# Small-model distillation protocol

The question is whether a student trained with the [relative-score projection](PROJECTION.md) gets closer to a teacher on unseen text when the teacher is removed. The projection alone can be evaluated separately while the teacher is present.

## Reproduction

Use Python 3.12, PyTorch 2.8.0 CPU, Transformers 4.56.2 and NumPy 2.x. Run the following in the repository after creating a Python environment. Each model directory contains config.json, tokenizer.json, tokenizer_config.json and model.safetensors. No remote model code is needed.

```python
from huggingface_hub import snapshot_download
from urllib.request import urlretrieve

for name, rev in [
    ("pythia-14m", "cf967c0a9a04383db6f7b1108d86b2962634b4ac"),
    ("pythia-70m", "a39f36b100fe8a5377810d56c3f4789b9c53ac42"),
]:
    snapshot_download("EleutherAI/" + name, revision=rev, local_dir="../"+name,
                      allow_patterns=["config.json", "tokenizer.json",
                                      "tokenizer_config.json", "model.safetensors"])
urlretrieve("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
            "../tiny.txt")
```

```bash
python test_project.py
python experiment.py --k 16 --lr 0.0003 --epochs 2 --out results.json
python experiment.py --lr 0.00003 --out results_low.json
python experiment.py --lr 0.00003 --audit --out audit.json
lean Projection.lean
```

Lean 4.24.0 needs only Std. The checked statements are the tail-cost inequality, its application to the raw gain, the sign argument for the earlier update certificate and the monotone, non-overshooting threshold step. The real-valued log/exp identities and complete minimax claims are outside the Lean file.

## Design

- [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m) teaches [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m). The script checks identical tokenization of the corpus. The model vocabulary has 50,304 outputs. We keep every output, including padded vocabulary entries.
- [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) is checked by SHA-256. Take 32 non-overlapping blocks of 65 tokens from the start and eight from the end. Each provides 64 next-token predictions with reset context. Training uses 2,048 positions. Evaluation uses 512. Pretraining overlap is unknown.
- Freeze the student transformer. Train its output matrix in float32 from identical initial weights, with AdamW, zero weight decay, batch size 64, two epochs and shuffled seeds 11, 22 and 33. The 64 updates per run use the same examples across methods. No test-driven checkpoint selection. Equal steps do not imply equal compute.
- **Conditional** renormalizes both distributions on the teacher's top 16. **Zero tail** puts the entire target mass on those 16 and trains against the full student softmax. **Projection** uses the detached target from project.py. All three use only relative scores. **Full** uses all teacher probabilities and has more information.
- The main outcome is forward KL from the full teacher to the standalone student, in nats per position. Next-token negative log likelihood uses the observed text, and top-1 agreement compares the two models. These metrics need not agree. The separate teacher-assisted diagnostic changes the student's output using teacher scores directly at evaluation.
- Three shuffles share the same tiny test set. Any result here is preliminary. A broader evaluation needs different corpora and more contexts, separate validation for optimizer settings, and an equal-time comparison.

## Results

Average forward KL to the teacher in nats per position, lower is better. Each trained row averages three shuffles. Only the last row uses unrestricted teacher information for training.

| Method on the last 512 positions | [LR 0.0003](results.json) | [LR 0.00003](results_low.json) |
|---|---:|---:|
| Original student | 0.770076 | 0.770076 |
| Conditional top-16 | 0.832320 | 0.760894 |
| Zero tail | 1.551182 | 0.878920 |
| Full projected target | 2.225052 | 0.865666 |
| Active subset | 0.814480 | 0.759122 |
| Full teacher | 0.739892 | 0.738817 |

With the teacher present at evaluation, the untrained student's KL fell from 0.770076 to 0.404117 after a direct projection. This does not measure student learning. The first training run with the full projected target degraded performance. That prompted an exploratory change to conditional cross entropy on the teacher head plus the clipped tail, called the active subset. The smaller learning rate was explored on the same 512 positions. We therefore treat them as development data. The distributed code compares clipping amounts before normalization, avoiding equality tests on rounded log probabilities.

### Separate check after choosing the active subset and smaller learning rate

We fixed K = 16 and LR = 0.00003 and compared against the strongest partial-information baseline on a new stretch of the same corpus starting at zero-based token 100,000. The [raw results](audit.json) cover 64 disjoint blocks with 4,096 scored positions. No teacher information enters the student's prediction here.

| Model | Forward KL ↓ | Text NLL ↓ | Teacher top-1 agreement ↑ |
|---|---:|---:|---:|
| Original student | 0.743190 | 5.334080 | 51.32% |
| Conditional top-16 | 0.746214 | 5.335653 | 50.68% |
| Active subset | 0.737667 | 5.324508 | 51.56% |

The active subset lowered KL relative to conditional top-16 by 0.008547 nats (1.15%) and relative to the original student by 0.005524 nats (0.74%). It beat conditional top-16 on 62 of 64 blocks after averaging across seeds. Blocks come from a contiguous literary text and need not be statistically independent. This is preliminary evidence on one model pair and one corpus. No superiority claim extends to larger models or other domains.
