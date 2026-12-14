# Exact finite KL risk under top-K censoring

**[Read the four-page paper](paper.pdf)** · [Python reference implementation](finite_kl.py) · **Haoyuan Lin** · 15 December 2026

Working draft. The derivations have numerical checks and await independent review.

If a teacher model reveals only its top-K relative logits, how accurately can we estimate its full next-token distribution in the worst case? A second question matters for distillation. Given an actual student update, can we tell whether it reduces forward KL for every teacher consistent with those logits?

## Main result

The first question follows [Nie et al., Theorem 6 and Remark 7](https://arxiv.org/html/2605.10407v1#S4). Their binary lower bound considers two extremes of hidden probability mass. Intermediate cases can be harder because the hidden tokens can share a substantial mass very unevenly.

For a fixed context, let $M$ count the hidden tokens. Let $b$ be the smallest visible exponentiated score divided by the sum of visible exponentiated scores. Set $a=Mb$ and $U=a/(1+a)$. Here $U$ is the maximum possible hidden mass.

With a common score cap, the proposed solution reduces the exact finite minimax problem to **two adjacent numbers of active hidden tokens**. For $w=W_0(a/e)$, these are $j=\lfloor Mw/a\rfloor$ and $j+1$. The paper derives the optimal probability reserve and the following bound on the finite risk $R_M$.

$$
0 \le W_0(a/e)-R_M \le \frac{a^2}{8M^2}.
$$

For example, with 100,000 hidden tokens and $U=0.91$, the endpoint lower bound is 0.541 nats. The finite solution gives 1.163 nats and reserves about 53.76% of the estimated probability for the tail.

When the teacher supplies probabilities normalized over the **entire vocabulary**, the remaining mass is known. Page 3 derives the separate formula for that setting.

## Checking a student update

Page 4 gives a sorting algorithm for the smallest possible decrease in forward KL at a fixed prefix. A nonnegative result guarantees that no compatible teacher sees an increase. A negative result identifies a possible failure, even if the actual teacher benefits.

The score is local to the evaluated examples. No language model was trained for this note, and the calculations do not establish downstream accuracy or generalization gains.

## Reproduce the calculations

Use Python 3.10 or newer. The script uses only the standard library and synthetic inputs. No model downloads, credentials or network access are required.

```bash
python finite_kl.py
```

The script prints the comparison table and runs two checks with a tolerance of `1e-10`. Keep Python assertions enabled.

| Check | Cases | Largest absolute difference in the reference run |
| --- | ---: | ---: |
| Finite formula against corner enumeration and numerical minimization after symmetry reduction | 56 | 2.22e-16 |
| Update certificate against enumerated KL differences with unequal caps | 1,000 | 1.33e-15 |

```python
from finite_kl import radius

reserve, risk, j, next_j, limit = radius(100_000, 0.91)
print(round(risk, 6), j, next_j)  # 1.162802 11500 11501
```

The reference implementation uses double precision. For extreme inputs or a result very close to zero, verify the sign with higher precision before relying on it.

## Related work

- [Nie et al. (2026)](https://arxiv.org/abs/2605.10407) define the compatible teacher set and derive the small-ambiguity minimax bound.
- [Lienen and Hüllermeier (2021)](https://cdn.aaai.org/ojs/17041/17041-13-20535-1-2-20210518.pdf) study learning with sets of admissible probability labels.
- [Dasgupta, Cohn and Baldwin (2026)](https://arxiv.org/abs/2602.20816) study how to weight the tail when teacher probabilities inside it are available.

Corrections, counterexamples and pointers to equivalent prior results are welcome through GitHub Issues.
