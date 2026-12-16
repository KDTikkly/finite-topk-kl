# Distillation from relative top-K scores with a single threshold

Haoyuan Lin 路 Research draft 路 16 December 2026

Suppose a teacher ranks A and B first in the ratio 2 to 1. A student assigns probabilities 0.40, 0.20, 0.35 and 0.05 to A, B, C and D. A loss computed only within the visible pair is zero. Yet the student ranks the hidden token C above B. We can use that contradiction even when the teacher's total probability on A and B is unknown.

## What the student can infer

Use one fixed prefix, the same token IDs and a fixed temperature. Let $H$ be the teacher's visible set, $\alpha$ its conditional softmax on $H$ and $b=\min_{i\in H}\alpha_i$. With exact top-K scores, every compatible teacher is of the form

$$
p=\frac{(\alpha,x)}{1+\sum_j x_j},\qquad 0\le x_j\le b.
$$

Hidden indices are written as $j$. This is the score model in [Nie et al., Section 3](https://arxiv.org/html/2605.10407v1#S3). The original [note](paper.pdf) minimizes worst absolute KL risk or checks a proposed update. Here we **choose the distribution that maximizes guaranteed improvement over the current student**. The distinction matters because the student's ordering can be informative.

Write $q=\mathrm{softmax}(s)$, with finite student logits $s$. Define

$$
h=\sum_{i\in H}\alpha_i(s_i-\log\alpha_i),\qquad
v_j=s_j-\log b .
$$

Find the unique scalar $L$ satisfying

$$
L=h+b\sum_j(v_j-L)_+ .
$$

The left minus right side is continuous, strictly increasing, nonpositive at $h$ and eventually positive. Set

$$
u_i=\log\alpha_i+L,\qquad
u_j=\min(s_j,\log b+L),\qquad r=\mathrm{softmax}(u).
$$

The relative ordering among unclipped hidden logits is preserved. Normalization can still change their probabilities. Adding a constant to all student logits shifts $L$ and $u$ equally. The teacher's full normalizer is never used.

## Why the rule is optimal for one prefix

Put $d_j=(v_j-L)_+$ and $B=\log\sum_i e^{u_i}-\log\sum_i e^{s_i}$, where the partition sums include every token. For any compatible teacher,

$$
D(p\Vert q)-D(p\Vert r)
=\frac{L-h-\sum_j x_jd_j}{1+\sum_jx_j}-B
=\frac{\sum_j(b-x_j)d_j}{1+\sum_jx_j}-B\ge -B .
$$

The projected student $r$ itself is compatible. Wherever $d_j>0$, its relative tail score equals $b$. Thus equality holds for $p=r$ and $-B=D(r\Vert q)\ge0$. For any alternative prediction $z$, that same feasible teacher gives improvement $D(r\Vert q)-D(r\Vert z)\le D(r\Vert q)$. Therefore

$$
\max_z\min_p [D(p\Vert q)-D(p\Vert z)] = D(r\Vert q).
$$

This also proves that $r$ uniquely minimizes $D(p\Vert q)$ over compatible teachers. The information projection principle is classical. Our candidate contribution is the explicit relative-score threshold rule, its implementation and its use as a training target. Priority has not been established. See also [label relaxation, Eq. 4](https://cdn.aaai.org/ojs/17041/17041-13-20535-1-2-20210518.pdf).

## Computing the threshold without sorting the student's vocabulary

Start at $L_0=h$. For $A_n=\{j:v_j>L_n\}$ use

$$
L_{n+1}=\frac{h+b\sum_{j\in A_n} v_j}{1+b|A_n|}.
$$

While below the root, this step increases the level and cannot exceed the root. Indeed replacing the positive parts by the selected linear terms gives a lower bound on the right side everywhere, exact at the current level. If the active set does not change, the new value solves the equation. Otherwise at least one index leaves. In exact arithmetic there are at most $M+1$ updates for $M$ hidden tokens. Each pass scans the vocabulary. This is not a claim of better worst-case complexity than sorting.

For a rounded level, let $e=L-h-b\sum d_j$. A valid real-arithmetic lower bound is $-B+\min(0,e)$. Floating-point evaluation is approximate. Tiny negative values require a tolerance or interval arithmetic.

## Training and proof scope

The minimized loss has logit gradient $q-r$ by the envelope theorem. Recompute the target from the current student, detach it and backpropagate cross entropy. The student shares parameters across examples. A gradient step need not attain $r$ or improve held-out KL. At inference the trained student runs alone. Evaluating the projection with teacher information present is a separate diagnostic.

[Projection.lean](Projection.lean) covers the algebraic inequality for an arbitrary finite tail, the monotonicity and no-overshoot properties of the scalar update, and the sign criterion of the earlier certificate. The logarithmic identities and analytical steps above are written proofs. Run the [experiment](EXPERIMENT.md) for the comparison.

## A more selective training rule

The full projection changes even the probabilities of untouched tokens through the shared normalizer. We therefore tested a second update after inspecting the first experiment. Let $S$ contain the visible head plus only the hidden tokens with positive clipping amount, and let $m$ be their count outside the head. On this subset the projected conditional target is particularly simple.

$$
r_S = (\alpha, b,\dots,b)/(1+mb).
$$

Use cross entropy between this detached target and the student's softmax restricted to $S$. The logit gradient outside $S$ vanishes for this example. The rule automatically reduces to conditional top-K training if no hidden score violates the final cutoff. Using the raw clipping decision avoids testing equality between rounded log probabilities.

**A guarantee for an idealized replacement.** Replace the student's conditional distribution on $S$ by $r_S$, preserving the probability of $S$ and every probability outside it. The same balance identity holds on $S$, since removed terms all have zero clipping. Applying the proof above on $S$ and then the KL chain rule gives

$$
D(p\Vert q)-D(p\Vert q') \ge p(S) D(r_S\Vert q_S) \ge 0.
$$

This property is about a probability replacement. A shared AdamW step is not that replacement. Even with zero instantaneous gradient for an unselected logit, optimizer momentum from other examples can still change parameters.
