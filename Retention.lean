import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! Deterministic parts of the moving-cutoff argument. All powers with real
exponents are Real.rpow. No sampling or minimax assumptions are axiomatized. -/
open Filter
namespace Retention

noncomputable def penalty (a n w : ℝ) := n * w ^ (1 + 2*a)

theorem factor (a n w : ℝ) (hw : 0 < w) :
    penalty a n w = n * w^2 * w ^ (2*a - 1) := by
  unfold penalty
  rw [show 1 + 2*a = (2:ℕ) + (2*a - 1) by norm_num; ring,
    Real.rpow_add hw, Real.rpow_natCast, mul_assoc]

theorem upper_half {a n w : ℝ} (ha : 1/2 ≤ a) (hn : 0 ≤ n)
    (hw : 0 < w) (hw1 : w ≤ 1) : penalty a n w ≤ n * w^2 := by
  rw [factor a n w hw]
  exact mul_le_of_le_one_right (by positivity)
    (Real.rpow_le_one hw.le hw1 (by linarith))

/-- For m = k^(2p), n = k^(2p+1), w = 1/k^(p+1), the rate is an exact power. -/
theorem integer_rate (a : ℝ) (p : ℕ) {k : ℝ} (hk : 0 < k) :
    penalty a (k^(2*p+1)) ((k^(p+1))⁻¹) =
      k ^ ((p:ℝ)*(1-2*a)-2*a) := by
  unfold penalty
  rw [Real.inv_rpow (by positivity), ← Real.rpow_natCast_mul hk.le,
      ← Real.rpow_natCast k (2*p+1), ← Real.rpow_neg hk.le,
      ← Real.rpow_add hk]
  congr 1
  push_cast
  ring

theorem schedule (p : ℕ) {k : ℝ} (hk : 0 < k) :
    k^(2*p+1) * ((k^(p+1))⁻¹)^2 = k⁻¹ ∧
    k^(2*p+1) * (k^(p+1))⁻¹ = k^p ∧
    k^(2*p) / k^(2*p+1) = k⁻¹ := by
  rw [pow_succ k (2*p), pow_mul' k 2 p, pow_succ k p]
  constructor
  · field_simp
  constructor <;> field_simp

theorem below_half {a : ℝ} (ha : a < 1/2) :
    ∃ p : ℕ, 0 < p ∧ Tendsto (fun k : ℕ =>
      penalty a ((k:ℝ)^(2*p+1)) (((k:ℝ)^(p+1))⁻¹)) atTop atTop := by
  have hp : 0 < 1 - 2*a := by linarith
  obtain ⟨p,h⟩ := exists_nat_gt (2*a / (1-2*a))
  have he : 0 < ((p+1 : ℕ):ℝ)*(1-2*a)-2*a := by
    push_cast
    linarith [(div_lt_iff₀ hp).mp h]
  refine ⟨p+1, Nat.succ_pos _, ?_⟩
  apply ((tendsto_rpow_atTop he).comp tendsto_natCast_atTop_atTop).congr'
  filter_upwards [eventually_gt_atTop (0:ℕ)] with k hk
  exact (integer_rate a (p+1) (k := k) (by positivity)).symm


/-- The pointwise estimate on the translated strip, before taking expectations.
    x is the old amplitude and y the new one. -/
theorem strip {x y e : ℝ} (hy : 0 ≤ y)
    (h : y ≤ x + e) : y^2 ≤ 2*x^2 + 2*e^2 := by
  nlinarith [sq_nonneg (x-e)]

theorem tent {a w n : ℝ} (ha : 0 < a) (hw : 0 < w) :
    n * (2 * ∫ x in (0:ℝ)..w/2, x ^ (2*a)) =
    ((2:ℝ) ^ (-(2*a)) / (1+2*a)) * penalty a n w := by
  rw [integral_rpow (Or.inl (by linarith : (-1:ℝ) < 2*a)),
      Real.zero_rpow (by linarith : 2*a+1 ≠ 0), sub_zero,
      Real.div_rpow hw.le (by norm_num), Real.rpow_add_one (by norm_num : (2:ℝ) ≠ 0),
      Real.rpow_neg (by norm_num : (0:ℝ) ≤ 2)]
  unfold penalty
  rw [add_comm (1:ℝ) (2*a)]
  field_simp

/-- This identity applies pointwise on any common observation law. -/
theorem two_point (z : ℝ) :
    1/16 ≤ ((z-1/4)^2 + (z+1/4)^2)/2 := by
  nlinarith [sq_nonneg z]

/-- The clean-event contribution to the minimax ratio. -/
theorem matching {risk sigma info p q c F : ℝ}
    (hs : 0 < sigma) (hi : 0 ≤ info) (hc1 : c ≤ 1)
    (hmass : c*F ≤ info) (hp : 0 ≤ p-q)
    (hl : sigma * (p-q) / 16 ≤ risk) :
    (p-q)*c/16 * (1+F) ≤ risk / (sigma/(1+info)) := by
  have h : c*(1+F) ≤ 1+info := by linarith
  have h1 := mul_le_mul_of_nonneg_left h hp
  rw [div_div_eq_mul_div, le_div_iff₀ hs]
  nlinarith [mul_le_mul_of_nonneg_left h1 hs.le,
    mul_le_mul_of_nonneg_right hl (by linarith : 0 ≤ 1+info)]


open MeasureTheory
/-- Couple both experiments using common uniforms. On E minus the bad event B
their observations agree, hence the same decision is made. -/
theorem clean_event {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsFiniteMeasure μ] {E B : Set Ω} (hE : MeasurableSet E) (hB : MeasurableSet B)
    (f g : Ω → ℝ) (same : ∀ x ∈ E \ B, f x = g x)
    (hf : Integrable (fun x => (f x - 1/4)^2) μ)
    (hg : Integrable (fun x => (g x + 1/4)^2) μ) :
    (μ.real E - μ.real B)/16 ≤
      ((∫ x, (f x-1/4)^2 ∂μ) + (∫ x, (g x+1/4)^2 ∂μ))/2 := by
  have hsub : E ⊆ (E \ B) ∪ B := by
    intro x hx
    by_cases hb : x ∈ B
    · exact Or.inr hb
    · exact Or.inl ⟨hx,hb⟩
  have hm := (measureReal_mono (μ := μ) hsub).trans (measureReal_union_le _ _)
  have hi : (∫ _ in E \ B, (1:ℝ)/8 ∂μ) ≤
      ∫ x, ((f x-1/4)^2 + (g x+1/4)^2) ∂μ := by
    refine le_trans ?_ (setIntegral_le_integral (s := E \ B) (hf.add hg)
      (Eventually.of_forall (fun x => add_nonneg (sq_nonneg _) (sq_nonneg _))))
    refine setIntegral_mono_on (integrable_const _).integrableOn
      (hf.add hg).integrableOn (hE.diff hB) ?_
    intro x hx
    change 1/8 ≤ (f x-1/4)^2 + (g x+1/4)^2
    rw [same x hx]
    linarith [two_point (g x)]
  rw [setIntegral_const, smul_eq_mul, integral_add hf hg] at hi
  linarith


/-- Directional integral comparison. e is the upper modulus L*(r-t)^a.
    The direction profile can be extended constantly outside [0,1]. -/
theorem translate {t r e : ℝ} (ht : t ≤ r) (hr : r ≤ 2*t)
    (f : ℝ → ℝ) (hf : Continuous f) (hp : ∀ x, 0 ≤ f x)
    (modulus : ∀ x ∈ Set.Icc t r, f x ≤ f (x-(r-t)) + e) :
    (∫ x in (0:ℝ)..r, f x ^ 2) ≤
      3 * (∫ x in (0:ℝ)..t, f x ^ 2) + 2*(r-t)*e^2 := by
  have F := hf.pow 2
  have G : Continuous (fun x => f (x-(r-t)) ^ 2) :=
    F.comp (continuous_id.sub continuous_const)
  have h := intervalIntegral.integral_mono_on (μ := volume) ht
    (F.intervalIntegrable t r)
    (((continuous_const.mul G).add (continuous_const (y := 2*e^2))).intervalIntegrable t r)
    (fun x hx => strip (hp x) (modulus x hx))
  rw [intervalIntegral.integral_add ((continuous_const.mul G).intervalIntegrable t r)
    (continuous_const.intervalIntegrable t r), intervalIntegral.integral_const_mul,
    intervalIntegral.integral_const, smul_eq_mul,
    intervalIntegral.integral_comp_sub_right (fun x => f x ^ 2) (r-t)] at h
  have hs := intervalIntegral.integral_mono_interval
    (show 0 ≤ t-(r-t) by linarith) (show t-(r-t) ≤ r-(r-t) by linarith)
    (show r-(r-t) ≤ t by linarith)
    (Eventually.of_forall (fun x => sq_nonneg (f x))) (F.intervalIntegrable 0 t (μ := volume))
  rw [← intervalIntegral.integral_add_adjacent_intervals
    (F.intervalIntegrable 0 t) (F.intervalIntegrable t r)]
  linarith


/-- Exact threshold, tested already on the integer power schedules. -/
theorem sharp_iff (a : ℝ) :
    1/2 ≤ a ↔ ∀ p : ℕ, 0 < p → ∀ k : ℕ, 1 ≤ k →
      penalty a ((k:ℝ)^(2*p+1)) (((k:ℝ)^(p+1))⁻¹) ≤ (k:ℝ)⁻¹ := by
  constructor
  · intro p0 p _ k hk
    have hk' : (1:ℝ) ≤ k := by exact_mod_cast hk
    have pos : 0 < (k:ℝ) := by linarith
    exact (upper_half p0 (by positivity) (by positivity)
      (inv_le_one_of_one_le₀ (one_le_pow₀ hk'))).trans_eq (schedule p pos).1
  · intro h
    by_contra! ha
    obtain ⟨p, hp, ht⟩ := below_half ha
    obtain ⟨k, hk, hk'⟩ := ((ht.eventually (eventually_gt_atTop (1:ℝ))).and
      (eventually_ge_atTop (1:ℕ))).exists
    exact (not_lt_of_ge ((h p hp k hk').trans
      (inv_le_one_of_one_le₀ (by exact_mod_cast hk')))) hk

/-- Conditional lower bound for any risk dominating the two coupled risks.
    No minimax bound is assumed. p is a lower bound on the cutoff probability
    and q an upper bound on contamination by smaller intervals. -/
theorem coupled_ratio {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsFiniteMeasure μ] {E B : Set Ω} (hE : MeasurableSet E) (hB : MeasurableSet B)
    (f g : Ω → ℝ) (same : ∀ x ∈ E \ B, f x = g x)
    (hf : Integrable (fun x => (f x - 1/4)^2) μ)
    (hg : Integrable (fun x => (g x + 1/4)^2) μ)
    {R s I p q c F : ℝ} (hs : 0 < s) (hi : 0 ≤ I) (hc : c ≤ 1)
    (mass : c*F ≤ I) (hlo : p ≤ μ.real E) (hhi : μ.real B ≤ q) (hp : q ≤ p)
    (rf : s * (∫ x, (f x - 1/4)^2 ∂μ) ≤ R)
    (rg : s * (∫ x, (g x + 1/4)^2 ∂μ) ≤ R) :
    (p-q)*c/16 * (1+F) ≤ R / (s/(1+I)) := by
  apply matching hs hi hc mass (sub_nonneg.mpr hp)
  have h := clean_event μ hE hB f g same hf hg
  have he := mul_le_mul_of_nonneg_left h hs.le
  have h1 := mul_le_mul_of_nonneg_left (sub_le_sub hlo hhi) hs.le
  linarith

/-- Thin a divergent sequence to one fixed family of separated intervals.
    eps j can be 2^(-j). This handles arbitrary prescribed schedules after
    restricting to a subsequence on which the penalty tends to infinity. -/
theorem thin {r n F eps : ℕ → ℝ}
    (hr : Tendsto r atTop (nhds 0)) (hp : ∀ i, 0 < r i)
    (hn : ∀ i, 0 < n i) (he : ∀ j, 0 < eps j)
    (hF : Tendsto F atTop atTop) :
    ∃ u : ℕ → ℕ, StrictMono u ∧ r (u 0) < 1/4 ∧
      ∀ j, r (u (j+1)) < r (u j)/4 ∧
        n (u j) * r (u (j+1)) < eps j ∧ (j:ℝ) < F (u (j+1)) := by
  have step : ∀ j i : ℕ, ∃ k : ℕ, i < k ∧ r k < r i/4 ∧
      n i * r k < eps j ∧ (j:ℝ) < F k := by
    intro j i
    have ev : ∀ᶠ k in atTop, i < k ∧ r k < r i/4 ∧
        n i * r k < eps j ∧ (j:ℝ) < F k := by
      filter_upwards [eventually_gt_atTop i,
        hr.eventually (gt_mem_nhds (div_pos (hp i) (by norm_num : (0:ℝ) < 4))),
        hr.eventually (gt_mem_nhds (div_pos (he j) (hn i))),
        hF.eventually (eventually_gt_atTop (j:ℝ))] with k h1 h2 h3 h4
      exact ⟨h1,h2,(lt_div_iff₀' (hn i)).mp h3,h4⟩
    exact ev.exists
  choose nxt spec using step
  obtain ⟨i, hi⟩ := (hr.eventually (gt_mem_nhds (by norm_num : (0:ℝ) < 1/4))).exists
  let u : ℕ → ℕ := Nat.rec i nxt
  exact ⟨u, strictMono_nat_of_lt_succ (fun j => (spec j (u j)).1), hi,
    fun j => (spec j (u j)).2⟩

/-- Asymptotic consequence of the finite clean-event bound.
    P is the limiting cutoff probability and q the contamination bound. -/
theorem asymptotic {R I F p q : ℕ → ℝ} {s P c : ℝ}
    (hs : 0 < s) (hc : 0 < c) (hc1 : c ≤ 1) (hP : 0 < P)
    (hp : Tendsto p atTop (nhds P)) (hq : Tendsto q atTop (nhds 0))
    (hF : Tendsto F atTop atTop)
    (hi : ∀ j, 0 ≤ I j) (mass : ∀ j, c * F j ≤ I j)
    (risk : ∀ j, s*(p j-q j)/16 ≤ R j) :
    Tendsto (fun j => s/(1+I j)) atTop (nhds 0) ∧
    ∀ᶠ j in atTop, s*P/32 ≤ R j ∧
      P*c/32 * (1+F j) ≤ R j / (s/(1+I j)) := by
  have hI : Tendsto (fun j => 1+I j) atTop atTop := by
    refine tendsto_atTop_mono (fun j => (mass j).trans (by linarith))
      (hF.const_mul_atTop hc)
  refine ⟨tendsto_const_nhds.div_atTop hI, ?_⟩
  filter_upwards [(hp.sub hq).eventually
    (lt_mem_nhds (show P/2 < P-0 by linarith)), hF.eventually (eventually_ge_atTop 0)]
    with j hj hfj
  change P/2 < p j - q j at hj
  have h := matching hs (hi j) hc1 (mass j) (by linarith : 0 ≤ p j-q j) (risk j)
  constructor
  · linarith [mul_le_mul_of_nonneg_left hj.le hs.le, risk j]
  · apply le_trans _ h
    apply mul_le_mul_of_nonneg_right _ (by linarith)
    linarith [mul_le_mul_of_nonneg_right hj.le hc.le]


/-- In the gap between consecutive tents every feature must vanish.
    This statement quantifies over one fixed infinite collection of intervals. -/
theorem gap {r w : ℕ → ℝ} (hr : Antitone r) (hw : ∀ i, 0 ≤ w i)
    (sep : ∀ i, r (i+1) ≤ r i - w i)
    (j : ℕ) {x : ℝ} (lo : r (j+1) ≤ x) (hi : x ≤ r j - w j) :
    ∀ i, x ∉ Set.Ioo (r i - w i) (r i) := by
  intro i h
  rcases lt_trichotomy i j with hlt | rfl | hgt
  · exact (not_lt_of_ge (hi.trans ((sub_le_self _ (hw j)).trans ((hr (show i+1 ≤ j by omega)).trans (sep i))))) h.1
  · exact (not_lt_of_ge hi) h.1
  · exact (not_lt_of_ge ((hr (show j+1 ≤ i by omega)).trans lo)) h.2

end Retention
#print axioms Retention.upper_half
#print axioms Retention.schedule
#print axioms Retention.below_half
#print axioms Retention.tent
#print axioms Retention.clean_event
#print axioms Retention.matching
#print axioms Retention.gap

#print axioms Retention.translate
#print axioms Retention.sharp_iff
#print axioms Retention.coupled_ratio

#print axioms Retention.thin

#print axioms Retention.asymptotic
