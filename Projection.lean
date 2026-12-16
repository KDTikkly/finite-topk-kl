import Std

/- Algebraic core of the relative top-k update. No transcendental axioms.
A row stores the teacher's unnormalized tail score x and the nonnegative
amount d by which that token's student logit is lowered. -/
open Lean.Grind
namespace RelativeTopK
variable {R : Type} [CommRing R] [LE R] [LT R]
  [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R]

def cost (xs : List (R × R)) : R :=
  match xs with
  | [] => 0
  | (x,d) :: rest => x * d + cost rest

def clipped (xs : List (R × R)) : R :=
  match xs with
  | [] => 0
  | (_,d) :: rest => d + clipped rest

theorem cost_le_cap (b : R) (xs : List (R × R))
    (ok : ∀ r ∈ xs, r.1 ≤ b ∧ 0 ≤ r.2) :
    cost xs ≤ b * clipped xs := by
  induction xs with
  | nil => simp only [cost, clipped, Semiring.mul_zero]; grind
  | cons r rest ih =>
    obtain ⟨x,d⟩ := r
    have hx : x ≤ b ∧ 0 ≤ d := ok (x,d) (by simp)
    have prod := OrderedRing.mul_le_mul_of_nonneg_right hx.1 hx.2
    have recBound := ih (fun r hr => ok r (by simp [hr]))
    simp only [cost, clipped, Semiring.left_distrib]
    grind

-- For head gain level - h the raw expected logit change is nonnegative.
theorem raw_gain (b h level : R) (xs : List (R × R))
    (ok : ∀ r ∈ xs, r.1 ≤ b ∧ 0 ≤ r.2)
    (balance : level = h + b * clipped xs) :
    0 ≤ level - h - cost xs := by
  have := cost_le_cap b xs ok
  grind

-- The certificate in the earlier paper: a threshold choice minimizes a
-- linear-fractional expectation. Each triple holds candidate, rival and
-- centered change (delta - lambda). Caps may vary by token.
def advantage (xs : List (R × R × R)) : R :=
  match xs with
  | [] => 0
  | (x,y,d) :: rest => (y - x) * d + advantage rest

theorem threshold_minimizes (xs : List (R × R × R))
    (ok : ∀ r ∈ xs, (0 ≤ r.2.2 ∧ r.1 ≤ r.2.1) ∨
                     (r.2.2 ≤ 0 ∧ r.2.1 ≤ r.1)) :
    0 ≤ advantage xs := by
  induction xs with
  | nil => simp only [advantage]; grind
  | cons r rest ih =>
    obtain ⟨x,y,d⟩ := r
    have hx : (0 ≤ d ∧ x ≤ y) ∨ (d ≤ 0 ∧ y ≤ x) := ok (x,y,d) (by simp)
    have recBound := ih (fun r hr => ok r (by simp [hr]))
    have hs : 0 ≤ (y - x) * d := by
      cases hx with
      | inl hp => exact OrderedRing.mul_nonneg (by grind) hp.1
      | inr hn => exact OrderedRing.mul_nonneg_of_nonpos_of_nonpos (by grind) hn.1
    simp only [advantage]
    grind


-- Newton update from the current active set. The selected linear terms
-- underestimate the sum of positive parts at every trial level.
variable [DecidableLE R]

def excess (v : List R) (t : R) : R :=
  match v with
  | [] => 0
  | x :: xs => (if x ≤ t then 0 else x - t) + excess xs t

def linearPart (v : List R) (base t : R) : R :=
  match v with
  | [] => 0
  | x :: xs => (if x ≤ base then 0 else x - t) + linearPart xs base t

theorem step_bounds (v : List R) (base t : R) :
    linearPart v base t ≤ excess v t := by
  induction v with
  | nil => simp only [linearPart, excess]; grind
  | cons x xs ih =>
    simp only [linearPart, excess]
    split <;> split <;> grind

theorem linear_decreasing (v : List R) (base lo hi : R) (ord : lo ≤ hi) :
    linearPart v base hi ≤ linearPart v base lo := by
  induction v with
  | nil => simp only [linearPart]; grind
  | cons x xs ih =>
    simp only [linearPart]
    split <;> grind

omit [LT R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R] in theorem exact_at_base (v : List R) (base : R) :
    linearPart v base base = excess v base := by
  induction v with
  | nil => rfl
  | cons x xs ih => simp only [linearPart, excess, ih]

theorem monotone_step (v : List R) (b h base next root : R)
    (hb : 0 ≤ b)
    (start : base ≤ h + b * excess v base)
    (step : next = h + b * linearPart v base next)
    (solution : root = h + b * excess v root) :
    base ≤ next ∧ next ≤ root ∧ next ≤ h + b * excess v next := by
  have nextBound := OrderedRing.mul_le_mul_of_nonneg_left (step_bounds v base next) hb
  have rootBound := OrderedRing.mul_le_mul_of_nonneg_left (step_bounds v base root) hb
  have eqBase := exact_at_base v base
  constructor
  · by_cases bad : next ≤ base
    · have := OrderedRing.mul_le_mul_of_nonneg_left (linear_decreasing v base next base bad) hb
      grind
    · grind
  · by_cases bad : root ≤ next
    · have := OrderedRing.mul_le_mul_of_nonneg_left (linear_decreasing v base root next bad) hb
      grind
    · grind

end RelativeTopK
