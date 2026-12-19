import Mathlib.Algebra.Quaternion
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic.Linarith
import RGAT.Theory.Foundations.Prerequisites.Composition
import Mathlib.Tactic.GCongr

/-! Depth accumulation in the revised article and SI S12–S14.
The BCH input is a *two-point* estimate with a factor of each argument.
A pure cubic bound in the older accumulated argument cannot be summed in
depth at this order. B denotes HALF the bracket throughout. -/

namespace RGAT.Theory.Foundations.Depth
open Finset

/-- The commutator of two imaginary quaternions is twice the vector cross
product. Thus the half-bracket in the degree-two BCH term equals one cross
product in this chart, unlike the rotation-vector chart.
Paper: docs/tex/si_rgat_paper.tex#prop:bracket-scale
Strengthening: v2 bracket-scale Theory.Foundations.Depth.ij_witness
paper-proof
Ledger: Theory.Foundations.Depth.bracket_scale
-/
theorem bracket_scale (a b c d e f : ℝ) :
    let u : Quaternion ℝ := ⟨0,a,b,c⟩
    let v : Quaternion ℝ := ⟨0,d,e,f⟩
    u*v - v*u = ⟨0, 2*(b*f-c*e), 2*(c*d-a*f), 2*(a*e-b*d)⟩ := by
  intro u v
  ext <;> simp [u,v] <;> ring

variable {V : Type*} [NormedAddCommGroup V]

/--
Control the local remainder R(s,t) along the rectangle (sx,ty) using
a third derivative bound along radial segments of its mixed derivative.
Here X = ‖x‖ and Y = ‖y‖. A zero mixed jet at the origin and the two
axis conditions permit three independent mean-value estimates. No
uniform Lipschitz bound on R itself is assumed.
Paper: docs/tex/si_rgat_paper.tex#lem:iter-bch
helper-proof
Ledger: Theory.Foundations.Depth.mixed_remainder
-/
theorem mixed_remainder [NormedSpace ℝ V] (R D M : ℝ → ℝ → V) (T : ℝ → ℝ → ℝ → V) (C X Y : ℝ)
    (hR : R 0 1 = 0) (hD : ∀ s ∈ Set.Icc (0:ℝ) 1, D s 0 = 0)
    (hM : M 0 0 = 0)
    (ds : ∀ s ∈ Set.Icc (0:ℝ) 1, HasDerivAt (fun a => R a 1) (D s 1) s)
    (dt : ∀ s ∈ Set.Icc (0:ℝ) 1, ∀ t ∈ Set.Icc (0:ℝ) 1, HasDerivAt (D s) (M s t) t)
    (dr : ∀ s ∈ Set.Icc (0:ℝ) 1, ∀ t ∈ Set.Icc (0:ℝ) 1, ∀ r ∈ Set.Icc (0:ℝ) 1,
      HasDerivAt (fun a => M (a*s) (a*t)) (T s t r) r)
    (bound : ∀ s ∈ Set.Icc (0:ℝ) 1, ∀ t ∈ Set.Icc (0:ℝ) 1, ∀ r ∈ Set.Ico (0:ℝ) 1,
      ‖T s t r‖ ≤ C * X * Y * (X+Y)) :
    ‖R 1 1‖ ≤ C * X * Y * (X+Y) := by
  have hm (s : ℝ) (hs : s ∈ Set.Icc (0:ℝ) 1) (t : ℝ) (ht : t ∈ Set.Icc (0:ℝ) 1) :
      ‖M s t‖ ≤ C * X * Y * (X+Y) := by
    have h := norm_image_sub_le_of_norm_deriv_le_segment_01'
      (fun r hr => (dr s hs t ht r hr).hasDerivWithinAt) (bound s hs t ht)
    simpa only [one_mul, zero_mul, hM, sub_zero] using h
  have hd (s : ℝ) (hs : s ∈ Set.Ico (0:ℝ) 1) : ‖D s 1‖ ≤ C * X * Y * (X+Y) := by
    have hsc : s ∈ Set.Icc (0:ℝ) 1 := ⟨hs.1,hs.2.le⟩
    have h := norm_image_sub_le_of_norm_deriv_le_segment_01'
      (fun t ht => (dt s hsc t ht).hasDerivWithinAt) (fun t ht => hm s hsc t ⟨ht.1,ht.2.le⟩)
    simpa only [hD s hsc, sub_zero] using h
  have h := norm_image_sub_le_of_norm_deriv_le_segment_01'
    (fun s hs => (ds s hs).hasDerivWithinAt) hd
  simpa only [hR, sub_zero] using h

/--
The second-order coefficient of ordered products is
exactly the commutator sum after subtracting the square of the linear term.
Paper: docs/tex/si_rgat_paper.tex#lem:iter-bch
helper-proof
Ledger: Theory.Foundations.Depth.ordered_jet
-/
theorem ordered_jet {A : Type*} [Ring A] (u : ℕ → A) (L : ℕ) :
    (∑ j ∈ range L, (u j * u j + 2 * ((∑ i ∈ range j, u i) * u j))) -
      (∑ j ∈ range L, u j) * (∑ j ∈ range L, u j) =
      ∑ j ∈ range L, ∑ i ∈ range j, (u i * u j - u j * u i) :=
  RGAT.Theory.Foundations.Prerequisites.Composition.bch_quadratic u L

/--
A chart of radius ρ remains valid through the entire
product by subadditivity of principal distance.
Paper: docs/tex/si_rgat_paper.tex#lem:iter-bch
helper-proof
Ledger: Theory.Foundations.Depth.bootstrap
-/
theorem bootstrap (w u : ℕ → V) (L : ℕ) {ε ρ : ℝ} (he : 0 ≤ ε)
    (small : (L : ℝ) * ε ≤ ρ) (hw : w 0 = 0) (hu : ∀ i < L, ‖u i‖ ≤ ε)
    (step : ∀ i < L, ‖w i‖ + ‖u i‖ ≤ ρ → ‖w (i+1)‖ ≤ ‖w i‖ + ‖u i‖) :
    (∀ i ≤ L, ‖w i‖ ≤ (i : ℝ) * ε) ∧ (∀ i < L, ‖w i‖ + ‖u i‖ ≤ ρ) := by
  have go (i : ℕ) (hi : i < L) (h : ‖w i‖ ≤ (i : ℝ) * ε) :
      ‖w i‖ + ‖u i‖ ≤ ((i+1 : ℕ) : ℝ) * ε ∧ ((i+1 : ℕ) : ℝ) * ε ≤ ρ := by
    constructor
    · push_cast
      linarith [hu i hi]
    exact le_trans (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hi) he) small
  have bound : ∀ i ≤ L, ‖w i‖ ≤ (i : ℝ) * ε := by
    intro i
    induction i with
    | zero => simp [hw]
    | succ i ih =>
      intro hi
      obtain ⟨h,h'⟩ := go i hi (ih (Nat.le_of_succ_le hi))
      exact (step i hi (h.trans h')).trans h
  exact ⟨bound, fun i hi => by
    obtain ⟨h,h'⟩ := go i hi (bound i hi.le)
    exact h.trans h'⟩

/--
A uniformly bounded increment charges at most once per layer.
Paper: docs/tex/si_rgat_paper.tex#lem:iter-bch
helper-proof
Ledger: Theory.Foundations.Depth.telescope
-/
theorem telescope (f : ℕ → V) (L : ℕ) {D : ℝ} (h0 : f 0 = 0)
    (h : ∀ i < L, ‖f (i+1) - f i‖ ≤ D) :
    ∀ i ≤ L, ‖f i‖ ≤ (i : ℝ) * D := by
  intro i
  induction i with
  | zero => simp [h0]
  | succ i ih =>
    intro hi
    have ha := norm_add_le (f (i+1) - f i) (f i)
    rw [sub_add_cancel] at ha
    push_cast
    linarith [ih (Nat.le_of_succ_le hi), h i hi]

variable [NormedSpace ℝ V]

/-- S13. Sum the individual half-bracket estimates over the exact number
of ordered pairs. Commuting generators need not saturate this upper bound.
helper-proof
Ledger: Theory.Foundations.Depth.commutator_bound
Paper: docs/tex/si_rgat_paper.tex#thm:depth-curv
Paper: docs/tex/rgat_paper.tex#thm:depth-curv
-/
theorem commutator_bound (u : ℕ → V) (B : V →ₗ[ℝ] V →ₗ[ℝ] V) (L : ℕ)
    {ε K : ℝ} (hk : 0 ≤ K) (hu : ∀ i < L, ‖u i‖ ≤ ε)
    (br : ∀ x y, ‖B x y‖ ≤ K * ‖x‖ * ‖y‖) :
    ‖∑ j ∈ range L, ∑ i ∈ range j, B (u i) (u j)‖ ≤ (L.choose 2 : ℝ) * (K * ε^2) := by
  have pairs : (∑ j ∈ range L, (j : ℝ)) = (L.choose 2 : ℝ) := by
    rw [← Nat.cast_sum, RGAT.Theory.Foundations.Prerequisites.Composition.commutator_pairs]
  rw [← pairs, Finset.sum_mul]
  apply (norm_sum_le _ _).trans
  apply sum_le_sum
  intro j hj
  have hj' := mem_range.mp hj
  calc
    _ ≤ ∑ i ∈ range j, ‖B (u i) (u j)‖ := norm_sum_le _ _
    _ ≤ ∑ _i ∈ range j, K * ε^2 := by
      apply sum_le_sum
      intro i hi
      have hi' := hu i ((mem_range.mp hi).trans hj')
      have h := hu j hj'
      apply (br _ _).trans
      rw [sq, ← mul_assoc]
      exact mul_le_mul (mul_le_mul_of_nonneg_left hi' hk) h (norm_nonneg _)
        (mul_nonneg hk ((norm_nonneg _).trans h))
    _ = _ := by simp

/-- S12 and S13. Work in a principal chart with a local mixed third-order
remainder and a bounded bilinear half-bracket. The same radius and constants
work for all prefix lengths. The two error estimates are uniform in depth.
Paper: docs/tex/si_rgat_paper.tex#lem:iter-bch
Paper: docs/tex/si_rgat_paper.tex#thm:depth-curv
paper-proof
Ledger: Theory.Foundations.Depth.accumulation
-/
theorem accumulation (w u : ℕ → V) (B : V →ₗ[ℝ] V →ₗ[ℝ] V) (L : ℕ)
    {ε ρ K C : ℝ} (he : 0 ≤ ε) (hk : 0 ≤ K) (hc : 0 ≤ C)
    (small : (L : ℝ) * ε ≤ ρ) (unit : (L : ℝ) * ε ≤ 1)
    (hw : w 0 = 0) (hu : ∀ i < L, ‖u i‖ ≤ ε)
    (step : ∀ i < L, ‖w i‖ + ‖u i‖ ≤ ρ → ‖w (i+1)‖ ≤ ‖w i‖ + ‖u i‖)
    (br : ∀ x y, ‖B x y‖ ≤ K * ‖x‖ * ‖y‖)
    (localBCH : ∀ i < L, ‖w i‖ + ‖u i‖ ≤ ρ →
      ‖w (i+1) - w i - u i - B (w i) (u i)‖ ≤ C * ‖w i‖ * ‖u i‖ * (‖w i‖ + ‖u i‖)) :
    ‖w L - ∑ i ∈ range L, u i‖ ≤ (K + 2*C) * (L * ε)^2 ∧
    ‖w L - (∑ i ∈ range L, u i) - ∑ j ∈ range L, ∑ i ∈ range j, B (u i) (u j)‖ ≤
      (K*(K+2*C) + 2*C) * (L * ε)^3 := by
  obtain ⟨bound,inside⟩ := bootstrap w u L he small hw hu step
  let R := (L : ℝ) * ε
  have hr : 0 ≤ R := by unfold R; positivity
  have upper (i : ℕ) (hi : i ≤ L) : ‖w i‖ ≤ R :=
    (bound i hi).trans (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hi) he)
  have mixed (i : ℕ) (hi : i < L) :
      ‖w (i+1) - w i - u i - B (w i) (u i)‖ ≤ 2*C*R^2*ε := by
    have hu' := hu i hi
    have hx := upper i hi.le
    have hs : ‖w i‖ + ‖u i‖ ≤ 2*R := by
      have h1 : ε ≤ R := by
        unfold R
        exact le_mul_of_one_le_left he (by exact_mod_cast Nat.succ_le_of_lt (Nat.zero_le i |>.trans_lt hi))
      linarith
    refine (localBCH i hi (inside i hi)).trans ?_
    calc
      _ ≤ C * R * ε * (2*R) := by gcongr
      _ = _ := by ring
  let d := fun n => w n - ∑ i ∈ range n, u i
  have first : ∀ i ≤ L, ‖d i‖ ≤ (i : ℝ) * ((K+2*C)*R*ε) := by
    apply telescope d L (by simp [d, hw])
    intro i hi
    have h : d (i+1) - d i =
        (w (i+1) - w i - u i - B (w i) (u i)) + B (w i) (u i) := by
      simp only [d, sum_range_succ]; abel
    rw [h]
    refine (norm_add_le _ _).trans ((add_le_add (mixed i hi) (br _ _)).trans ?_)
    calc
      _ ≤ 2*C*R*ε + K*R*ε := by
        have hsq : R^2 ≤ R := by nlinarith [show R ≤ 1 from unit]
        have hx := upper i hi.le
        have hy := hu i hi
        gcongr
      _ = _ := by ring
  have first' (i : ℕ) (hi : i ≤ L) : ‖d i‖ ≤ (K+2*C)*R^2 := by
    refine (first i hi).trans ?_
    calc
      _ ≤ (L : ℝ) * ((K+2*C)*R*ε) := by gcongr
      _ = _ := by unfold R; ring
  refine ⟨first' L le_rfl, ?_⟩
  let f := fun n => d n - ∑ j ∈ range n, ∑ i ∈ range j, B (u i) (u j)
  have second : ∀ i ≤ L, ‖f i‖ ≤ (i : ℝ) * ((K*(K+2*C)+2*C)*R^2*ε) := by
    apply telescope f L (by simp [f,d,hw])
    intro i hi
    have h : f (i+1) - f i =
        (w (i+1) - w i - u i - B (w i) (u i)) + B (d i) (u i) := by
      simp only [f,d, sum_range_succ, map_sub, map_sum, LinearMap.sub_apply, LinearMap.sum_apply]
      abel
    rw [h]
    refine (norm_add_le _ _).trans ((add_le_add (mixed i hi) (br _ _)).trans ?_)
    calc
      _ ≤ 2*C*R^2*ε + K*((K+2*C)*R^2)*ε := by
        have hx := first' i hi.le
        have hy := hu i hi
        gcongr
      _ = _ := by ring
  exact (second L le_rfl).trans_eq (by unfold R; ring)

/-- The principal generator exists by composing two chart points at a time.
The step law needs only local validity. Multiplication is ordered in a monoid,
so no commutation is used in obtaining the full exponential identity.
Paper: docs/tex/si_rgat_paper.tex#lem:iter-bch
Paper: docs/tex/si_rgat_paper.tex#thm:depth-curv
helper-proof
Ledger: Theory.Foundations.Depth.generator
-/
theorem generator {G : Type*} [Monoid G] (u : ℕ → V) (B : V →ₗ[ℝ] V →ₗ[ℝ] V)
    (exp : V → G) (combine : V → V → V) (L : ℕ)
    {ε ρ K C : ℝ} (he : 0 ≤ ε) (hk : 0 ≤ K) (hc : 0 ≤ C)
    (small : (L : ℝ) * ε ≤ ρ) (unit : (L : ℝ) * ε ≤ 1)
    (hu : ∀ i < L, ‖u i‖ ≤ ε) (h0 : exp 0 = 1)
    (br : ∀ x y, ‖B x y‖ ≤ K * ‖x‖ * ‖y‖)
    (chart : ∀ x y, ‖x‖ + ‖y‖ ≤ ρ →
      exp (combine x y) = exp x * exp y ∧ ‖combine x y‖ ≤ ‖x‖ + ‖y‖ ∧
      ‖combine x y - x - y - B x y‖ ≤ C * ‖x‖ * ‖y‖ * (‖x‖ + ‖y‖)) :
    ∃ z, exp z = ((List.range L).map fun i => exp (u i)).prod ∧
      ‖z - ∑ i ∈ range L, u i‖ ≤ (K + 2*C) * (L * ε)^2 ∧
      ‖z - (∑ i ∈ range L, u i) - ∑ j ∈ range L, ∑ i ∈ range j, B (u i) (u j)‖ ≤
        (K*(K+2*C) + 2*C) * (L * ε)^3 := by
  let w : ℕ → V := Nat.rec 0 (fun i z => combine z (u i))
  have step : ∀ i < L, ‖w i‖ + ‖u i‖ ≤ ρ → ‖w (i+1)‖ ≤ ‖w i‖ + ‖u i‖ :=
    fun i _ h => (chart (w i) (u i) h).2.1
  have inside := (bootstrap w u L he small rfl hu step).2
  refine ⟨w L, ?_, accumulation w u B L he hk hc small unit rfl hu step br
    (fun i _ h => (chart (w i) (u i) h).2.2)⟩
  suffices ∀ j ≤ L, exp (w j) = ((List.range j).map fun i => exp (u i)).prod from
    this L le_rfl
  intro j
  induction j with
  | zero => intro; exact h0
  | succ j ih =>
    intro hj
    change exp (combine (w j) (u j)) = _
    rw [(chart _ _ (inside j hj)).1, ih (Nat.le_of_succ_le hj)]
    simp [List.range_succ]

/-- S14. The error injected at a given layer is multiplied by the
Lipschitz product of its downstream suffix only. The uniform bound on these
products gives linear depth dependence, including constant-one suffixes.
Paper: docs/tex/si_rgat_paper.tex#cor:std-rotor
Strengthening: v2 depth-growth Theory.Foundations.Depth.expanding_stack
paper-proof
Ledger: Theory.Foundations.Depth.suffix_bound
-/
theorem suffix_bound (err lip : ℕ → ℝ) (L : ℕ) {δ M : ℝ} (hd : 0 ≤ δ)
    (hl : ∀ i, 0 ≤ lip i) (hz : err 0 = 0)
    (step : ∀ i < L, err (i+1) ≤ lip i * err i + δ)
    (suffix : ∀ i < L, (∏ j ∈ Ico (i+1) L, lip j) ≤ M) :
    err L ≤ L * (M * δ) := by
  have h : ∀ i ≤ L, (∏ j ∈ Ico i L, lip j) * err i ≤ i * (M * δ) := by
    intro i
    induction i with
    | zero => simp [hz]
    | succ i ih =>
      intro hi
      have hp := ih (Nat.le_of_succ_le hi)
      rw [prod_eq_prod_Ico_succ_bot hi lip] at hp
      have hn : 0 ≤ ∏ j ∈ Ico (i+1) L, lip j := prod_nonneg fun j _ => hl j
      push_cast
      linarith [mul_le_mul_of_nonneg_left (step i hi) hn,
        mul_le_mul_of_nonneg_right (suffix i hi) hd]
  simpa using h L le_rfl

end RGAT.Theory.Foundations.Depth
