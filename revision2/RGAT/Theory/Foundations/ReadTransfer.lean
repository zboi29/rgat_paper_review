import RGAT.Theory.Foundations.Bridge
import RGAT.Theory.Foundations.Diffusion

/-! S4 of the revised supplement. An entrywise perturbation controls a
whole Gibbs read without incurring a factor for the number of retained keys.
The dual test function is fixed at the endpoints, so one simultaneous
mean-value point suffices for the entire row. -/

namespace RGAT.Theory.Foundations.ReadTransfer
open RGAT.Theory.Foundations.Prerequisites.Gibbs
open Finset

variable {I : Type} [Fintype I] [Nonempty I]

/-- Absolute deviation is bounded by the radius of any interval containing
the logits' directional increments. The finite distribution may have ties.
helper-proof
Ledger: Theory.Foundations.ReadTransfer.deviation
Paper: docs/tex/si_rgat_paper.tex#thm:bridge
-/
theorem deviation (x d : I → ℝ) {B : ℝ} (h : ∀ j, |d j| ≤ B) :
    ∑ j, mass x j * |d j - ∑ k, mass x k * d k| ≤ B := by
  let μ := ∑ k, mass x k * d k
  let z := ∑ j, mass x j * |d j - μ|
  have hb := (abs_nonneg _).trans (h (Classical.arbitrary I))
  have hv : ∑ j, mass x j * (d j - μ)^2 ≤ B^2 := by
    calc
      _ = ∑ j, (mass x j * d j^2 - mass x j * d j * (2 * μ) + mass x j * μ^2) :=
        sum_congr rfl fun j _ => by ring
      _ = ∑ j, mass x j * d j^2 - μ^2 := by
        rw [sum_add_distrib, sum_sub_distrib, ← sum_mul, ← sum_mul, sum_mass]
        unfold μ
        ring
      _ ≤ ∑ j, mass x j * B^2 := by
        apply le_trans (sub_le_self _ (sq_nonneg _))
        exact sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (by
          simpa using pow_le_pow_left₀ (abs_nonneg _) (h j) 2) (mass_pos _ _).le
      _ = _ := by rw [← sum_mul, sum_mass, one_mul]
  have hd : z^2 ≤ ∑ j, mass x j * (d j - μ)^2 := by
    have aux : 0 ≤ ∑ j, mass x j * (|d j - μ| - z)^2 :=
      sum_nonneg fun j _ => mul_nonneg (mass_pos _ _).le (sq_nonneg _)
    have eq : ∑ j, mass x j * (|d j - μ| - z)^2 =
        ∑ j, (mass x j * (d j - μ)^2 - mass x j * |d j - μ| * (2*z) + mass x j * z^2) := by
      apply sum_congr rfl
      intro j _
      rw [sub_sq, sq_abs]
      ring
    rw [eq, sum_add_distrib, sum_sub_distrib, ← sum_mul, ← sum_mul, sum_mass] at aux
    unfold z at *
    linarith
  change z ≤ B
  nlinarith [hd.trans hv]

/-- The ℓ∞ to ℓ1 norm of the Gibbs row derivative is at most one.
A sign probe turns a path derivative bound into a global finite difference.
helper-proof
Ledger: Theory.Foundations.ReadTransfer.row_l1
Paper: docs/tex/si_rgat_paper.tex#thm:bridge
-/
theorem row_l1 (x y : I → ℝ) {B : ℝ} (h : ∀ j, |y j - x j| ≤ B) :
    ∑ j, |mass y j - mass x j| ≤ B := by
  let d j := y j - x j
  let s (t : ℝ) j := x j + t * d j
  let b j : ℝ := if mass x j ≤ mass y j then 1 else -1
  let F (t : ℝ) := ∑ j, b j * mass (s t) j
  let μ (t : ℝ) := ∑ j, mass (s t) j * d j
  let D (t : ℝ) := ∑ j, b j * (mass (s t) j * (d j - μ t))
  have deriv (t : ℝ) : HasDerivAt F (D t) t := by
    apply HasDerivAt.fun_sum
    intro i _
    have hs (j : I) : HasDerivAt (fun a => s a j) (d j) t := by
      simpa [s] using ((hasDerivAt_id' t).mul_const (d j)).const_add (x j)
    have hexp := (log_path s d hs i).exp
    simp only [Real.exp_log (mass_pos _ _)] at hexp
    exact hexp.const_mul (b i)
  obtain ⟨t,_,ht⟩ := exists_hasDerivAt_eq_slope F D zero_lt_one
    (continuous_iff_continuousAt.mpr fun a => (deriv a).continuousAt).continuousOn
    (fun a _ => deriv a)
  have bound : D t ≤ B := by
    apply le_trans _ (deviation (s t) d h)
    apply sum_le_sum
    intro i _
    have hμ : |b i| = 1 := by simp [b]; split <;> simp
    refine le_trans (le_abs_self _) ?_
    rw [abs_mul, hμ, one_mul, abs_mul, abs_of_pos (mass_pos _ _)]
  have h0 : s 0 = x := by ext i; simp [s]
  have h1 : s 1 = y := by ext i; simp [s,d]
  rw [ht] at bound
  simp only [F,h0,h1,sub_zero,div_one,← sum_sub_distrib] at bound
  apply le_trans _ bound
  apply sum_le_sum
  intro j _
  rw [← mul_sub]
  dsimp [b]
  split
  · rename_i hle
    rw [abs_of_nonneg (sub_nonneg.mpr hle), one_mul]
  · rename_i hle
    rw [abs_of_neg (sub_neg.mpr (lt_of_not_ge hle)), neg_one_mul]

/-- The row bound controls vector-valued output in every real normed space.
No Hilbert assumption, fixed dimension or uniform cardinality is needed.
helper-proof
Ledger: Theory.Foundations.ReadTransfer.read_stability
Paper: docs/tex/si_rgat_paper.tex#thm:bridge
-/
theorem read_stability {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (x y : I → ℝ) (v : I → V) {B r : ℝ} (h : ∀ j, |y j - x j| ≤ B)
    (hv : ∀ j, ‖v j‖ ≤ r) :
    ‖Diffusion.read y v - Diffusion.read x v‖ ≤ B*r := by
  have hr := (norm_nonneg _).trans (hv (Classical.arbitrary I))
  rw [Diffusion.read, Diffusion.read, ← sum_sub_distrib]
  refine le_trans ?_ (mul_le_mul_of_nonneg_right (row_l1 x y h) hr)
  rw [sum_mul]
  apply le_trans (norm_sum_le _ _)
  apply sum_le_sum
  intro i _
  rw [← sub_smul, norm_smul, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left (hv i) (abs_nonneg _)

/-- S4 and S8 separate geometric logit error from local support loss.
The discarded mass belongs to the perturbed row used for truncation.

helper-proof
Ledger: Theory.Foundations.ReadTransfer.sparse_transfer
Paper: docs/tex/si_rgat_paper.tex#cor:trunc-bound
-/
theorem sparse_transfer [DecidableEq I] {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (x y : I → ℝ) (v : I → V) {B r : ℝ} (h : ∀ j, |y j - x j| ≤ B)
    (hv : ∀ j, ‖v j‖ ≤ r) (a : Finset I) :
    ‖Diffusion.read y v - Diffusion.conditional (mass x) v a‖ ≤
        B*r + 2*r*(1 - ∑ i ∈ a, mass x i) := by
  refine le_trans ?_ (add_le_add (read_stability x y v h hv)
    (Diffusion.truncation_bound x v r hv a))
  simpa only [dist_eq_norm] using
    dist_triangle (Diffusion.read y v) (Diffusion.read x v) (Diffusion.conditional (mass x) v a)

variable {U : Type} {V : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
  [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- The midpoint of the geometric score interval removes four units of
artificial score error before applying either probability or value stability.
helper-proof
Ledger: Theory.Foundations.ReadTransfer.centered
Paper: docs/tex/rgat_paper.tex#thm:bridge
-/
theorem centered {ε τ τ₀ : ℝ} (q k : U) (hq : ‖q‖ ≤ ε) (hk : ‖k‖ ≤ ε)
    (ht : 0 < τ₀) (ht' : τ₀ ≤ τ) :
    |(-Bridge.distance q k^2 / (2*τ) + 4*ε^2/τ) - inner ℝ q k / τ| ≤ 5 * ε^2 / τ₀ := by
  have hτ := ht.trans_le ht'
  have hi := abs_le.mp ((abs_real_inner_le_norm q k).trans
    (mul_le_mul hq hk (norm_nonneg _) ((norm_nonneg _).trans hq)))
  have hd : 0 ≤ Bridge.distance q k := mul_nonneg (by norm_num) (Real.arccos_nonneg _)
  have hu : Bridge.distance q k ≤ 4*ε := by
    rw [Bridge.distance]
    linarith [Bridge.angularBound q k, hk]
  apply le_trans _ (div_le_div_of_nonneg_left (by positivity : 0 ≤ 5*ε^2) ht ht')
  rw [abs_le]
  constructor <;> field_simp <;> linarith [pow_le_pow_left₀ hd hu 2, sq_nonneg (Bridge.distance q k)]

omit [Nonempty I] in
/-- The centered estimate controls each probability at half the score radius.
paper-proof
Ledger: Theory.Foundations.ReadTransfer.coordinate
Paper: docs/tex/rgat_paper.tex#thm:bridge
-/
theorem coordinate {ε τ τ₀ : ℝ} (q : U) (k : I → U) (hq : ‖q‖ ≤ ε)
    (hk : ∀ i, ‖k i‖ ≤ ε) (ht : 0 < τ₀) (ht' : τ₀ ≤ τ) (i : I) :
    |mass (fun j => -Bridge.distance q (k j)^2 / (2*τ)) i -
      mass (fun j => inner ℝ q (k j) / τ) i| ≤ 5 / (2*τ₀) * ε^2 := by
  rw [← Bridge.rowShift (fun j => -Bridge.distance q (k j)^2 / (2*τ)) (4*ε^2/τ) i,
    show 5 / (2*τ₀) * ε^2 = (5 * ε^2 / τ₀) / 2 by ring]
  exact Bridge.softmaxStable _ _ i fun j => centered q (k j) hq (hk j) ht ht'

/-- Recenter the geometric logit interval before estimating the full read.
This reduces the unshifted S4 constant from nine to five.

helper-proof
Ledger: Theory.Foundations.ReadTransfer.matched
Paper: docs/tex/si_rgat_paper.tex#thm:bridge
-/
theorem matched {ε τ τ₀ r : ℝ} (q : U) (k : I → U) (v : I → V)
    (hq : ‖q‖ ≤ ε) (hk : ∀ i, ‖k i‖ ≤ ε) (ht : 0 < τ₀) (ht' : τ₀ ≤ τ)
    (hv : ∀ i, ‖v i‖ ≤ r) :
    ‖Diffusion.read (fun i => -Bridge.distance q (k i)^2 / (2*τ)) v -
      Diffusion.read (fun i => inner ℝ q (k i) / τ) v‖ ≤ 5 * ε^2 / τ₀ * r := by
  let y := fun i => -Bridge.distance q (k i)^2 / (2*τ)
  have shift : Diffusion.read (fun i => y i + 4*ε^2/τ) v = Diffusion.read y v := by
    simp only [Diffusion.read, Bridge.rowShift y (4*ε^2/τ)]
  rw [← shift]
  exact read_stability _ _ v (fun i => centered q (k i) hq (hk i) ht ht') hv

/-- The calibrated order-four mass estimate transfers to the full read
without a width factor. The query term is a row translation.

helper-proof
Ledger: Theory.Foundations.ReadTransfer.calibrated
Paper: docs/tex/si_rgat_paper.tex#thm:bridge
-/
theorem calibrated {ε τ r : ℝ} (q : U) (k : I → U) (v : I → V)
    (hq : ‖q‖ ≤ ε) (hk : ∀ i, ‖k i‖ ≤ ε) (ht : 0 < τ) (hv : ∀ i, ‖v i‖ ≤ r) :
    ‖Diffusion.read (fun i => -Bridge.distance q (k i)^2 / (2*(4*τ)) + ‖k i‖^2/(2*τ)) v -
      Diffusion.read (fun i => inner ℝ q (k i) / τ) v‖ ≤ 8 * ε^4 / τ * r := by
  let x := fun i => inner ℝ q (k i) / τ
  have shift : Diffusion.read (fun i => x i + -‖q‖^2/(2*τ)) v = Diffusion.read x v := by
    simp only [Diffusion.read, Bridge.rowShift x (-‖q‖^2/(2*τ))]
  rw [← shift]
  refine read_stability _ _ v (fun i => ?_) hv
  dsimp only [x]
  rw [show -Bridge.distance q (k i)^2 / (2*(4*τ)) + ‖k i‖^2/(2*τ) -
      (inner ℝ q (k i) / τ + -‖q‖^2/(2*τ)) =
      -(Bridge.distance q (k i)^2 - 4*‖q-k i‖^2)/(8*τ) by rw [norm_sub_sq_real]; ring]
  rw [abs_div, abs_neg, abs_of_pos (by positivity : 0 < 8*τ)]
  exact (div_le_div_of_nonneg_right (Bridge.uniformAngle q (k i) hq (hk i))
    (by positivity : 0 ≤ 8*τ)).trans_eq (by ring)

/-- A common key norm removes the calibration bias for the entire read.

helper-proof
Ledger: Theory.Foundations.ReadTransfer.equal_norm
Paper: docs/tex/si_rgat_paper.tex#thm:bridge
-/
theorem equal_norm {ε τ r c : ℝ} (q : U) (k : I → U) (v : I → V)
    (hq : ‖q‖ ≤ ε) (hk : ∀ i, ‖k i‖ ≤ ε) (ht : 0 < τ) (hv : ∀ i, ‖v i‖ ≤ r)
    (same : ∀ i, ‖k i‖^2 = c) :
    ‖Diffusion.read (fun i => -Bridge.distance q (k i)^2 / (2*(4*τ))) v -
      Diffusion.read (fun i => inner ℝ q (k i) / τ) v‖ ≤ 8 * ε^4 / τ * r := by
  simpa only [Diffusion.read, same,
    Bridge.rowShift (fun i => -Bridge.distance q (k i)^2 / (2*(4*τ))) (c/(2*τ))]
      using calibrated q k v hq hk ht hv

end RGAT.Theory.Foundations.ReadTransfer
