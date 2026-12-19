import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp

/-! Finite normalization for SI S3–S5. The log derivative is taken along a real score path. -/

noncomputable section
namespace RGAT.Theory.Foundations.Prerequisites.Gibbs
open Real
variable {I : Type*} {t : ℝ} [Fintype I]

/-- Normalizer of a real logit vector.
helper-proof
paper-definition
Ledger: Theory.Foundations.Prerequisites.Gibbs.Z
Paper: docs/tex/si_rgat_paper.tex#thm:markov
-/
def Z (s : I → ℝ) := ∑ i, exp (s i)

/-- Gibbs mass on each key.
helper-proof
paper-definition
Ledger: Theory.Foundations.Prerequisites.Gibbs.mass
Paper: docs/tex/si_rgat_paper.tex#thm:markov
-/
def mass (s : I → ℝ) (i : I) := exp (s i) / Z s

variable [Nonempty I]

/-- Finite partition sums are strictly positive.
helper-proof
Ledger: Theory.Foundations.Prerequisites.Gibbs.Z_pos
Paper: docs/tex/si_rgat_paper.tex#thm:markov
-/
theorem Z_pos (s : I → ℝ) : 0 < Z s :=
  Finset.sum_pos (fun _ _ => exp_pos _) Finset.univ_nonempty

/-- Every finite Gibbs weight has positive mass.
helper-proof
Ledger: Theory.Foundations.Prerequisites.Gibbs.mass_pos
Paper: docs/tex/si_rgat_paper.tex#thm:markov
-/
theorem mass_pos (s : I → ℝ) (i : I) : 0 < mass s i :=
  div_pos (exp_pos _) (Z_pos _)

/-- Normalization for finite Gibbs mass.
helper-proof
Ledger: Theory.Foundations.Prerequisites.Gibbs.sum_mass
Paper: docs/tex/si_rgat_paper.tex#thm:markov
-/
theorem sum_mass (s : I → ℝ) : ∑ i, mass s i = 1 := by
  simp only [mass, ← Finset.sum_div]
  exact div_self (Z_pos _).ne'

/-- Log-partition derivative along any real differentiable score path.
helper-proof
Ledger: Theory.Foundations.Prerequisites.Gibbs.partition_path
Paper: docs/tex/si_rgat_paper.tex#thm:bridge
-/
theorem partition_path (s : ℝ → I → ℝ) (d : I → ℝ)
    (hs : ∀ i, HasDerivAt (fun x => s x i) (d i) t) :
    HasDerivAt (fun x => log (Z (s x))) (∑ i, mass (s t) i * d i) t := by
  have h : HasDerivAt (fun x => Z (s x)) (∑ i, exp (s t i) * d i) t :=
    HasDerivAt.fun_sum (u := Finset.univ) (fun i _ => (hs i).exp)
  convert h.log (Z_pos _).ne' using 1
  rw [Finset.sum_div]
  exact Finset.sum_congr rfl fun i _ => by unfold mass; ring

/-- Directional score is the centered directional logit.
helper-proof
Ledger: Theory.Foundations.Prerequisites.Gibbs.log_path
Paper: docs/tex/si_rgat_paper.tex#thm:bridge
-/
theorem log_path (s : ℝ → I → ℝ) (d : I → ℝ)
    (hs : ∀ i, HasDerivAt (fun x => s x i) (d i) t) (y : I) :
    HasDerivAt (fun x => log (mass (s x) y)) (d y - ∑ i, mass (s t) i * d i) t := by
  have eq (x : ℝ) : log (mass (s x) y) = s x y - log (Z (s x)) := by
    rw [mass, log_div (exp_pos _).ne' (Z_pos _).ne', log_exp]
  simp_rw [eq]
  exact (hs y).sub (partition_path s d hs)

end RGAT.Theory.Foundations.Prerequisites.Gibbs
