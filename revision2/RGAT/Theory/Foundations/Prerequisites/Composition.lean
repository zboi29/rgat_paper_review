import Mathlib.Tactic.NoncommRing
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Nat.Choose.Basic

/-! SI S12–S13. The second-order coefficient of a finite ordered product and its pair count. -/

noncomputable section
namespace RGAT.Theory.Foundations.Prerequisites.Composition

/-- Degree-two BCH count by the earlier layers available at each new layer.
helper-proof
Ledger: Theory.Foundations.Prerequisites.Composition.commutator_pairs
Paper: docs/tex/si_rgat_paper.tex#thm:depth-curv
-/
theorem commutator_pairs (L : ℕ) :
    ∑ j ∈ Finset.range L, j = L.choose 2 := by
  induction L with
  | zero => simp
  | succ L ih => rw [Finset.sum_range_succ, ih, Nat.choose_succ_succ, Nat.choose_one_right, add_comm]

/-- In the degree-two jet of the ordered exponential product, subtracting the
square of the linear coefficient from twice the quadratic coefficient extracts
twice the log's quadratic coefficient. The result counts each ordered layer pair
once. No convergence hypothesis or truncation error estimate enters this jet.
helper-proof
Ledger: Theory.Foundations.Prerequisites.Composition.bch_quadratic
Paper: docs/tex/si_rgat_paper.tex#lem:iter-bch
-/
theorem bch_quadratic {A : Type*} [Ring A] (u : ℕ → A) (L : ℕ) :
    (∑ j ∈ Finset.range L, (u j * u j + 2 * ((∑ i ∈ Finset.range j, u i) * u j))) -
      (∑ j ∈ Finset.range L, u j) * (∑ j ∈ Finset.range L, u j) =
      ∑ j ∈ Finset.range L, ∑ i ∈ Finset.range j, (u i * u j - u j * u i) := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ, ← ih,
      Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum]
    noncomm_ring

end RGAT.Theory.Foundations.Prerequisites.Composition
