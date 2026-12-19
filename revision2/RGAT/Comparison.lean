import RGAT.Theory.Foundations

/-! Comparison of editions, docs/tex/rgat_paper.tex, Appendix A.
These implications use the hypotheses of the printed comparison. The
historical files compile separately under Lean 4.24.0. -/

open Finset
namespace RGAT.Comparison

/-- Appendix A.3. The ordered quaternion jets for ti,tj predict ±t²
in the k coordinate. Once S13 bounds both errors with the same K, the
observable intervals separate at every sufficiently small positive t. -/
theorem separated_orders (x y t K : ℝ) (ht : 0 < t) (hk : 0 < K)
    (h : t < 1 / (8 * K))
    (fwd : |x - t^2| ≤ K * (2*t)^3)
    (rev : |y - (-(t^2))| ≤ K * (2*t)^3) :
    y < 0 ∧ 0 < x := by
  have small : K * (2*t)^3 < t^2 := by
    have h' := (lt_div_iff₀ (by positivity : 0 < 8 * K)).mp h
    nlinarith [mul_lt_mul_of_pos_right h' (by positivity : 0 < t^2)]
  exact ⟨by linarith [(abs_le.mp rev).2], by linarith [(abs_le.mp fwd).1]⟩

/-- Appendix A.4. Order layers by application, reversing the first
formalization's foldr indexing if necessary. For gains at least one, the
v2 suffix estimate implies the v1 numerical bound at equal initial states.
Here b is the uniform per-layer allowance C_head ε². -/
theorem recover_stack_bound (err gain : ℕ → ℝ) (L : ℕ) (b : ℝ)
    (hb : 0 ≤ b) (g : ∀ j, 1 ≤ gain j) (init : err 0 = 0)
    (step : ∀ i < L, err (i+1) ≤ gain i * err i + b) :
    err L ≤ L * ((∏ j ∈ range L, gain j) * b) := by
  apply Theory.Foundations.Depth.suffix_bound err gain L hb
    (fun j => le_trans zero_le_one (g j)) init step
  intro i hi
  rw [← prod_range_mul_prod_Ico gain (show i+1 ≤ L from hi)]
  have prefixGain (n : ℕ) : 1 ≤ ∏ j ∈ range n, gain j := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [prod_range_succ]
      exact one_le_mul_of_one_le_of_one_le ih (g n)
  exact le_mul_of_one_le_left (prod_nonneg fun j _ => zero_le_one.trans (g j))
    (prefixGain (i+1))

end RGAT.Comparison
