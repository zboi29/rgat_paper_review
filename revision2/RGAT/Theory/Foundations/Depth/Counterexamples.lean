import RGAT.Theory.Foundations.Depth

/-! Failure of a depth-independent propagation constant under per-layer bounds. -/
namespace RGAT.Theory.Foundations.Depth
/--
counterexample
Hamilton's i and j yield 2k, never k.
Paper: docs/tex/si_rgat_paper.tex#cex:bracket-scale
helper-proof
Ledger: Theory.Foundations.Depth.ij_witness
-/
theorem ij_witness :
    let i : Quaternion ℝ := ⟨0,1,0,0⟩
    let j : Quaternion ℝ := ⟨0,0,1,0⟩
    i*j - j*i ≠ ⟨0,0,0,1⟩ := by
  intro i j he
  have h := congrArg (fun q : Quaternion ℝ => q.imK) he
  norm_num [i,j] at h


/--
Geometric amplification eventually dominates a quadratic.
Paper: docs/tex/si_rgat_paper.tex#cor:std-rotor
helper-proof
Ledger: Theory.Foundations.Depth.geometric_lower
-/
theorem geometric_lower (n : ℕ) (h : 4 ≤ n) : (n : ℝ)^2 ≤ 2^n := by
  induction n, h using Nat.le_induction with
  | base => norm_num
  | succ n hn ih =>
    rw [pow_succ (2:ℝ) n]
    push_cast
    have h4 : (4:ℝ) ≤ n := by exact_mod_cast hn
    nlinarith

/--
counterexample
The affine pair x ↦ 2x and x ↦ 2x + ε² has uniformly bounded
layer constants and injects the same error at every layer. For every
proposed linear coefficient, some depth violates its bound for *every*
positive ε, including arbitrarily small choices with Lε ≤ 1.
Paper: docs/tex/si_rgat_paper.tex#cex:depth-growth
helper-proof
Ledger: Theory.Foundations.Depth.expanding_stack
-/
theorem expanding_stack (M : ℝ) :
    ∃ L : ℕ, ∀ ε : ℝ, 0 < ε → ∃ err : ℕ → ℝ,
      err 0 = 0 ∧ (∀ i, err (i+1) = 2 * err i + ε^2) ∧
      L * (M * ε^2) < err L := by
  obtain ⟨L,hL⟩ := exists_nat_gt (max 4 (M+1))
  obtain ⟨h4,hm⟩ := max_lt_iff.mp hL
  refine ⟨L, fun ε he => ⟨fun n => (2^n - 1) * ε^2, by simp, ?_, ?_⟩⟩
  · intro i
    rw [pow_succ]
    ring
  · have low := geometric_lower L (by exact_mod_cast h4.le)
    have h : (L:ℝ) * M < 2^L - 1 := by nlinarith
    rw [← mul_assoc]
    exact mul_lt_mul_of_pos_right h (sq_pos_of_pos he)

end RGAT.Theory.Foundations.Depth
