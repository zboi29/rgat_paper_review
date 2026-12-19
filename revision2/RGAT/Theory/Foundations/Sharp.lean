import RGAT.Theory.Foundations.Depth.Counterexamples

/-! Sharp constants in the revised supplement, Propositions 2 and 4.
An equality witness turns error propagation into a necessary and sufficient test. -/
namespace RGAT.Theory.Foundations.Sharp
open Finset

/-- Every imaginary coordinate scale transports a unique bracket coefficient.
The two charts commonly used in rotation models have scale one and one half.
Strengthening: v2 bracket-scale Theory.Foundations.Depth.ij_witness
paper-proof
Ledger: Theory.Foundations.Sharp.unique_scale
Paper: docs/tex/si_rgat_paper.tex#prop:unique-scale
-/
theorem unique_scale (s k : ℝ) (hs : s ≠ 0) :
    (∀ a b c d e f : ℝ,
      let u : Quaternion ℝ := ⟨0,s*a,s*b,s*c⟩
      let v : Quaternion ℝ := ⟨0,s*d,s*e,s*f⟩
      u*v-v*u = ⟨0,s*k*(b*f-c*e),s*k*(c*d-a*f),s*k*(a*e-b*d)⟩) ↔ k = 2*s := by
  constructor
  · intro h
    have eq := congrArg (fun q : Quaternion ℝ => q.imK) (h 1 0 0 0 1 0)
    apply mul_left_cancel₀ hs
    simp at eq
    nlinarith
  · rintro rfl a b c d e f
    dsimp
    ext <;> simp <;> ring

/-- Exact discrete variation of constants. Signed local residuals are retained.
helper-proof
Ledger: Theory.Foundations.Sharp.balance
Paper: docs/tex/si_rgat_paper.tex#prop:sharp-gain
-/
theorem balance (e a : ℕ → ℝ) (L : ℕ) (hz : e 0 = 0) :
    ∑ i ∈ range L, (∏ j ∈ Ico (i+1) L, a j) * (e (i+1) - a i * e i) = e L := by
  let f := fun i => (∏ j ∈ Ico i L, a j) * e i
  calc
    _ = ∑ i ∈ range L, (f (i+1) - f i) := by
      apply sum_congr rfl
      intro i hi
      dsimp [f]
      rw [prod_eq_prod_Ico_succ_bot (mem_range.mp hi) a]
      ring
    _ = _ := by rw [sum_range_sub]; simp [f,hz]

/-- Sharp worst-case gain for arbitrary nonnegative amplification and local budgets.
The inhomogeneous affine trajectory realizes equality at every depth.
Strengthening: v2 bridge-stack Theory.Foundations.Bridge.stackMismatch
Strengthening: v2 depth-growth Theory.Foundations.Depth.expanding_stack
paper-proof
Ledger: Theory.Foundations.Sharp.gain_iff
Paper: docs/tex/si_rgat_paper.tex#prop:sharp-gain
-/
theorem gain_iff (a b : ℕ → ℝ) (L : ℕ) (B : ℝ)
    (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, 0 ≤ b i) :
    (∀ e : ℕ → ℝ, e 0 = 0 → (∀ i, 0 ≤ e i) →
      (∀ i < L, e (i+1) ≤ a i * e i + b i) → e L ≤ B) ↔
      (∑ i ∈ range L, (∏ j ∈ Ico (i+1) L, a j) * b i) ≤ B := by
  constructor
  · intro h
    let e : ℕ → ℝ := Nat.rec 0 (fun i x => a i * x + b i)
    have hz : e 0 = 0 := rfl
    have he : ∀ i, e (i+1) = a i * e i + b i := fun _ => rfl
    have hn : ∀ i, 0 ≤ e i := by
      intro i
      induction i with
      | zero => exact le_of_eq hz.symm
      | succ i ih => rw [he]; exact add_nonneg (mul_nonneg (ha i) ih) (hb i)
    have claim := h e hz hn (fun i _ => (he i).le)
    rw [← balance e a L hz] at claim
    simpa only [he, add_sub_cancel_left] using claim
  · intro h e hz _ step
    rw [← balance e a L hz]
    apply le_trans _ h
    apply sum_le_sum
    intro i hi
    exact mul_le_mul_of_nonneg_left (by linarith [step i (mem_range.mp hi)])
      (prod_nonneg fun j _ => ha j)

end RGAT.Theory.Foundations.Sharp
