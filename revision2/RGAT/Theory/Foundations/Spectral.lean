import RGAT.Theory.Foundations.Diffusion
import RGAT.Theory.Foundations.Spectral.Definitions
import Mathlib.Analysis.Convex.StdSimplex
import Mathlib.Analysis.Complex.Basic

/-! Revised article, spectral viewpoint. A positive square GSM kernel needs no
symmetry for the unit disk and uniqueness statements. Strict contraction on
the simplex makes a minimizer of the continuous residual a fixed point. -/
namespace RGAT.Theory.Foundations.Spectral
open RGAT.Theory.Foundations.Prerequisites.Gibbs RGAT.Theory.Foundations.Diffusion
variable {I : Type*} [Fintype I] [Nonempty I] (s : I → I → ℝ)

/-- The constant field is a right eigenvector at one.

helper-proof
Ledger: Theory.Foundations.Spectral.constant
Paper: docs/tex/rgat_paper.tex#thm:spectral
-/
theorem constant (i : I) : read (s i) (fun _ => (1:ℝ)) = 1 := by
  simp [Diffusion.read, sum_mass]

/-- Every complex eigenvalue has modulus at most one.

helper-proof
Ledger: Theory.Foundations.Spectral.disk
Paper: docs/tex/rgat_paper.tex#thm:spectral
-/
theorem disk (v : I → ℂ) (z : ℂ) (nz : v ≠ 0)
    (eig : ∀ i, read (s i) v = z * v i) : ‖z‖ ≤ 1 := by
  obtain ⟨i, _, hi⟩ := Finset.exists_max_image Finset.univ (fun j => ‖v j‖) Finset.univ_nonempty
  have hm (j : I) : ‖v j‖ ≤ ‖v i‖ := hi j (Finset.mem_univ j)
  have hp : 0 < ‖v i‖ := by
    by_contra! hn
    exact nz (funext fun j => norm_le_zero_iff.mp ((hm j).trans hn))
  have h := bounded (s i) v _ hm
  rw [eig, norm_mul] at h
  exact le_of_mul_le_mul_right (by simpa using h : ‖z‖ * ‖v i‖ ≤ 1 * ‖v i‖) hp

/-- Transport preserves probability vectors.

helper-proof
Ledger: Theory.Foundations.Spectral.simplex
Paper: docs/tex/rgat_paper.tex#thm:spectral
-/
theorem simplex {x : I → ℝ} (hx : x ∈ stdSimplex ℝ I) : push s x ∈ stdSimplex ℝ I := by
  refine ⟨fun j => Finset.sum_nonneg fun i _ => mul_nonneg (hx.1 i) (mass_pos _ _).le, ?_⟩
  simp only [push]
  rw [Finset.sum_comm]
  simp [← Finset.mul_sum, sum_mass, hx.2]

/-- Opposite signs in a nonzero zero-sum difference force strict cancellation
in every output coordinate because each Gibbs weight is positive.

helper-proof
Ledger: Theory.Foundations.Spectral.contraction
Paper: docs/tex/rgat_paper.tex#thm:spectral
-/
theorem contraction {x y : I → ℝ} (hx : x ∈ stdSimplex ℝ I) (hy : y ∈ stdSimplex ℝ I)
    (ne : x ≠ y) : ∑ j, |push s x j - push s y j| < ∑ i, |x i - y i| := by
  let d := fun i => x i - y i
  have zero : ∑ i, d i = 0 := by simp [d, Finset.sum_sub_distrib, hx.2, hy.2]
  have pos : 0 < ∑ i, |d i| := by
    obtain ⟨i, hi⟩ := Function.ne_iff.mp ne
    exact Finset.sum_pos' (fun _ _ => abs_nonneg _) ⟨i, Finset.mem_univ _, abs_pos.mpr (sub_ne_zero.mpr hi)⟩
  have strict (f : I → ℝ) (h : ∀ i, f i ≤ |d i|) (hf : ∑ i, f i = 0) (j : I) :
      ∑ i, f i * mass (s i) j < ∑ i, |d i| * mass (s i) j := by
    have ex : ∃ i, f i < |d i| := by
      by_contra! hh
      exact (lt_irrefl (0:ℝ)) (pos.trans_le ((Finset.sum_le_sum fun i _ => hh i).trans_eq hf))
    obtain ⟨i, hi⟩ := ex
    exact Finset.sum_lt_sum (fun k _ => mul_le_mul_of_nonneg_right (h k) (mass_pos _ _).le)
      ⟨i, Finset.mem_univ _, mul_lt_mul_of_pos_right hi (mass_pos _ _)⟩
  calc
    _ < ∑ j, ∑ i, |d i| * mass (s i) j := by
      refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun j _ => ?_
      simp only [push, ← Finset.sum_sub_distrib, ← sub_mul]
      apply abs_lt.mpr
      constructor
      · have h := strict (fun i => -d i) (fun _ => neg_le_abs _) (by simp [zero]) j
        simp only [neg_mul, Finset.sum_neg_distrib] at h
        exact neg_lt.mp h
      · exact strict d (fun _ => le_abs_self _) zero j
    _ = _ := by rw [Finset.sum_comm]; simp [← Finset.mul_sum, sum_mass, d]

/-- Existence and uniqueness of the stationary probability measure.

paper-proof
Ledger: Theory.Foundations.Spectral.stationary
Paper: docs/tex/rgat_paper.tex#thm:spectral
-/
theorem stationary : ∃! x : I → ℝ, x ∈ stdSimplex ℝ I ∧ push s x = x := by
  let f := fun x : I → ℝ => ∑ i, |push s x i - x i|
  have hc : Continuous f := by unfold f push; fun_prop
  let u := s (Classical.arbitrary I)
  obtain ⟨x,hx,hmin⟩ := (isCompact_stdSimplex I).exists_isMinOn
    ⟨mass u, fun i => (mass_pos _ _).le, sum_mass _⟩ hc.continuousOn
  have eq : push s x = x := by
    by_contra hn
    exact (not_lt.mpr (hmin (simplex s hx))) (contraction s (simplex s hx) hx hn)
  refine ⟨x, ⟨hx,eq⟩, fun y hy => ?_⟩
  by_contra hn
  have h := contraction s hy.1 hx hn
  rw [hy.2,eq] at h
  exact lt_irrefl _ h

end RGAT.Theory.Foundations.Spectral
