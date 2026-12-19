import RGAT.Theory.Foundations.Width.Definitions
import RGAT.Theory.Foundations.Bridge

/-!
# Exact feature complexity of the finite-angle bridge
Paper: docs/tex/rgat_paper.tex#thm:minimum-width

Quotient out the row gauge before counting independent key features.
The result holds for arbitrary query families on a common finite support.
-/

namespace RGAT.Theory.Foundations.Width
open Module Submodule
open RGAT.Theory.Foundations.Prerequisites.Gibbs
variable {A J : Type} [Fintype J]

/-- Every admissible key extension spans all anchored log-odds corrections.
helper-proof
Ledger: Theory.Foundations.Width.lower
Paper: docs/tex/rgat_paper.tex#thm:minimum-width
-/
theorem lower {x b : A → J → ℝ} (a : J) {d : ℕ} (he : realizes x b d) :
    finrank ℝ (shifts b a) ≤ d := by
  obtain ⟨u, v, h⟩ := he
  let f := fun k j => v k j - v k a
  have sub : shifts b a ≤ span ℝ (Set.range f) := by
    apply span_le.mpr
    rintro _ ⟨i, rfl⟩
    obtain ⟨c, hc⟩ := (Bridge.rowIff _ _).mp (h i)
    have rep : (fun j => b i j - b i a) = ∑ k, u i k • f k := by
      ext j
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, f, mul_sub, Finset.sum_sub_distrib]
      linarith [hc j, hc a]
    change (fun j => b i j - b i a) ∈ span ℝ (Set.range f)
    rw [rep]
    exact Submodule.sum_mem _ fun k _ =>
      Submodule.smul_mem _ _ (subset_span (Set.mem_range_self k))
  exact (Submodule.finrank_mono sub).trans ((finrank_range_le_card f).trans_eq (Fintype.card_fin d))

/-- A basis gives a simultaneous exact lift at the lower bound, including rank zero.
Strengthening: v2 bridge-factor Theory.Foundations.Bridge.factorMismatch
paper-proof
Ledger: Theory.Foundations.Width.optimal
Paper: docs/tex/rgat_paper.tex#thm:minimum-width
-/
theorem optimal (x b : A → J → ℝ) (a : J) :
    IsLeast {d | realizes x b d} (finrank ℝ (shifts b a)) := by
  let B := finBasis ℝ (shifts b a)
  let r (i : A) : shifts b a :=
    ⟨fun j => b i j - b i a, subset_span (Set.mem_range_self i)⟩
  refine ⟨⟨fun i => B.repr (r i), fun k => (B k).val, ?_⟩, fun _ hd => lower a hd⟩
  intro i
  apply (Bridge.rowIff _ _).mpr
  refine ⟨-(b i a), fun j => ?_⟩
  have h := congrArg (fun v : shifts b a => v.val j) (B.sum_repr (r i))
  simp only [Submodule.coe_sum, Finset.sum_apply, SetLike.val_smul, Pi.smul_apply,
    smul_eq_mul] at h
  change ∑ k, B.repr (r i) k * (B k).val j = b i j - b i a at h
  rw [h]
  ring

/-- Anchor selection changes coordinates but preserves the intrinsic width.
helper-proof
Ledger: Theory.Foundations.Width.anchor_independent
Paper: docs/tex/rgat_paper.tex#thm:minimum-width
-/
theorem anchor_independent (b : A → J → ℝ) (a c : J) :
    finrank ℝ (shifts b a) = finrank ℝ (shifts b c) :=
  (optimal 0 b a).unique (optimal 0 b c)


/-- The observable log odds recover every anchored entry directly from two
finite Gibbs laws, including the rank-zero case.
helper-proof
Ledger: Theory.Foundations.Width.log_odds
Paper: docs/tex/rgat_paper.tex#thm:minimum-width
-/
theorem log_odds (x b g : J → ℝ) (a j : J)
    (h : mass g = mass (fun i => x i + b i)) :
    Real.log (mass g j / mass g a) - Real.log (mass x j / mass x a) = b j - b a := by
  classical
  have odds (y : J → ℝ) : Real.log (mass y j / mass y a) = y j - y a := by
    have hz : 0 < Z y := Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨a, Finset.mem_univ _⟩
    rw [mass, mass, div_div_div_cancel_right₀ hz.ne', Real.log_div (Real.exp_pos _).ne'
      (Real.exp_pos _).ne', Real.log_exp, Real.log_exp]
  rw [h, odds, odds]
  ring

/-- Restriction to non-anchor keys retains all information on the centered
subspace. This gives the uniform finite bound even for infinitely many queries.
helper-proof
Ledger: Theory.Foundations.Width.capacity
Paper: docs/tex/rgat_paper.tex#thm:minimum-width
-/
theorem capacity (b : A → J → ℝ) (a : J) :
    finrank ℝ (shifts b a) ≤ Fintype.card J - 1 := by
  classical
  have vanish (x : shifts b a) : x.val a = 0 := by
    apply Submodule.span_induction (p := fun y _ => y a = 0) _ _ _ _ x.property
    · rintro _ ⟨i, rfl⟩
      exact sub_self _
    · rfl
    · intro y z _ _ hy hz
      simp [hy, hz]
    · intro c y _ hy
      simp [hy]
  let f : shifts b a →ₗ[ℝ] ({j : J // ¬ j = a} → ℝ) :=
    { toFun := fun x j => x.val j.val
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  have inj : Function.Injective f := by
    intro x y he
    apply Subtype.ext
    funext j
    by_cases h : j = a
    · rw [h, vanish x, vanish y]
    · exact congrFun he ⟨j, h⟩
  have bound := LinearMap.finrank_le_finrank_of_injective inj
  rw [finrank_pi, Fintype.card_subtype_compl (fun j => j = a)] at bound
  simpa using bound

end RGAT.Theory.Foundations.Width
