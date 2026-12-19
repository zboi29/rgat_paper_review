import RGAT.Theory.Foundations.Depth
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.FDeriv
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.Normed.Algebra.QuaternionExponential

/-! Direct proof by controlling the ordered product of unit quaternion exponentials.
The local inversion step uses the real Banach algebra derivative of exp at zero. -/
namespace RGAT.Theory.Foundations.Depth
open NormedSpace Filter Topology Finset

/--
Control both exponential defects on one common ball, then transfer the
estimates to a logarithm by the local inverse theorem.
helper-proof
Ledger: Theory.Foundations.Depth.chart_bounds
Paper: docs/tex/si_rgat_paper.tex#prop:analytic-generator
Paper: docs/tex/si_rgat_paper.tex#lem:iter-bch
-/
theorem chart_bounds (A : Type*) [NormedRing A] [NormedAlgebra ℝ A] [CompleteSpace A] :
    ∃ C ρ : ℝ, 0 < C ∧ 0 < ρ ∧
      (∀ x : A, ‖x‖ < ρ → ‖exp x - 1‖ ≤ 2*‖x‖ ∧ ‖exp x - 1 - x‖ ≤ ‖x‖^2 ∧
        ‖(exp x - 1 - x) + (exp x - 1 - x) - x*x‖ ≤ C*‖x‖^3) ∧
      (∀ q : A, ‖q-1‖ < ρ → ∃ w : A, exp w = q ∧ ‖w‖ ≤ 2*‖q-1‖ ∧
        ‖q-1-w‖ ≤ ‖w‖^2 ∧ ‖(q-1-w)+(q-1-w)-w*w‖ ≤ C*‖w‖^3) := by
  obtain ⟨c,hc,h⟩ := ((hasFPowerSeriesAt_exp_zero_of_radius_pos
    (expSeries_radius_pos ℝ A)).isBigO_sub_partialSum_pow 3).exists_pos
  have near : ∀ᶠ x : A in 𝓝 0, ‖exp x - 1‖ ≤ 2*‖x‖ ∧ ‖x‖ ≤ 2*‖exp x-1‖ ∧
      ‖exp x - 1 - x‖ ≤ ‖x‖^2 ∧
      ‖(exp x - 1 - x) + (exp x - 1 - x) - x*x‖ ≤ 2*c*‖x‖^3 := by
    filter_upwards [h.bound, Metric.ball_mem_nhds (0:A) (show 0 < min (1/2:ℝ) (1/(2*c)) by positivity)] with x hx hsmall
    rw [Metric.mem_ball, dist_zero_right, lt_min_iff] at hsmall
    have hx' : ‖exp x - (1+x+(2:ℝ)⁻¹ • (x*x))‖ ≤ c * ‖x‖^3 := by
      simpa [FormalMultilinearSeries.partialSum, Finset.sum_range_succ,
        expSeries_apply_eq, Nat.factorial, pow_two] using hx
    let d := exp x - (1+x+(2:ℝ)⁻¹ • (x*x))
    have h1 : ‖exp x-1-x‖ ≤ ‖x‖^2 := by
      rw [show exp x-1-x = d + (2:ℝ)⁻¹ • (x*x) by unfold d; abel]
      apply (norm_add_le _ _).trans
      rw [norm_smul, Real.norm_of_nonneg (by norm_num : 0 ≤ (2:ℝ)⁻¹)]
      change ‖d‖ ≤ _ at hx'
      have hh := (lt_div_iff₀ (by positivity : 0 < 2*c)).mp hsmall.2
      linarith [mul_le_mul_of_nonneg_right hh.le (sq_nonneg ‖x‖), norm_mul_le x x]
    have hs : ‖exp x-1-x‖ ≤ ‖x‖/2 := by nlinarith [hsmall.1, norm_nonneg x]
    refine ⟨by linarith [norm_sub_norm_le (exp x-1) x, norm_nonneg x],
      by linarith [norm_sub_norm_le x (exp x-1), norm_sub_rev x (exp x-1)], h1, ?_⟩
    have eq : (exp x-1-x)+(exp x-1-x)-x*x = d+d := by
      have ht : (2:ℝ)⁻¹ • (x*x) + (2:ℝ)⁻¹ • (x*x) = x*x := by
        rw [← add_smul]; norm_num
      unfold d
      conv => lhs; rhs; rw [← ht]
      abel
    rw [eq]
    change ‖d‖ ≤ _ at hx'
    linarith [norm_add_le d d]
  have hmap : Filter.map (exp : A → A) (𝓝 0) = 𝓝 1 := by
    have hh : HasStrictFDerivAt exp ((ContinuousLinearEquiv.refl ℝ A) : A →L[ℝ] A) 0 :=
      hasStrictFDerivAt_exp_zero
    simpa using hh.map_nhds_eq_of_equiv
  have inv : ∀ᶠ q : A in 𝓝 1, ∃ w : A, exp w = q ∧ ‖w‖ ≤ 2*‖q-1‖ ∧
      ‖q-1-w‖ ≤ ‖w‖^2 ∧ ‖(q-1-w)+(q-1-w)-w*w‖ ≤ 2*c*‖w‖^3 := by
    rw [← hmap, eventually_map]
    exact near.mono fun x hx => ⟨x,rfl,hx.2⟩
  obtain ⟨a,ha,fa⟩ := Metric.eventually_nhds_iff.mp near
  obtain ⟨b,hb,fb⟩ := Metric.eventually_nhds_iff.mp inv
  refine ⟨2*c,min a b, by positivity, by positivity, ?_, ?_⟩
  · intro x hx
    have h' := fa (y := x) (by rw [dist_zero_right]; exact (lt_min_iff.mp hx).1)
    exact ⟨h'.1,h'.2.2⟩
  intro q hq
  exact fb (by rw [dist_eq_norm]; exact (lt_min_iff.mp hq).2)

/--
The first three defects telescope separately. Left multiplication by the
already accumulated product preserves norms, so no exponential growth is charged.
helper-proof
Ledger: Theory.Foundations.Depth.product_jet
Paper: docs/tex/si_rgat_paper.tex#prop:analytic-generator
Paper: docs/tex/si_rgat_paper.tex#lem:iter-bch
-/
theorem product_jet (u : ℕ → Quaternion ℝ) (L : ℕ) {ε C : ℝ}
    (he : 0 ≤ ε) (hc : 0 ≤ C) (hu : ∀ i < L, ‖u i‖ ≤ ε) (hi : ∀ i < L, (u i).re = 0)
    (hx : ∀ i < L, ‖exp (u i) - 1‖ ≤ 2*‖u i‖ ∧ ‖exp (u i) - 1 - u i‖ ≤ ‖u i‖^2 ∧
      ‖(exp (u i)-1-u i)+(exp (u i)-1-u i)-u i*u i‖ ≤ C*‖u i‖^3) :
    let P := fun n => ((List.range n).map fun i => exp (u i)).prod
    let S := fun n => ∑ i ∈ range n, u i
    let Q := fun n => ∑ j ∈ range n, (u j*u j + 2*(S j*u j))
    let R := (L:ℝ)*ε
    ‖P L‖ = 1 ∧ ‖P L - 1‖ ≤ 2*R ∧ ‖P L-1-S L‖ ≤ 3*R^2 ∧
    ‖(P L-1-S L)+(P L-1-S L)-Q L‖ ≤ (C+8)*R^3 := by
  intro P S Q R
  have step (i : ℕ) : P (i+1) = P i * exp (u i) := by simp [P, List.range_succ]
  have ps : ∀ i ≤ L, ‖P i‖ = 1 := by
    intro i
    induction i with
    | zero => simp [P]
    | succ i ih =>
      intro h
      rw [step, norm_mul, ih (Nat.le_of_succ_le h), Quaternion.norm_exp, hi i h]
      simp
  have pd : ∀ i ≤ L, ‖P i - 1‖ ≤ 2*R := by
    have ht : ∀ i ≤ L, ‖P i - 1‖ ≤ i * (2*ε) := by
      apply telescope (fun i => P i-1) L (by simp [P])
      intro i h
      rw [step, show P i * exp (u i) - 1 - (P i - 1) = P i * (exp (u i)-1) by noncomm_ring,
        norm_mul, ps i h.le, one_mul]
      exact (hx i h).1.trans (by gcongr; exact hu i h)
    intro i h
    exact (ht i h).trans (by unfold R; nlinarith [mul_le_mul_of_nonneg_right (Nat.cast_le.mpr h : (i:ℝ) ≤ L) he])
  have leR (i : ℕ) (h : i < L) : ε ≤ R := by
    unfold R
    exact le_mul_of_one_le_left he (by exact_mod_cast (Nat.zero_le i |>.trans_lt h))
  have pe : ∀ i ≤ L, ‖P i - 1 - S i‖ ≤ 3*R^2 := by
    have ht : ∀ i ≤ L, ‖P i - 1 - S i‖ ≤ i * (3*R*ε) := by
      apply telescope (fun i => P i-1-S i) L (by simp [P,S])
      intro i h
      rw [step, show S (i+1) = S i + u i from sum_range_succ _ _]
      rw [show P i * exp (u i)-1-(S i+u i)-(P i-1-S i) =
          P i * (exp (u i)-1-u i)+(P i-1)*u i by noncomm_ring]
      apply (norm_add_le _ _).trans
      rw [norm_mul, norm_mul, ps i h.le, one_mul]
      have h1 := (hx i h).2.1.trans (pow_le_pow_left₀ (norm_nonneg _) (hu i h) 2)
      have hr := leR i h
      have h2 := mul_le_mul (pd i h.le) (hu i h) (norm_nonneg _) (by linarith)
      linarith [mul_le_mul_of_nonneg_right hr he]
    intro i h
    refine (ht i h).trans ?_
    have hr : 0 ≤ R := by unfold R; positivity
    calc
      _ ≤ (L:ℝ)*(3*R*ε) := by gcongr
      _ = _ := by unfold R; ring
  refine ⟨ps L le_rfl,pd L le_rfl,pe L le_rfl,?_⟩
  let F := fun i => (P i-1-S i)+(P i-1-S i)-Q i
  have hf : ∀ i ≤ L, ‖F i‖ ≤ i * ((C+8)*R^2*ε) := by
    apply telescope F L (by simp [F,P,S,Q])
    intro i h
    have e : F (i+1) - F i =
        P i * ((exp (u i)-1-u i)+(exp (u i)-1-u i)-u i*u i) +
        (P i-1)*(u i*u i) + ((P i-1-S i)*u i + (P i-1-S i)*u i) := by
      unfold F
      rw [step, show S (i+1) = S i + u i from sum_range_succ _ _,
        show Q (i+1) = Q i + (u i*u i+2*(S i*u i)) from sum_range_succ _ _]
      noncomm_ring
    rw [e]
    refine (norm_add_le _ _).trans ((add_le_add (norm_add_le _ _) (norm_add_le _ _)).trans ?_)
    simp only [norm_mul, ps i h.le,one_mul]
    have hr := leR i h
    have hn := he.trans hr
    have hu' := hu i h
    have h1 := pd i h.le
    have h2 := pe i h.le
    have h3 := (hx i h).2.2
    calc
      _ ≤ C*‖u i‖^3 + 2*R*(ε*ε) + (3*R^2*ε + 3*R^2*ε) := by gcongr
      _ ≤ C*(R*R*ε) + 2*R*(R*ε) + (3*R^2*ε + 3*R^2*ε) := by
        rw [pow_succ, sq]
        have h4 := hu'.trans hr
        gcongr
      _ = _ := by ring
  exact (hf L le_rfl).trans_eq (by unfold R; ring)

/-- SI S12 and S13 in the actual quaternion algebra. Constants and the
radius are chosen before the sequence length and input generators. The
inverse function theorem produces a small logarithm of the entire product.
Unit norm forces it to be imaginary. No BCH or logarithm estimate is a premise.
Strengthening: v2 bracket-scale Theory.Foundations.Depth.ij_witness
paper-proof
Ledger: Theory.Foundations.Depth.quaternion_generator
Paper: docs/tex/si_rgat_paper.tex#prop:analytic-generator
Paper: docs/tex/si_rgat_paper.tex#lem:iter-bch
Paper: docs/tex/si_rgat_paper.tex#thm:depth-curv
Paper: docs/tex/rgat_paper.tex#thm:depth-curv
-/
theorem quaternion_generator :
    ∃ ρ K : ℝ, 0 < ρ ∧ 0 < K ∧ ∀ (u : ℕ → Quaternion ℝ) (L : ℕ) (ε : ℝ),
      0 ≤ ε → (L:ℝ)*ε ≤ ρ → (∀ i < L, ‖u i‖ ≤ ε) → (∀ i < L, (u i).re = 0) →
      ∃ w : Quaternion ℝ, w.re = 0 ∧ exp w = ((List.range L).map fun i => exp (u i)).prod ∧
        ‖w‖ ≤ 4*(L*ε) ∧ ‖w - ∑ i ∈ range L, u i‖ ≤ 19*(L*ε)^2 ∧
        ‖w - (∑ i ∈ range L, u i) -
          (2:ℝ)⁻¹ • (∑ j ∈ range L, ∑ i ∈ range j, (u i*u j - u j*u i))‖ ≤ K*(L*ε)^3 := by
  obtain ⟨C,r,hc,hr,loc,inv⟩ := chart_bounds (Quaternion ℝ)
  refine ⟨r/4,(65*C+103)/2, by positivity, by positivity, ?_⟩
  intro u L ε he hs hu hi
  let P := ((List.range L).map fun i => exp (u i)).prod
  let S := ∑ i ∈ range L, u i
  let Q := ∑ j ∈ range L, (u j*u j + 2*((∑ i ∈ range j, u i)*u j))
  let R := (L:ℝ)*ε
  have hn : 0 ≤ R := by unfold R; positivity
  have hj := product_jet u L he hc.le hu hi (fun i h => loc (u i) (by
    have h1 : ε ≤ (L:ℝ)*ε := le_mul_of_one_le_left he
      (by exact_mod_cast (Nat.zero_le i |>.trans_lt h))
    linarith [hu i h]))
  obtain ⟨hp,hd,hd2,hd3⟩ := hj
  obtain ⟨w,hw,hw1,hw2,hw3⟩ := inv P (by unfold P; linarith)
  have imag : w.re = 0 := by
    change ‖P‖ = 1 at hp
    rw [← hw, Quaternion.norm_exp, ← Real.exp_eq_exp_ℝ, Real.norm_of_nonneg (Real.exp_pos _).le,
      Real.exp_eq_one_iff] at hp
    exact hp
  have h1 : ‖w‖ ≤ 4*R := hw1.trans (by change 2*‖P-1‖ ≤ _; unfold P R; linarith)
  have h2 : ‖w-S‖ ≤ 19*R^2 := by
    rw [show w-S = (P-1-S)-(P-1-w) by abel]
    refine (norm_sub_le _ _).trans ((add_le_add hd2 hw2).trans ?_)
    change 3*R^2 + ‖w‖^2 ≤ _
    linarith [pow_le_pow_left₀ (norm_nonneg _) h1 2]
  refine ⟨w,imag,hw,h1,h2,?_⟩
  have ns : ‖S‖ ≤ R := by
    apply (norm_sum_le _ _).trans
    apply (sum_le_sum (fun i h => hu i (mem_range.mp h))).trans
    simp [R]
  have hsq : ‖w*w - S*S‖ ≤ 95*R^3 := by
    rw [show w*w - S*S = (w-S)*w + S*(w-S) by noncomm_ring]
    apply (norm_add_le _ _).trans
    rw [norm_mul, norm_mul]
    calc
      _ ≤ 19*R^2*(4*R) + R*(19*R^2) := by gcongr
      _ = _ := by ring
  rw [← ordered_jet]
  change ‖w - S - (2:ℝ)⁻¹ • (Q - S*S)‖ ≤ _ * R^3
  let D := ((P-1-S)+(P-1-S)-Q) - ((P-1-w)+(P-1-w)-w*w) - (w*w-S*S)
  have hD : ‖D‖ ≤ (65*C+103)*R^3 := by
    unfold D
    apply (norm_sub_le _ _).trans
    apply (add_le_add (norm_sub_le _ _) hsq).trans
    apply (add_le_add_left (add_le_add hd3 hw3) _).trans
    change (C+8)*R^3 + C*‖w‖^3 + 95*R^3 ≤ _
    linarith [mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) h1 3) hc.le]
  have idD : w - S - (2:ℝ)⁻¹ • (Q - S*S) = (2:ℝ)⁻¹ • D := by
    rw [show D = (2:ℝ) • (w-S) - (Q-S*S) by unfold D; rw [two_smul ℝ]; abel,
      smul_sub _ ((2:ℝ) • (w-S)) _, inv_smul_smul₀ (by norm_num : (2:ℝ) ≠ 0)]
  rw [idD, norm_smul, Real.norm_of_nonneg (by norm_num : 0 ≤ (2:ℝ)⁻¹)]
  linarith

end RGAT.Theory.Foundations.Depth
