import RGAT.Theory.Foundations.Prerequisites.Gibbs
import RGAT.Theory.Foundations.Bridge.Definitions
import RGAT.Theory.Foundations.Bridge.Counterexamples
import Mathlib.Analysis.SpecialFunctions.Trigonometric.InverseDeriv
/-!
# Spherical and Euclidean attention

Paper: docs/tex/si_rgat_paper.tex#thm:bridge
Paper: docs/tex/rgat_paper.tex#thm:gaussian

Use the exact exponential coordinates of the SI. A convex combination of
two scalar cosines avoids any unquantified BCH remainder. The theorem is
dimension independent; instantiate with EuclideanSpace ℝ (Fin 3) for Spin(3).
-/

namespace RGAT.Theory.Foundations.Bridge
open Real
open RGAT.Theory.Foundations.Prerequisites.Gibbs

variable {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- S2. Both cosine and quadratic expressions interpolate with the same weight,
including the case in which one generator vanishes.
helper-proof
Ledger: Theory.Foundations.Bridge.interpolation
Paper: docs/tex/si_rgat_paper.tex#lem:small-angle
-/
theorem interpolation (u v : V) :
    ∃ p : ℝ, 0 ≤ p ∧ p ≤ 1 ∧
      rotorDot u v = p * cos (‖u‖ - ‖v‖) + (1-p) * cos (‖u‖ + ‖v‖) ∧
      ‖u-v‖^2 = p * (‖u‖ - ‖v‖)^2 + (1-p) * (‖u‖ + ‖v‖)^2 := by
  obtain ⟨c,hc,he⟩ : ∃ c : ℝ, |c| ≤ 1 ∧ inner ℝ u v = c * (‖u‖ * ‖v‖) := by
    have h := abs_real_inner_le_norm u v
    by_cases hz : ‖u‖ * ‖v‖ = 0
    · rw [hz] at h
      exact ⟨0, by simp, by rw [zero_mul]; exact abs_nonpos_iff.mp h⟩
    have hp := lt_of_le_of_ne (abs_nonneg _ |>.trans h) (Ne.symm hz)
    refine ⟨inner ℝ u v / (‖u‖ * ‖v‖), ?_, (div_mul_cancel₀ _ hz).symm⟩
    rw [abs_div, abs_of_pos hp]
    exact (div_le_one hp).mpr h
  have sc (r : ℝ) : sin r = sinc r * r := by
    by_cases h : r = 0
    · simp [h]
    rw [sinc_of_ne_zero h, div_mul_cancel₀ _ h]
  obtain ⟨hl,hu⟩ := abs_le.mp hc
  refine ⟨(1+c)/2, by linarith, by linarith, ?_, ?_⟩
  · rw [rotorDot, he, cos_sub, cos_add, sc, sc ‖v‖]; ring
  · rw [norm_sub_sq_real, he]; ring

/-- S2. A uniform fourth-order remainder for all three scalar angles.
helper-proof
Ledger: Theory.Foundations.Bridge.cosineError
Paper: docs/tex/si_rgat_paper.tex#lem:small-angle
-/
theorem cosineError {x ε : ℝ} (h : |x| ≤ 2*ε) (small : 2*ε ≤ 1) :
    |cos x - (1-x^2/2)| ≤ ε^4 := by
  have m := pow_le_pow_left₀ (abs_nonneg x) h 4
  linarith [cos_bound (h.trans small), pow_nonneg (abs_nonneg x) 4]

/-- S2. The principal angle between sign-quotiented exponentials is bounded
by the sum of the generator radii.
helper-proof
Ledger: Theory.Foundations.Bridge.angularBound
Paper: docs/tex/si_rgat_paper.tex#lem:small-angle
-/
theorem angularBound (u v : V) : arccos |rotorDot u v| ≤ ‖u‖ + ‖v‖ := by
  by_cases h : ‖u‖ + ‖v‖ ≤ π
  · obtain ⟨p,hp,_,eq,_⟩ := interpolation u v
    have h1 := sin_nonneg_of_nonneg_of_le_pi (norm_nonneg u) (by linarith [norm_nonneg v])
    have h2 := sin_nonneg_of_nonneg_of_le_pi (norm_nonneg v) (by linarith [norm_nonneg u])
    have hc : cos (‖u‖+‖v‖) ≤ rotorDot u v := by
      rw [eq,cos_sub,cos_add]
      linarith [mul_nonneg hp (mul_nonneg h1 h2)]
    exact (arccos_le_arccos (hc.trans (le_abs_self _))).trans_eq
      (arccos_cos (by positivity) h)
  · exact (arccos_le_pi _).trans (le_of_not_ge h)

/-- S2. Uniform constant 16 in the small chart, via the spherical cosine law.
paper-proof
Ledger: Theory.Foundations.Bridge.smallAngle
Paper: docs/tex/si_rgat_paper.tex#lem:small-angle
-/
theorem smallAngle {ε : ℝ} (u v : V) (hu : ‖u‖ ≤ ε) (hv : ‖v‖ ≤ ε) (hs : 2*ε ≤ 1) :
    |distance u v ^ 2 - 4 * ‖u-v‖^2| ≤ 16*ε^4 := by
  obtain ⟨p,hp,hq,eq,sq⟩ := interpolation u v
  have he := (norm_nonneg _).trans hu
  have hm : |‖u‖ - ‖v‖| ≤ 2*ε :=
    abs_le.mpr ⟨by linarith [norm_nonneg u], by linarith [norm_nonneg v]⟩
  have ha : |‖u‖ + ‖v‖| ≤ 2*ε := by rw [abs_of_nonneg (by positivity)]; linarith
  have hθ := angularBound u v
  have ht := arccos_nonneg |rotorDot u v|
  have a := cosineError (x := arccos |rotorDot u v|) (by rw [abs_of_nonneg ht]; linarith) hs
  have lo : 0 ≤ rotorDot u v := by
    rw [eq]
    exact add_nonneg (mul_nonneg hp (cos_nonneg_of_neg_pi_div_two_le_of_le
      (by linarith [(abs_le.mp hm).1,one_le_pi_div_two]) (by linarith [(abs_le.mp hm).2,one_le_pi_div_two])))
      (mul_nonneg (sub_nonneg.mpr hq) (cos_nonneg_of_neg_pi_div_two_le_of_le
      (by linarith [(abs_le.mp ha).1,one_le_pi_div_two]) (by linarith [(abs_le.mp ha).2,one_le_pi_div_two])))
  have hi : rotorDot u v ≤ 1 := by
    rw [eq]
    linarith [mul_le_mul_of_nonneg_left (cos_le_one (‖u‖ - ‖v‖)) hp,
      mul_le_mul_of_nonneg_left (cos_le_one (‖u‖ + ‖v‖)) (sub_nonneg.mpr hq)]
  rw [cos_arccos (by linarith [abs_nonneg (rotorDot u v)]) (by rwa [abs_of_nonneg lo]),
    abs_of_nonneg lo] at a
  have b := abs_le.mp (cosineError hm hs)
  have c := abs_le.mp (cosineError ha hs)
  rw [distance, abs_of_nonneg lo, sq]
  apply abs_le.mpr
  constructor <;> linarith only [eq, (abs_le.mp a).1, (abs_le.mp a).2,
    mul_le_mul_of_nonneg_left b.1 hp, mul_le_mul_of_nonneg_left b.2 hp,
    mul_le_mul_of_nonneg_left c.1 (sub_nonneg.mpr hq),
    mul_le_mul_of_nonneg_left c.2 (sub_nonneg.mpr hq)]

/-- S2. Extend the estimate beyond the Taylor chart by the elementary
diameter estimate on the two radii.
helper-proof
Ledger: Theory.Foundations.Bridge.uniformAngle
Paper: docs/tex/si_rgat_paper.tex#lem:small-angle
-/
theorem uniformAngle {ε : ℝ} (u v : V) (hu : ‖u‖ ≤ ε) (hv : ‖v‖ ≤ ε) :
    |distance u v ^ 2 - 4 * ‖u-v‖^2| ≤ 64*ε^4 := by
  by_cases hs : 2*ε ≤ 1
  · exact (smallAngle u v hu hv hs).trans (by linarith [show 0 ≤ ε^4 by positivity])
  have he : 16*ε^2 ≤ 64*ε^4 := by
    have h : 1 ≤ (2*ε)^2 := one_le_pow₀ (by linarith)
    linarith [mul_le_mul_of_nonneg_right h (sq_nonneg ε)]
  have h1 : distance u v ≤ 4 * ε := by rw [distance]; linarith [angularBound u v]
  have h2 : ‖u-v‖ ≤ 2*ε := by linarith [norm_sub_le u v]
  have hn : 0 ≤ distance u v := mul_nonneg (by norm_num) (arccos_nonneg _)
  exact abs_le.mpr ⟨by linarith [pow_le_pow_left₀ (norm_nonneg _) h2 2, sq_nonneg (distance u v)],
    by linarith [pow_le_pow_left₀ hn h1 2, sq_nonneg ‖u-v‖]⟩

variable {ι : Type} [Fintype ι]

/-- S3. Delete the self term before bounding the tangent numerator.
helper-proof
Ledger: Theory.Foundations.Bridge.tangentBound
Paper: docs/tex/si_rgat_paper.tex#lem:softmax-stability
-/
theorem tangentBound (w d : ι → ℝ) (i : ι) {B : ℝ}
    (hw : ∀ j, 0 < w j) (hd : ∀ j, |d j| ≤ B) :
    |(w i * d i * (∑ j, w j) - w i * (∑ j, w j * d j)) / (∑ j, w j)^2| ≤ B/2 := by
  classical
  let Z := ∑ j, w j
  let rest := Finset.univ.erase i
  have hp : 0 < Z := Finset.sum_pos (fun j _ => hw j) ⟨i,Finset.mem_univ _⟩
  have hB := (abs_nonneg _).trans (hd i)
  have hz : (∑ j ∈ rest, w j) + w i = Z :=
    Finset.sum_erase_add _ _ (Finset.mem_univ _)
  have heq : w i * d i * (∑ j, w j) - w i * (∑ j, w j * d j) =
      ∑ j ∈ rest, w i * w j * (d i - d j) := by
    unfold Z at hz
    rw [← Finset.sum_erase_add _ (fun j => w j * d j) (Finset.mem_univ i), ← hz]
    dsimp [rest]
    simp only [mul_sub, Finset.sum_sub_distrib, mul_assoc, ← Finset.mul_sum, ← Finset.sum_mul]
    ring
  rw [abs_div, abs_of_pos (pow_pos hp 2), div_le_iff₀ (pow_pos hp 2), heq]
  calc
    _ ≤ ∑ j ∈ rest, |w i * w j * (d i - d j)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ rest, w i * w j * (2*B) := by
      apply Finset.sum_le_sum
      intro j _
      rw [abs_mul, abs_of_pos (mul_pos (hw i) (hw j))]
      exact mul_le_mul_of_nonneg_left (by linarith [abs_sub (d i) (d j), hd i, hd j])
        (mul_pos (hw i) (hw j)).le
    _ ≤ _ := by
      rw [← Finset.sum_mul, ← Finset.mul_sum, ← hz]
      linarith [mul_nonneg hB (sq_nonneg ((∑ j ∈ rest, w j) - w i))]

/-- S3. Apply the scalar mean value theorem on the logit segment, separately
to every requested output. The same B works for every component.
paper-proof
Ledger: Theory.Foundations.Bridge.softmaxStable
Paper: docs/tex/si_rgat_paper.tex#lem:softmax-stability
-/
theorem softmaxStable (x y : ι → ℝ) (i : ι) {B : ℝ} (h : ∀ j, |y j - x j| ≤ B) :
    |mass y i - mass x i| ≤ B / 2 := by
  let d j := y j - x j
  let w j (s : ℝ) := exp (x j + s * d j)
  let Z (s : ℝ) := ∑ j, w j s
  let D s := (w i s * d i * Z s - w i s * (∑ j, w j s * d j)) / Z s ^ 2
  have hd (s : ℝ) : HasDerivAt (fun t => w i t / Z t) (D s) s := by
    have hw (j : ι) : HasDerivAt (w j) (w j s * d j) s := by
      simpa [w] using (((hasDerivAt_id' s).mul_const (d j)).const_add (x j)).exp
    have hz : HasDerivAt Z (∑ j, w j s * d j) s := HasDerivAt.fun_sum fun j _ => hw j
    have hp : 0 < Z s := Finset.sum_pos (fun j _ => exp_pos _) ⟨i,Finset.mem_univ _⟩
    exact (hw i).div hz hp.ne'
  obtain ⟨s,_,hs⟩ := exists_hasDerivAt_eq_slope _ D zero_lt_one
    (continuous_iff_continuousAt.mpr fun t => (hd t).continuousAt).continuousOn (fun t _ => hd t)
  have b : |D s| ≤ B / 2 := tangentBound (fun j => w j s) d i (fun _ => exp_pos _) h
  rw [hs] at b
  simpa [Z, w, d, mass, RGAT.Theory.Foundations.Prerequisites.Gibbs.Z] using b

/-- Main manuscript. Gaussian logits differ by the query and key norm biases.
paper-proof
Ledger: Theory.Foundations.Bridge.gaussianIdentity
Paper: docs/tex/rgat_paper.tex#thm:gaussian
-/
theorem gaussianIdentity (u v : V) (τ : ℝ) :
    inner ℝ u v / τ = -‖u-v‖^2 / (2*τ) + ‖u‖^2 / (2*τ) + ‖v‖^2 / (2*τ) := by
  rw [norm_sub_sq_real]
  ring

/-- Main manuscript. Only row-constant translations disappear under softmax.
helper-proof
Ledger: Theory.Foundations.Bridge.rowShift
Paper: docs/tex/rgat_paper.tex#thm:gaussian
-/
theorem rowShift (x : ι → ℝ) (c : ℝ) (i : ι) :
    mass (fun j => x j + c) i = mass x i := by
  simp only [mass, RGAT.Theory.Foundations.Prerequisites.Gibbs.Z, exp_add, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (exp_pos c).ne'

/-- Main manuscript. A common key norm removes the remaining modulation.
helper-proof
Ledger: Theory.Foundations.Bridge.gaussianWeights
Paper: docs/tex/rgat_paper.tex#thm:gaussian
-/
theorem gaussianWeights (u : V) (k : ι → V) (r τ : ℝ)
    (h : ∀ j, ‖k j‖^2 = r) (i : ι) :
    mass (fun j => inner ℝ u (k j) / τ) i =
      mass (fun j => -‖u-k j‖^2 / (2*τ)) i := by
  simp_rw [gaussianIdentity, h]
  exact (rowShift (fun j => -‖u-k j‖^2 / (2*τ) + ‖u‖^2/(2*τ)) (r/(2*τ)) i).trans
    (rowShift _ _ _)

/-- S4. The double angle gives coefficient four in front of the dot
product. This expansion retains the absolute scale of the temperature.
Strengthening: v2 bridge-factor Theory.Foundations.Bridge.factorMismatch
helper-proof
Ledger: Theory.Foundations.Bridge.correctedExpansion
Paper: docs/tex/si_rgat_paper.tex#thm:bridge
-/
theorem correctedExpansion {ε τ : ℝ} (u v : V) (hu : ‖u‖ ≤ ε) (hv : ‖v‖ ≤ ε)
    (hτ : 0 < τ) :
    |-(distance u v)^2 / (2*τ) -
      (4 * inner ℝ u v / τ - 2 * ‖u‖^2 / τ - 2 * ‖v‖^2 / τ)| ≤ 32 * ε^4 / τ := by
  rw [show -(distance u v)^2 / (2*τ) -
      (4 * inner ℝ u v / τ - 2 * ‖u‖^2 / τ - 2 * ‖v‖^2 / τ) =
      -(distance u v ^ 2 - 4 * ‖u-v‖^2) / (2*τ) by rw [norm_sub_sq_real]; ring]
  rw [abs_div, abs_neg, abs_of_pos (by positivity : 0 < 2*τ), div_le_div_iff₀ (by positivity) hτ]
  linarith [mul_le_mul_of_nonneg_right (uniformAngle u v hu hv) hτ.le]

/-- S4. Uniform entrywise bound at the manuscript's unmodified temperature.
No dependence on support cardinality or on a BCH convergence radius.
helper-proof
Ledger: Theory.Foundations.Bridge.headBridge
Paper: docs/tex/si_rgat_paper.tex#thm:bridge
-/
theorem headBridge {ε τ τ₀ : ℝ} (q : V) (k : ι → V) (hq : ‖q‖ ≤ ε)
    (hk : ∀ j, ‖k j‖ ≤ ε) (ht : 0 < τ₀) (ht' : τ₀ ≤ τ) (i : ι) :
    |mass (fun j => -distance q (k j)^2 / (2*τ)) i -
      mass (fun j => inner ℝ q (k j) / τ) i| ≤ 9 / (2*τ₀) * ε^2 := by
  rw [show 9 / (2*τ₀) * ε^2 = (9 * ε^2 / τ₀) / 2 by ring]
  apply softmaxStable
  intro j
  have hτ := ht.trans_le ht'
  have he := (norm_nonneg _).trans hq
  have hd : 0 ≤ distance q (k j) := mul_nonneg (by norm_num) (arccos_nonneg _)
  have hd' : distance q (k j) ≤ 4*ε := by
    rw [distance]
    linarith [angularBound q (k j), hk j]
  have hi := (abs_real_inner_le_norm q (k j)).trans
    (mul_le_mul hq (hk j) (norm_nonneg _) he)
  apply (abs_sub _ _).trans
  rw [abs_div, abs_div, abs_neg, abs_of_nonneg (sq_nonneg _),
    abs_of_pos (by positivity : 0 < 2*τ), abs_of_pos hτ]
  apply le_trans _ (div_le_div_of_nonneg_left (by positivity : 0 ≤ 9*ε^2) ht ht')
  field_simp
  linarith [pow_le_pow_left₀ hd hd' 2]

/-- S4. Each new layer can introduce its own error in addition to
propagating the previous deviation.
helper-proof
Ledger: Theory.Foundations.Bridge.layerError
Paper: docs/tex/si_rgat_paper.tex#thm:bridge
-/
theorem layerError {X : Type} [PseudoMetricSpace X] (F G : X → X)
    (x y : X) (L δ : ℝ) (lip : ∀ a b, dist (F a) (F b) ≤ L * dist a b)
    (inject : dist (F y) (G y) ≤ δ) :
    dist (F x) (G y) ≤ L * dist x y + δ :=
  (dist_triangle _ (F y) _).trans (add_le_add (lip x y) inject)

/-- S4. With local errors δₙ ε² the depth coefficient obeys the affine
recurrence Cₙ₊₁ = Lₙ Cₙ + δₙ.
Strengthening: v2 bridge-stack Theory.Foundations.Bridge.stackMismatch
paper-proof
Ledger: Theory.Foundations.Bridge.stackBridge
Paper: docs/tex/si_rgat_paper.tex#thm:bridge
-/
theorem stackBridge (Δ L δ C : ℕ → ℝ) (ε : ℝ) (initial : Δ 0 ≤ C 0 * ε^2)
    (pos : ∀ n, 0 ≤ L n) (step : ∀ n, Δ (n+1) ≤ L n * Δ n + δ n * ε^2)
    (recurrence : ∀ n, C (n+1) = L n * C n + δ n) (n : ℕ) :
    Δ n ≤ C n * ε^2 := by
  induction n with
  | zero => exact initial
  | succ n ih =>
    apply (step n).trans
    rw [recurrence, add_mul, mul_assoc]
    exact add_le_add_left (mul_le_mul_of_nonneg_left ih (pos n)) _

/-- S4. A single perturbed head followed by shared downstream maps
admits the original product-only constant.
helper-proof
Ledger: Theory.Foundations.Bridge.sharedStack
Paper: docs/tex/si_rgat_paper.tex#thm:bridge
-/
theorem sharedStack (Δ L : ℕ → ℝ) (C ε : ℝ) (initial : Δ 0 ≤ C * ε^2)
    (pos : ∀ n, 0 ≤ L n) (step : ∀ n, Δ (n+1) ≤ L n * Δ n) (n : ℕ) :
    Δ n ≤ C * (∏ i ∈ Finset.range n, L i) * ε^2 := by
  induction n with
  | zero => simpa using initial
  | succ n ih =>
    rw [Finset.prod_range_succ]
    apply (step n).trans
    apply (mul_le_mul_of_nonneg_left ih (pos n)).trans
    exact le_of_eq (by ring)

/-- A calibrated comparison cancels the quadratic discrepancy. The
geometric temperature is four times the dot-product temperature.
paper-proof
Ledger: Theory.Foundations.Bridge.calibrated
Paper: docs/tex/rgat_paper.tex#thm:calibrated
-/
theorem calibrated {ε τ : ℝ} (q : V) (k : ι → V) (hq : ‖q‖ ≤ ε)
    (hk : ∀ j, ‖k j‖ ≤ ε) (ht : 0 < τ) (i : ι) :
    |mass (fun j => -distance q (k j)^2 / (2*(4*τ)) + ‖k j‖^2/(2*τ)) i -
      mass (fun j => inner ℝ q (k j) / τ) i| ≤ 4*ε^4 / τ := by
  rw [← rowShift (fun j => inner ℝ q (k j) / τ) (-‖q‖^2 / (2*τ)) i]
  rw [show 4*ε^4 / τ = (8*ε^4/τ)/2 by ring]
  apply softmaxStable
  intro j
  have he := correctedExpansion q (k j) hq (hk j) ht
  rw [show -distance q (k j)^2 / (2*(4*τ)) + ‖k j‖^2/(2*τ) -
      (inner ℝ q (k j) / τ + -‖q‖^2 / (2*τ)) =
      (-(distance q (k j))^2 / (2*τ) -
        (4*inner ℝ q (k j)/τ - 2*‖q‖^2/τ - 2*‖k j‖^2/τ)) / 4 by ring]
  rw [abs_div, abs_of_pos (by norm_num : (0:ℝ)<4)]
  exact (div_le_div_of_nonneg_right he (by norm_num : (0:ℝ) ≤ 4)).trans_eq (by ring)

/-- Key-norm homogeneity makes the calibration bias row-constant.
helper-proof
Ledger: Theory.Foundations.Bridge.calibratedEqualNorm
Paper: docs/tex/rgat_paper.tex#thm:calibrated
-/
theorem calibratedEqualNorm {ε τ : ℝ} (q : V) (k : ι → V) (hq : ‖q‖ ≤ ε)
    (hk : ∀ j, ‖k j‖ ≤ ε) (ht : 0 < τ) (i : ι) (r : ℝ)
    (same : ∀ j, ‖k j‖^2 = r) :
    |mass (fun j => -distance q (k j)^2 / (2*(4*τ))) i -
      mass (fun j => inner ℝ q (k j) / τ) i| ≤ 4*ε^4 / τ := by
  have h := calibrated q k hq hk ht i
  simp_rw [same] at h
  rw [rowShift (fun j => -distance q (k j)^2 / (2*(4*τ))) (r/(2*τ)) i] at h
  exact h

/-- Equality of normalized rows has exactly one ambiguity, an additive constant.
paper-proof
Ledger: Theory.Foundations.Bridge.rowIff
Paper: docs/tex/rgat_paper.tex#thm:exact-row
-/
theorem rowIff (x y : ι → ℝ) :
    mass x = mass y ↔ ∃ c : ℝ, ∀ j, x j = y j + c := by
  constructor
  · intro h
    refine ⟨log (Z x) - log (Z y), ?_⟩
    intro j
    have zpos (t : ι → ℝ) : 0 < Z t :=
      Finset.sum_pos (fun _ _ => exp_pos _) ⟨j, Finset.mem_univ _⟩
    have he := congrArg Real.log (congrFun h j)
    rw [mass, mass, log_div (exp_pos _).ne' (zpos _).ne',
      log_div (exp_pos _).ne' (zpos _).ne', log_exp, log_exp] at he
    linarith
  · rintro ⟨c,h⟩
    rw [show x = fun j => y j + c from funext h]
    exact funext (rowShift y c)

/-- All scalar transports distinguish attention rows, by testing indicator values.
helper-proof
Ledger: Theory.Foundations.Bridge.transportIff
Paper: docs/tex/rgat_paper.tex#thm:exact-row
-/
theorem transportIff (x y : ι → ℝ) :
    (∀ v : ι → ℝ, ∑ i, mass x i * v i = ∑ i, mass y i * v i) ↔ mass x = mass y := by
  classical
  constructor
  · intro h
    funext j
    simpa using h (fun i => if i = j then 1 else 0)
  · intro h v
    rw [h]

/-- The signed defect restores the exact geometric logit in any chart.
helper-proof
Ledger: Theory.Foundations.Bridge.exactLogit
Paper: docs/tex/rgat_paper.tex#thm:exact-bridge
-/
theorem exactLogit (T τ : ℝ) (q k : V) :
    -distance q k ^ 2 / (2*T) =
      inner ℝ q k / τ + adjustment T τ q k + -(2 * ‖q‖^2 / T) := by
  rw [adjustment, residual, norm_sub_sq_real]
  ring

/-- Correct in either direction without a small-angle or equal-norm assumption.
Strengthening: v2 bridge-factor Theory.Foundations.Bridge.factorMismatch
paper-proof
Ledger: Theory.Foundations.Bridge.exactBridge
Paper: docs/tex/rgat_paper.tex#thm:exact-bridge
-/
theorem exactBridge (T τ : ℝ) (q : V) (k : ι → V) :
    mass (fun j => -distance q (k j)^2 / (2*T)) =
      mass (fun j => inner ℝ q (k j) / τ + adjustment T τ q (k j)) ∧
    mass (fun j => -distance q (k j)^2 / (2*T) - adjustment T τ q (k j)) =
      mass (fun j => inner ℝ q (k j) / τ) := by
  constructor <;> apply (rowIff _ _).mpr <;> refine ⟨-(2 * ‖q‖^2 / T), ?_⟩
  · intro j
    exact exactLogit _ _ _ _
  · intro j
    rw [exactLogit T τ]
    ring

/-- The entire family of valid corrections differs by a constant on the support.
helper-proof
Ledger: Theory.Foundations.Bridge.correctionIff
Paper: docs/tex/rgat_paper.tex#thm:exact-bridge
-/
theorem correctionIff (T τ : ℝ) (q : V) (k : ι → V) (b : ι → ℝ) :
    mass (fun j => -distance q (k j)^2 / (2*T)) =
      mass (fun j => inner ℝ q (k j) / τ + b j) ↔
    ∃ c : ℝ, ∀ j, adjustment T τ q (k j) - b j = c := by
  rw [(exactBridge T τ q k).1, rowIff]
  apply exists_congr
  intro c
  apply forall_congr'
  intro j
  constructor <;> intro h <;> linarith

/-- Exact agreement of the unmodified heads at arbitrary positive temperatures.
Strengthening: v2 bridge-factor Theory.Foundations.Bridge.factorMismatch
helper-proof
Ledger: Theory.Foundations.Bridge.unmodifiedIff
Paper: docs/tex/rgat_paper.tex#thm:exact-bridge
-/
theorem unmodifiedIff (T τ : ℝ) (q : V) (k : ι → V) :
    mass (fun j => -distance q (k j)^2 / (2*T)) =
      mass (fun j => inner ℝ q (k j) / τ) ↔
    ∃ c : ℝ, ∀ j, adjustment T τ q (k j) = c := by
  simpa using correctionIff T τ q k (fun _ => 0)

/-- Support-indexed dot-product extension. One anchor removes the redundant
coordinate, and the other key features are indicators independent of the query.
Strengthening: v2 bridge-factor Theory.Foundations.Bridge.factorMismatch
paper-proof
Ledger: Theory.Foundations.Bridge.exactLift
Paper: docs/tex/rgat_paper.tex#thm:exact-lift
-/
theorem exactLift [DecidableEq ι] (x b : ι → ℝ) (a : ι) :
    mass (fun i => x i + ∑ j ∈ Finset.univ.erase a,
      (b j - b a) * (if i = j then 1 else 0)) = mass (fun i => x i + b i) := by
  apply (rowIff _ _).mpr
  refine ⟨-b a, ?_⟩
  intro i
  by_cases h : i = a
  · subst i
    simp
  · simp [h]
    ring

/-- State equality at every depth, with any number of heads or query rows,
under shared initial data, support, value transport and state evolution.
Strengthening: v2 bridge-stack Theory.Foundations.Bridge.stackMismatch
paper-proof
Ledger: Theory.Foundations.Bridge.exactStack
Paper: docs/tex/rgat_paper.tex#thm:exact-stack
-/
theorem exactStack {X H : Type} (x y : ℕ → X) (r s : ℕ → X → H → ι → ℝ)
    (read : ℕ → X → (H → ι → ℝ) → X) (init : x 0 = y 0)
    (hx : ∀ n, x (n+1) = read n (x n) (fun h => mass (r n (x n) h)))
    (hy : ∀ n, y (n+1) = read n (y n) (fun h => mass (s n (y n) h)))
    (agree : ∀ n h, ∃ c : ℝ, ∀ i, r n (x n) h i = s n (x n) h i + c)
    (n : ℕ) : x n = y n := by
  induction n with
  | zero => exact init
  | succ n ih =>
    have same : (fun h => mass (r n (x n) h)) = fun h => mass (s n (x n) h) :=
      funext fun h => (rowIff _ _).mpr (agree n h)
    rw [hx, hy, ← ih, same]

/-- Before the first quotient cut, Cauchy–Schwarz equality forces zero residual.
helper-proof
Ledger: Theory.Foundations.Bridge.axialResidual
Paper: docs/tex/rgat_paper.tex#thm:exact-axis
-/
theorem axialResidual (q k : V) (axis : |inner ℝ q k| = ‖q‖*‖k‖)
    (cut : ‖q-k‖ ≤ π/2) : residual q k = 0 := by
  have sc (r : ℝ) : sin r = sinc r * r := by
    by_cases h : r = 0
    · simp [h]
    rw [sinc_of_ne_zero h, div_mul_cancel₀ _ h]
  have h : rotorDot q k = cos ‖q-k‖ := by
    rcases le_total 0 (inner ℝ q k) with hp|hn
    · rw [abs_of_nonneg hp] at axis
      have he : ‖q-k‖ = |‖q‖-‖k‖| := by
        apply (sq_eq_sq₀ (norm_nonneg _) (abs_nonneg _)).mp
        rw [norm_sub_sq_real, axis, sq_abs]
        ring
      rw [rotorDot, he, cos_abs, cos_sub, axis, sc, sc ‖k‖]
      ring
    · rw [abs_of_nonpos hn] at axis
      have he : ‖q-k‖ = ‖q‖+‖k‖ := by
        apply (sq_eq_sq₀ (norm_nonneg _) (by positivity)).mp
        rw [norm_sub_sq_real]
        nlinarith
      rw [rotorDot, he, cos_add, show inner ℝ q k = -(‖q‖ * ‖k‖) by linarith, sc, sc ‖k‖]
      ring
  rw [residual, distance, h, abs_of_nonneg
    (cos_nonneg_of_neg_pi_div_two_le_of_le (by linarith [pi_pos, norm_nonneg (q-k)]) cut),
    arccos_cos (norm_nonneg _) (by linarith [pi_pos])]
  ring

/-- A finite-angle, uncorrected dot-product representation on an axis
with a common key radius and geometric temperature four times the Euclidean one.
Strengthening: v2 bridge-factor Theory.Foundations.Bridge.factorMismatch
paper-proof
Ledger: Theory.Foundations.Bridge.exactAxis
Paper: docs/tex/rgat_paper.tex#thm:exact-axis
-/
theorem exactAxis (τ r : ℝ) (q : V) (k : ι → V)
    (axis : ∀ j, |inner ℝ q (k j)| = ‖q‖*‖k j‖)
    (cut : ∀ j, ‖q-k j‖ ≤ π/2) (same : ∀ j, ‖k j‖^2 = r) :
    mass (fun j => -distance q (k j)^2 / (2*(4*τ))) =
      mass (fun j => inner ℝ q (k j) / τ) := by
  apply (unmodifiedIff _ _ _ _).mpr
  refine ⟨-r / (2*τ), ?_⟩
  intro j
  rw [adjustment, axialResidual q (k j) (axis j) (cut j), same]
  ring

end RGAT.Theory.Foundations.Bridge
