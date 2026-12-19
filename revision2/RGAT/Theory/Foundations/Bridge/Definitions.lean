import Mathlib.Analysis.SpecialFunctions.Trigonometric.Sinc
import Mathlib.Analysis.SpecialFunctions.Trigonometric.InverseDeriv
import Mathlib.Analysis.InnerProductSpace.PiL2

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

variable {V : Type} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- SI Definitions. Dot product of the embedded exponentials, before sign quotient.
helper-proof
paper-definition
Ledger: Theory.Foundations.Bridge.rotorDot
Paper: docs/tex/si_rgat_paper.tex#lem:small-angle
-/
noncomputable def rotorDot (u v : V) :=
  cos ‖u‖ * cos ‖v‖ + sinc ‖u‖ * sinc ‖v‖ * inner ℝ u v

/-- SI Definitions. The double angle measures the rotation distance.
helper-proof
paper-definition
Ledger: Theory.Foundations.Bridge.distance
Paper: docs/tex/si_rgat_paper.tex#lem:small-angle
-/
noncomputable def distance (u v : V) := 2 * arccos |rotorDot u v|

/-- Exact defect of the tangent square at rotation scale, including changes of lift.
helper-proof
paper-definition
Ledger: Theory.Foundations.Bridge.residual
Paper: docs/tex/rgat_paper.tex#thm:exact-bridge
-/
noncomputable def residual (q k : V) := distance q k ^ 2 - 4 * ‖q-k‖^2

/-- Logit correction from a dot product at τ to geometric energy at T.
The row-constant query term is omitted.
helper-proof
paper-definition
Ledger: Theory.Foundations.Bridge.adjustment
Paper: docs/tex/rgat_paper.tex#thm:exact-bridge
-/
noncomputable def adjustment (T τ : ℝ) (q k : V) :=
  (4/T - 1/τ) * inner ℝ q k - 2 * ‖k‖^2 / T - residual q k / (2*T)

end RGAT.Theory.Foundations.Bridge
