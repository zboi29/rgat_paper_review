import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Analysis.SpecialFunctions.Exp

/-! Projective distance and alignment dynamics of S1 and S10–S11.
The real inner-product model includes S³ by taking Euclidean four-space. -/

noncomputable section
namespace RGAT.Theory.Foundations.Alignment
open Real
open scoped RealInnerProductSpace
variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- Physical rotation angle using the unoriented representative.
helper-proof
paper-definition
Paper: docs/tex/si_rgat_paper.tex#lem:sign-invariance
Ledger: Theory.Foundations.Alignment.distance
-/
def distance (q r : V) : ℝ := 2 * arccos |⟪q,r⟫|

/-- Single-target projective alignment energy.
helper-proof
paper-definition
Paper: docs/tex/si_rgat_paper.tex#thm:geo-grad
Ledger: Theory.Foundations.Alignment.objective
-/
def objective (q r : V) : ℝ := distance q r ^ 2 / 2

/-- Angle of a negative-gradient trajectory measured from the chosen lift.
helper-proof
helper-definition
Paper: docs/tex/si_rgat_paper.tex#cor:geo-align
Ledger: Theory.Foundations.Alignment.phase
-/
def phase (a t : ℝ) : ℝ := a * exp (-4 * t)

/-- A great-circle arc from an orthonormal frame. The first vector is the target.
helper-proof
helper-definition
Paper: docs/tex/si_rgat_paper.tex#cor:geo-align
Ledger: Theory.Foundations.Alignment.arc
-/
def arc (r u : V) (a : ℝ) : V := cos a • r + sin a • u

end RGAT.Theory.Foundations.Alignment
