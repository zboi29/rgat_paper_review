import RGAT.Theory.Foundations.Prerequisites.Gibbs

/-! Revised SI S5–S8. A finite Gibbs row determines the full and conditional reads. -/
namespace RGAT.Theory.Foundations.Diffusion
open RGAT.Theory.Foundations.Prerequisites.Gibbs
variable {I V : Type*} [Fintype I] [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Finite normalized sum on a candidate set. At zero mass the totalized
inverse returns zero, never a conditional probability distribution.
helper-proof
paper-definition
Ledger: Theory.Foundations.Diffusion.conditional
Paper: docs/tex/si_rgat_paper.tex#lem:trunc-id
-/
noncomputable def conditional (w : I → ℝ) (v : I → V) (s : Finset I) : V :=
  (∑ i ∈ s, w i)⁻¹ • ∑ i ∈ s, w i • v i

/-- One complete normalized GSM row acting on a vector field.
helper-proof
paper-definition
Ledger: Theory.Foundations.Diffusion.read
Paper: docs/tex/si_rgat_paper.tex#thm:markov
-/
noncomputable def read (s : I → ℝ) (v : I → V) : V := ∑ i, mass s i • v i

end RGAT.Theory.Foundations.Diffusion
