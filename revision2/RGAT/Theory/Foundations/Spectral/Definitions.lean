import RGAT.Theory.Foundations.Prerequisites.Gibbs

namespace RGAT.Theory.Foundations.Spectral
open RGAT.Theory.Foundations.Prerequisites.Gibbs

/-- Transport a row distribution through a square finite attention kernel.
helper-proof
helper-definition
Ledger: Theory.Foundations.Spectral.push
Paper: docs/tex/rgat_paper.tex#thm:spectral
-/
noncomputable def push {I : Type*} [Fintype I] (s : I → I → ℝ) (x : I → ℝ) (j : I) :=
  ∑ i, x i * mass (s i) j

end RGAT.Theory.Foundations.Spectral
