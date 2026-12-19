import RGAT.Theory.Foundations.Prerequisites.Gibbs
import Mathlib.LinearAlgebra.FiniteDimensional.Basic

/-!
# Shared-key feature width
Paper: docs/tex/rgat_paper.tex#thm:minimum-width

The original score stays fixed. Only extra coordinates count toward width.
-/

namespace RGAT.Theory.Foundations.Width
open RGAT.Theory.Foundations.Prerequisites.Gibbs
variable {A J : Type}

/-- Row space of geometric corrections measured relative to one key.
helper-proof
paper-definition
Ledger: Theory.Foundations.Width.shifts
Paper: docs/tex/rgat_paper.tex#thm:minimum-width
-/
noncomputable def shifts (b : A → J → ℝ) (a : J) : Submodule ℝ (J → ℝ) :=
  Submodule.span ℝ (Set.range fun i j => b i j - b i a)

/-- One common key map realizes every target law after extending the base score.
helper-proof
paper-definition
Ledger: Theory.Foundations.Width.realizes
Paper: docs/tex/rgat_paper.tex#thm:minimum-width
-/
def realizes [Fintype J] (x b : A → J → ℝ) (d : ℕ) : Prop :=
  ∃ (u : A → Fin d → ℝ) (v : Fin d → J → ℝ),
    ∀ i, mass (fun j => x i j + ∑ k, u i k * v k j) = mass (fun j => x i j + b i j)

end RGAT.Theory.Foundations.Width
