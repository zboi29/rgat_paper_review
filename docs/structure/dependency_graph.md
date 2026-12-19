# Lean module dependencies

The [root project](../../lakefile.toml) and [revised project](../../revision2/lakefile.toml)
build independently. The outlines list local imports and omit library modules.
See the [file summaries](file_summaries.md) for mathematical roles.

## Revised edition · Lean 4.28.0

`RGAT` imports `RGAT.Comparison`, which imports `RGAT.Theory.Foundations`.
The [Foundations module](../../revision2/RGAT/Theory/Foundations.lean) imports
the following modules. Names here omit the `RGAT.Theory.Foundations.` prefix.

| Module | Direct local imports |
| --- | --- |
| Alignment | Alignment.Definitions, Prerequisites.SphericalGeometry |
| Bridge | Prerequisites.Gibbs, Bridge.Definitions, Bridge.Counterexamples |
| Depth | Prerequisites.Composition |
| Depth.Analytic | Depth |
| Depth.Counterexamples | Depth |
| Diffusion | Diffusion.Definitions, Prerequisites.RetainedSupport |
| Extremizers | Diffusion |
| ReadTransfer | Bridge, Diffusion |
| Sharp | Depth.Counterexamples |
| Spectral | Diffusion, Spectral.Definitions |
| Spin | Bridge, Diffusion, Alignment.Definitions |
| Width | Width.Definitions, Bridge |

`Bridge.Counterexamples` imports `Bridge.Definitions`. The definitions
modules under Diffusion, Spectral and Width each import `Prerequisites.Gibbs`.

## First edition · Lean 4.24.0

`RgatPaperProofs` imports `RgatPaperProofs.Main`. The four branches below
share the geometry and attention modules.

```
RgatPaperProofs.Main
  -> RgatPaperProofs.Geometry
     -> RgatPaperProofs.Geometry.Basic
     -> RgatPaperProofs.Geometry.ExpApprox
     -> RgatPaperProofs.Geometry.SmallAngle (imports Basic, ExpApprox)
  -> RgatPaperProofs.Attention
     -> RgatPaperProofs.Attention.Softmax (imports Geometry)
     -> RgatPaperProofs.Attention.Logits (imports Geometry, Attention.Softmax)
  -> RgatPaperProofs.Transformers
     -> RgatPaperProofs.Transformers.Statements (imports Attention)
  -> RgatPaperProofs.Gradients
     -> RgatPaperProofs.Gradients.Statements (imports Attention, Transformers)
     -> RgatPaperProofs.Gradients.Proofs (imports Gradients.Statements, Attention, Transformers)
```
