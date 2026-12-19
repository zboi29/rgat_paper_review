import RGAT.Comparison

/-! Check that each published result, witness and replacement is exported. -/

-- foundations: thm:gaussian
#check RGAT.Theory.Foundations.Bridge.gaussianIdentity
#check RGAT.Theory.Foundations.Bridge.rowShift
#check RGAT.Theory.Foundations.Bridge.gaussianWeights

-- foundations: lem:small-angle
#check RGAT.Theory.Foundations.Bridge.smallAngle
#check RGAT.Theory.Foundations.Bridge.interpolation
#check RGAT.Theory.Foundations.Bridge.cosineError
#check RGAT.Theory.Foundations.Bridge.angularBound
#check RGAT.Theory.Foundations.Bridge.uniformAngle
#check RGAT.Theory.Foundations.Spin.exp_sinc
#check RGAT.Theory.Foundations.Spin.exp_inner

-- foundations: lem:softmax-stability
#check RGAT.Theory.Foundations.Bridge.softmaxStable
#check RGAT.Theory.Foundations.Bridge.tangentBound
#check RGAT.Theory.Foundations.Extremizers.balanced_slope

-- foundations: thm:bridge
#check RGAT.Theory.Foundations.ReadTransfer.coordinate
#check RGAT.Theory.Foundations.Bridge.headBridge
#check RGAT.Theory.Foundations.Bridge.correctedExpansion
#check RGAT.Theory.Foundations.Bridge.layerError
#check RGAT.Theory.Foundations.Bridge.stackBridge
#check RGAT.Theory.Foundations.Bridge.sharedStack
#check RGAT.Theory.Foundations.ReadTransfer.deviation
#check RGAT.Theory.Foundations.ReadTransfer.row_l1
#check RGAT.Theory.Foundations.ReadTransfer.read_stability
#check RGAT.Theory.Foundations.ReadTransfer.centered
#check RGAT.Theory.Foundations.ReadTransfer.matched
#check RGAT.Theory.Foundations.ReadTransfer.calibrated
#check RGAT.Theory.Foundations.ReadTransfer.equal_norm

-- foundations: thm:calibrated
#check RGAT.Theory.Foundations.Bridge.calibrated
#check RGAT.Theory.Foundations.Bridge.calibratedEqualNorm
#check RGAT.Theory.Foundations.ReadTransfer.calibrated
#check RGAT.Theory.Foundations.ReadTransfer.equal_norm

-- foundations: thm:exact-row
#check RGAT.Theory.Foundations.Bridge.rowIff
#check RGAT.Theory.Foundations.Bridge.transportIff

-- foundations: thm:exact-bridge
#check RGAT.Theory.Foundations.Bridge.exactBridge
#check RGAT.Theory.Foundations.Bridge.exactLogit
#check RGAT.Theory.Foundations.Bridge.correctionIff
#check RGAT.Theory.Foundations.Bridge.unmodifiedIff
#check RGAT.Theory.Foundations.Spin.exp_distance
#check RGAT.Theory.Foundations.Spin.exp_bridge

-- foundations: thm:exact-axis
#check RGAT.Theory.Foundations.Bridge.exactAxis
#check RGAT.Theory.Foundations.Bridge.axialResidual

-- foundations: thm:exact-lift
#check RGAT.Theory.Foundations.Bridge.exactLift

-- foundations: thm:minimum-width
#check RGAT.Theory.Foundations.Width.optimal
#check RGAT.Theory.Foundations.Width.lower
#check RGAT.Theory.Foundations.Width.anchor_independent
#check RGAT.Theory.Foundations.Bridge.rowIff
#check RGAT.Theory.Foundations.Width.log_odds
#check RGAT.Theory.Foundations.Width.capacity

-- foundations: thm:exact-stack
#check RGAT.Theory.Foundations.Bridge.exactStack

-- foundations: thm:spectral
#check RGAT.Theory.Foundations.Spectral.stationary
#check RGAT.Theory.Foundations.Spectral.simplex
#check RGAT.Theory.Foundations.Spectral.contraction
#check RGAT.Theory.Foundations.Spectral.constant
#check RGAT.Theory.Foundations.Spectral.disk

-- foundations: thm:stack
#check RGAT.Theory.Foundations.Bridge.stackBridge
#check RGAT.Theory.Foundations.Bridge.layerError
#check RGAT.Theory.Foundations.Bridge.sharedStack
#check RGAT.Theory.Foundations.ReadTransfer.sparse_transfer

-- foundations: thm:depth-curv
#check RGAT.Theory.Foundations.Depth.quaternion_generator
#check RGAT.Theory.Foundations.Depth.generator
#check RGAT.Theory.Foundations.Depth.accumulation
#check RGAT.Theory.Foundations.Depth.commutator_bound

-- supplement: prop:bracket-scale
#check RGAT.Theory.Foundations.Depth.bracket_scale
#check RGAT.Theory.Foundations.Depth.ij_witness

-- supplement: lem:sign-invariance
#check RGAT.Theory.Foundations.Alignment.sign_invariance

-- supplement: lem:small-angle
#check RGAT.Theory.Foundations.Bridge.smallAngle
#check RGAT.Theory.Foundations.Bridge.interpolation
#check RGAT.Theory.Foundations.Bridge.cosineError
#check RGAT.Theory.Foundations.Bridge.angularBound
#check RGAT.Theory.Foundations.Bridge.uniformAngle
#check RGAT.Theory.Foundations.Spin.exp_sinc
#check RGAT.Theory.Foundations.Spin.exp_inner

-- supplement: lem:softmax-stability
#check RGAT.Theory.Foundations.Bridge.softmaxStable
#check RGAT.Theory.Foundations.Bridge.tangentBound
#check RGAT.Theory.Foundations.Extremizers.balanced_slope

-- supplement: thm:bridge
#check RGAT.Theory.Foundations.ReadTransfer.coordinate
#check RGAT.Theory.Foundations.Bridge.headBridge
#check RGAT.Theory.Foundations.Bridge.correctedExpansion
#check RGAT.Theory.Foundations.Bridge.layerError
#check RGAT.Theory.Foundations.Bridge.stackBridge
#check RGAT.Theory.Foundations.Bridge.sharedStack
#check RGAT.Theory.Foundations.ReadTransfer.deviation
#check RGAT.Theory.Foundations.ReadTransfer.row_l1
#check RGAT.Theory.Foundations.ReadTransfer.read_stability
#check RGAT.Theory.Foundations.ReadTransfer.centered
#check RGAT.Theory.Foundations.ReadTransfer.matched
#check RGAT.Theory.Foundations.ReadTransfer.calibrated
#check RGAT.Theory.Foundations.ReadTransfer.equal_norm
#check RGAT.Theory.Foundations.Bridge.exactLogit
#check RGAT.Theory.Foundations.Bridge.exactBridge
#check RGAT.Theory.Foundations.Bridge.correctionIff
#check RGAT.Theory.Foundations.Spin.exp_distance
#check RGAT.Theory.Foundations.Spin.exp_bridge

-- supplement: thm:markov
#check RGAT.Theory.Foundations.Diffusion.markov

-- supplement: cor:nonexpansive
#check RGAT.Theory.Foundations.Diffusion.nonexpansive
#check RGAT.Theory.Foundations.Diffusion.bounded
#check RGAT.Theory.Foundations.Diffusion.partial_norm

-- supplement: lem:trunc-id
#check RGAT.Theory.Foundations.Diffusion.truncation
#check RGAT.Theory.Foundations.Diffusion.restore
#check RGAT.Theory.Foundations.Prerequisites.RetainedSupport.discarded_residual

-- supplement: cor:trunc-bound
#check RGAT.Theory.Foundations.Diffusion.truncation_bound
#check RGAT.Theory.Foundations.Diffusion.conditional_bound
#check RGAT.Theory.Foundations.Extremizers.diameter_equality
#check RGAT.Theory.Foundations.ReadTransfer.sparse_transfer
#check RGAT.Theory.Foundations.Prerequisites.RetainedSupport.discarded_bound

-- supplement: thm:gauge-equiv
#check RGAT.Theory.Foundations.Diffusion.gauge
#check RGAT.Theory.Foundations.Spin.left_gauge
#check RGAT.Theory.Foundations.Spin.read_gauge

-- supplement: thm:geo-grad
#check RGAT.Theory.Foundations.Alignment.alignment_gradient
#check RGAT.Theory.Foundations.Alignment.unit_eq
#check RGAT.Theory.Foundations.Alignment.zero_iff
#check RGAT.Theory.Foundations.Alignment.minimizers

-- supplement: cor:geo-align
#check RGAT.Theory.Foundations.Alignment.alignment_flow
#check RGAT.Theory.Foundations.Alignment.frame
#check RGAT.Theory.Foundations.Alignment.phase_deriv
#check RGAT.Theory.Foundations.Alignment.phase_bounds
#check RGAT.Theory.Foundations.Alignment.arc_derivative
#check RGAT.Theory.Foundations.Alignment.arc_limit
#check RGAT.Theory.Foundations.Alignment.arc_inner
#check RGAT.Theory.Foundations.Alignment.multiplier
#check RGAT.Theory.Foundations.Alignment.dissipative
#check RGAT.Theory.Foundations.Alignment.flow_unique

-- supplement: lem:iter-bch
#check RGAT.Theory.Foundations.Depth.accumulation
#check RGAT.Theory.Foundations.Depth.ordered_jet
#check RGAT.Theory.Foundations.Depth.bootstrap
#check RGAT.Theory.Foundations.Depth.telescope
#check RGAT.Theory.Foundations.Depth.generator
#check RGAT.Theory.Foundations.Depth.mixed_remainder
#check RGAT.Theory.Foundations.Depth.quaternion_generator

-- supplement: thm:depth-curv
#check RGAT.Theory.Foundations.Depth.quaternion_generator
#check RGAT.Theory.Foundations.Depth.generator
#check RGAT.Theory.Foundations.Depth.accumulation
#check RGAT.Theory.Foundations.Depth.commutator_bound

-- supplement: cor:std-rotor
#check RGAT.Theory.Foundations.Depth.suffix_bound
#check RGAT.Theory.Foundations.Depth.geometric_lower
#check RGAT.Theory.Foundations.Depth.expanding_stack

-- supplement: prop:analytic-generator
#check RGAT.Theory.Foundations.Depth.quaternion_generator
#check RGAT.Theory.Foundations.Depth.chart_bounds
#check RGAT.Theory.Foundations.Depth.product_jet

-- supplement: prop:unique-scale
#check RGAT.Theory.Foundations.Sharp.unique_scale

-- supplement: prop:sharp-gain
#check RGAT.Theory.Foundations.Sharp.gain_iff
#check RGAT.Theory.Foundations.Sharp.balance

-- bridge-factor (counterexamples followed by corrected results)
#check RGAT.Theory.Foundations.Bridge.factorMismatch
#check RGAT.Theory.Foundations.Bridge.noQuarticRepair
#check RGAT.Theory.Foundations.Bridge.correctedExpansion
#check RGAT.Theory.Foundations.Bridge.exactBridge
#check RGAT.Theory.Foundations.Bridge.unmodifiedIff
#check RGAT.Theory.Foundations.Bridge.exactAxis
#check RGAT.Theory.Foundations.Bridge.exactLift
#check RGAT.Theory.Foundations.Width.optimal

-- bridge-stack (counterexamples followed by corrected results)
#check RGAT.Theory.Foundations.Bridge.stackMismatch
#check RGAT.Theory.Foundations.Bridge.stackBridge
#check RGAT.Theory.Foundations.Bridge.exactStack
#check RGAT.Theory.Foundations.Sharp.gain_iff

-- bracket-scale (counterexamples followed by corrected results)
#check RGAT.Theory.Foundations.Depth.ij_witness
#check RGAT.Theory.Foundations.Depth.bracket_scale
#check RGAT.Theory.Foundations.Sharp.unique_scale
#check RGAT.Theory.Foundations.Depth.quaternion_generator

-- depth-growth (counterexamples followed by corrected results)
#check RGAT.Theory.Foundations.Depth.expanding_stack
#check RGAT.Theory.Foundations.Depth.geometric_lower
#check RGAT.Theory.Foundations.Depth.suffix_bound
#check RGAT.Theory.Foundations.Sharp.gain_iff

-- Article Appendix A.3 and A.4, comparison of the two editions
#check RGAT.Comparison.separated_orders
#check RGAT.Comparison.recover_stack_bound
