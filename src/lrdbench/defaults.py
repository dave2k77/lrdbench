"""Default registry constructors registering all built-in generators, operators, and estimators."""

from __future__ import annotations

from lrdbench.contaminations import (
    ConstantOffsetContamination,
    HeavyTailNoiseContamination,
    LevelShiftContamination,
    OutliersContamination,
    PolynomialTrendContamination,
    StepChangeContamination,
)
from lrdbench.estimators.data_driven import (
    MLCNNEstimator,
    MLLSTMEstimator,
    MLRandomForestEstimator,
    MLSVREstimator,
)
from lrdbench.estimators.discrimination import (
    ICModelSelectDiscriminator,
    LowFreqSpectralDiscriminator,
    ScaleCrossoverDiscriminator,
    ThresholdHurstDiscriminator,
)
from lrdbench.estimators.geometric import GHEEstimator, HiguchiEstimator
from lrdbench.estimators.spectral import (
    GPHEstimator,
    ModifiedLocalWhittleEstimator,
    PeriodogramBetaEstimator,
    PeriodogramRegressionEstimator,
    WhittleMLEEstimator,
)
from lrdbench.estimators.temporal import (
    AbsoluteMomentEstimator,
    DFAEstimator,
    DMAEstimator,
    RSEstimator,
    VarianceEstimator,
    VarianceResidualEstimator,
)
from lrdbench.estimators.timescale import ACFDecayEstimator
from lrdbench.estimators.wavelet import (
    WaveletAbryVeitchEstimator,
    WaveletBardetEstimator,
    WaveletJensenEstimator,
    WaveletOLSEstimator,
    WaveletWhittleEstimator,
)
from lrdbench.generators.arfima import ARFIMAGenerator
from lrdbench.generators.fbm import FBMGenerator
from lrdbench.generators.fgn import FGNGenerator
from lrdbench.generators.fou import FOUGenerator
from lrdbench.generators.mrw import MRWGenerator
from lrdbench.generators.multitimescale import MultiTimescaleGenerator
from lrdbench.generators.nonstationary_lrd import NonstationaryLRDGenerator
from lrdbench.preprocessing import (
    OracleDriftPreprocessing,
    OracleGainPreprocessing,
    OracleStateZScorePreprocessing,
    PolynomialDetrendPreprocessing,
    RollingZScorePreprocessing,
)
from lrdbench.registries import (
    ContaminationRegistry,
    EstimatorRegistry,
    GeneratorRegistry,
    PreprocessingRegistry,
)


def build_default_generator_registry() -> GeneratorRegistry:
    """Create a :class:`GeneratorRegistry` populated with all built-in signal families.

    Returns:
        Configured :class:`GeneratorRegistry`.
    """
    reg = GeneratorRegistry()
    reg.register("fGn", FGNGenerator())
    reg.register("fBm", FBMGenerator())
    reg.register("ARFIMA", ARFIMAGenerator())
    reg.register("MRW", MRWGenerator())
    reg.register("fOU", FOUGenerator())
    reg.register("multi_timescale", MultiTimescaleGenerator())
    reg.register("NonstationaryLRD", NonstationaryLRDGenerator())
    return reg


def build_default_contamination_registry() -> ContaminationRegistry:
    """Create a :class:`ContaminationRegistry` populated with all built-in operators.

    Returns:
        Configured :class:`ContaminationRegistry`.
    """
    reg = ContaminationRegistry()
    reg.register("polynomial_trend", PolynomialTrendContamination())
    reg.register("outliers", OutliersContamination())
    reg.register("level_shift", LevelShiftContamination())
    reg.register("constant_offset", ConstantOffsetContamination())
    reg.register("step_change", StepChangeContamination())
    reg.register("heavy_tail_noise", HeavyTailNoiseContamination())
    return reg


def build_default_preprocessing_registry() -> PreprocessingRegistry:
    """Create a :class:`PreprocessingRegistry` with empirical and oracle operators.

    Returns:
        Configured :class:`PreprocessingRegistry`.
    """
    reg = PreprocessingRegistry()
    reg.register("rolling_zscore", RollingZScorePreprocessing())
    reg.register("polynomial_detrend", PolynomialDetrendPreprocessing())
    reg.register("oracle_gain", OracleGainPreprocessing())
    reg.register("oracle_drift", OracleDriftPreprocessing())
    reg.register("oracle_state_zscore", OracleStateZScorePreprocessing())
    return reg


def build_default_estimator_registry() -> EstimatorRegistry:
    """Create an :class:`EstimatorRegistry` mapping built-in names to top-level classes.

    Direct class references (rather than local closures) ensure pickling works
    cleanly under spawn-based process pools and expose ``VERSION`` for cache
    key checks before instantiation.

    Returns:
        Configured :class:`EstimatorRegistry`.
    """
    reg = EstimatorRegistry()
    reg.register("RS", RSEstimator)
    reg.register("GPH", GPHEstimator)
    reg.register("DFA", DFAEstimator)
    reg.register("DMA", DMAEstimator)
    reg.register("AbsoluteMoment", AbsoluteMomentEstimator)
    reg.register("Variance", VarianceEstimator)
    reg.register("VarianceResidual", VarianceResidualEstimator)
    reg.register("Higuchi", HiguchiEstimator)
    reg.register("GHE", GHEEstimator)
    reg.register("Periodogram", PeriodogramRegressionEstimator)
    reg.register("PeriodogramBeta", PeriodogramBetaEstimator)
    reg.register("ACFDecay", ACFDecayEstimator)
    reg.register("ThresholdHurstDiscriminator", ThresholdHurstDiscriminator)
    reg.register("LowFreqSpectralDiscriminator", LowFreqSpectralDiscriminator)
    reg.register("ScaleCrossoverDiscriminator", ScaleCrossoverDiscriminator)
    reg.register("ICModelSelectDiscriminator", ICModelSelectDiscriminator)
    reg.register("WhittleMLE", WhittleMLEEstimator)
    reg.register("ModifiedLocalWhittle", ModifiedLocalWhittleEstimator)
    reg.register("WaveletAbryVeitch", WaveletAbryVeitchEstimator)
    reg.register("WaveletBardet", WaveletBardetEstimator)
    reg.register("WaveletOLS", WaveletOLSEstimator)
    reg.register("WaveletJensen", WaveletJensenEstimator)
    reg.register("WaveletWhittle", WaveletWhittleEstimator)
    reg.register("MLRandomForest", MLRandomForestEstimator)
    reg.register("MLSVR", MLSVREstimator)
    reg.register("MLCNN", MLCNNEstimator)
    reg.register("MLLSTM", MLLSTMEstimator)
    return reg
