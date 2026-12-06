# Parameter Glossary

This page explains the most common parameters you will see in manifest `estimators` blocks.

## Target estimands

Every estimator declares a `target_estimand`. Truth-based metrics are only computed for an estimator
against a record that carries a matching truth (`raw/truths.csv`).

| Estimand | Kind | Model range | Meaning |
|----------|------|-------|---------|
| `hurst_scaling_proxy` | regression | `(0, 1)` | Hurst-like scaling exponent `H`. |
| `long_memory_parameter` | regression | `(-0.5, 0.5)` | Fractional-integration parameter; $d=H-1/2$ only under compatible stationary finite-variance scaling assumptions. |
| `spectral_exponent_beta` | regression | `~(-1, 1)` | Low-frequency spectral slope $\beta$, where $S(f) \propto f^{-\beta}$; $\beta=2H-1$ for fGn. Other models can have different ranges. |
| `timescale_tau` | regression | `> 0` | Autocorrelation-decay time constant `τ₀` in samples. Undefined (`None`) for power-law LRD. |
| `lrd_class` | classification | `[0, 1]` | Experimental decision score, not necessarily a calibrated probability; `lrd_class` truth is `0` or `1`. |

## Temporal estimators {#temporal-estimators-rs-dfa-dma-absolutemoment-variance-varianceresidual}

Applies to: RS, DFA, DMA, AbsoluteMoment, Variance, VarianceResidual.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_bootstrap` | int | 200 if `supports_ci`, else 0 | Number of bootstrap replicates for confidence intervals. Set to 0 to skip bootstrap CIs. |
| `bootstrap_block_len` | int | `max(4, n//10)` | Block length in samples for the circular block bootstrap. |
| `ci_method` | str | `"percentile"` | `"percentile"`, `"basic"`, or (`GPH` only) `"asymptotic"`. |
| `ci_levels` | list[float] | `[0.95]` | Nominal coverage levels for confidence intervals. |
| `min_scale` | int | varies | Minimum block size or scale (in samples) for RS, DFA, DMA, and aggregation estimators. RS defaults to 8. |
| `max_scale` | int | varies | Maximum block size or scale (in samples). RS defaults to `n//2`; DFA/DMA/VarianceResidual default to `n//4`; `Variance` and `AbsoluteMoment` default to `max(min_scale*4, n//10)` (capped at `n//2`, matching Taqqu et al. 1995 block counts). |
| `detrend_order` | int | 1 | Polynomial detrending order for DFA and VarianceResidual. |
| `alignment` | str | `"backward"` | *(DMA only)* `"backward"` (causal trailing window) or `"centered"` (symmetric zero-phase odd window, Gu & Zhou 2010). |
| `scale_ratio` | float | 1.5 | Geometric spacing factor for `RS`, `AbsoluteMoment`, `Variance`, and `VarianceResidual` (`DFA` and `DMA` use a fixed internal ratio of `1.25`). |
| `use_anis_lloyd_correction` | bool | `False` | *(RS only)* Divide each scale's average R/S value by the Gaussian white-noise (`H = 0.5`) Anis-Lloyd expectation before fitting the slope and adding `0.5`. Calibrated for the `H = 0.5` null; introduces roughly `-0.05` to `-0.11` downward bias for `H >= 0.70` (Weron 2002). |

## Spectral estimators {#spectral-estimators-gph-periodogram-whittlemle-modifiedlocalwhittle}

Applies to: GPH, Periodogram, WhittleMLE, ModifiedLocalWhittle.

`ModifiedLocalWhittle` is the historical registry name for an ordinary Gaussian
local Whittle objective. It has no implemented nonstationary correction. Both it
and `WhittleMLE` optimize d within [-0.49, 0.49]; boundary hits are diagnostic
warnings. WhittleMLE fits an ARFIMA(0,d,0) spectral shape on the selected frequency
band, not an exact time-domain likelihood or the exact fGn spectrum.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_bootstrap` | int | 200 | Number of bootstrap replicates for CIs. |
| `bootstrap_block_len` | int | `max(4, n//10)` | Block length for the circular block bootstrap. |
| `ci_levels` | list[float] | `[0.95]` | Nominal coverage levels. |
| `m` | int | varies | Number of low-frequency Fourier frequencies used. GPH and Periodogram default to `n^0.5`; WhittleMLE defaults to `n//8`; ModifiedLocalWhittle defaults to `n^0.55`. |
| `taper` | str | `"none"` | GPH/Periodogram taper. `"none"` uses the raw periodogram; `"cosine"` uses a Hann window. WhittleMLE and ModifiedLocalWhittle do not consume this parameter. |

## Geometric estimators {#geometric-estimators-higuchi-ghe}

Applies to: Higuchi, GHE.

Both methods analyse a path. Declare `input_representation: increments` for fGn
records: the adapter constructs a path by prepending zero to their cumulative sum,
without demeaning the increments. Declare `path` for an already integrated path.
Omission defaults to `path` and records a warning. This choice is never inferred
from the record's truth. Path-based H proxies are not automatically LRD parameters.

Their candidate circular block bootstrap resamples increments and reconstructs the
path for each draw. It does not resample path levels. This procedure still requires
method-specific coverage calibration under long memory.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `input_representation` | str | `"path"` | `"path"` or `"increments"`; declare explicitly in research manifests. |
| `center_increments` | bool | `False` | If `True` with `increments`, demean increments prior to integration so a constant offset does not produce a linear drift. |
| `k_max` | int | `max(8, min(64, n//8))` | Maximum lag / block size for Higuchi curve-length calculation. |
| `n_scales` | int | 16 | Number of geometrically spaced lags for GHE. |
| `h_min` | int | 1 | Minimum lag for GHE. |
| `h_max` | int | `n//8` | Maximum GHE lag on the analysed path; must exceed `h_min` and remain below `n/2`. |
| `q` | float | 2.0 | Positive finite moment order for GHE: mean absolute lagged differences raised to `q`; report log-log slope divided by `q`. Use 1.0 for the first absolute moment. |
| `flat_slope_tol` | float | 0.0 | Deprecated; nonzero values are rejected. The former forced H = 0.5 fallback was removed. |

Higuchi and GHE report unclipped slopes, with out-of-range diagnostics. GPH,
Periodogram and PeriodogramBeta also retain unconstrained regression estimates.
The ranges in the estimand table describe model parameters, not enforced estimator
bounds. These changes intentionally alter results and require new output bundles.

RS, DFA, DMA, AbsoluteMoment, Variance, VarianceResidual and the WaveletOLS,
AbryVeitch and Bardet regressions also retain unconstrained estimates. Their
stationary-increment H interpretation requires appropriate inputs. In particular,
DFA integrates its input internally; its raw fluctuation slope on an fBm path is
not the same target as H on fGn increments. Out-of-range points and bootstrap draws
are counted, not silently capped or relabelled as successful memory recovery.

The RS `use_anis_lloyd_correction` option divides by the Gaussian white-noise
expectation before regression and adds 0.5. This is an implementation-specific
normalization using that expectation, not a general unbiased estimator.

## Wavelet estimators {#wavelet-estimators-waveletols-waveletabryveitch-waveletbardet-waveletjensen-waveletwhittle}

Applies to: WaveletOLS, WaveletAbryVeitch, WaveletBardet, WaveletJensen, WaveletWhittle.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_bootstrap` | int | 200 | Number of bootstrap replicates for CIs. |
| `bootstrap_block_len` | int | `max(4, n//10)` | Block length for the circular block bootstrap. |
| `ci_levels` | list[float] | `[0.95]` | Nominal coverage levels. |
| `wavelet` | str | `"db4"` | Wavelet family passed to `pywt.wavedec`. |
| `j_drop_high` | int | AbryVeitch: 2; OLS/Bardet/Whittle: 1 | Number of finest (highest-frequency) levels removed. |
| `j_drop_low` | int | Bardet: 2; OLS/Whittle: 1; AbryVeitch: 0 | Number of coarsest (lowest-frequency) levels removed. |
| `fine_band`, `coarse_band` | pair[int, int] | `[2, 4]`, `[4, 6]` | Heuristic two-band extrapolation octave bounds for `WaveletJensen`. |

Maximum DWT depth is computed from record length and the wavelet filter. `max_level` is not
a consumed estimator parameter. At least three retained detail levels are required by the
regression helpers; length alone does not guarantee a fit.

## Data-driven estimators {#data-driven-estimators-mlrandomforest-mlsvr-mlcnn-mllstm}

Applies to: MLRandomForest, MLSVR, MLCNN, MLLSTM.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_path` | str | `None` | Path to a pre-trained model artefact. If absent, the estimator trains from the manifest's `ml_training` block. |
| `max_lag` | int | 16 | *(MLRandomForest, MLSVR)* Number of autocorrelation lags included in the feature vector. Changing this from the value used during training will raise a `max_lag_mismatch` error instead of silently producing garbage. |
| `n_estimators` | int | 100 | *(MLRandomForest)* Number of trees in the random forest. |
| `max_depth` | int | `None` | *(MLRandomForest)* Maximum depth of each tree. `None` means fully grown. |
| `min_samples_leaf` | int | 1 | *(MLRandomForest)* Minimum samples per leaf. |
| `C` | float | 10.0 | *(MLSVR)* SVR regularization parameter. |
| `epsilon` | float | 0.03 | *(MLSVR)* SVR epsilon-tube margin. |
| `kernel` | str | `"rbf"` | *(MLSVR)* Kernel type. |
| `sequence_length` | int | 256 | *(MLCNN, MLLSTM)* Length every input series is resampled to before being fed to the network. Values smaller than 8 raise an error. |
| `conv1_channels` | int | 16 | *(MLCNN)* First convolution channel count. |
| `conv2_channels` | int | 32 | *(MLCNN)* Second convolution channel count. |
| `hidden_size` | int | 32 | *(MLLSTM)* LSTM hidden size per layer. |
| `num_layers` | int | 1 | *(MLLSTM)* Number of stacked LSTM layers. Values >1 trigger inter-layer dropout unless `dropout: 0.0` is explicitly configured. |
| `dropout` | float | `0.2` (CNN / multi-layer LSTM default) | *(MLCNN, MLLSTM)* Dropout probability applied after conv/LSTM layers and in the MLP head. Explicit `dropout: 0.0` is respected for all layer counts; multi-layer LSTM defaults to `0.2` only when `dropout` is omitted. |
| `learning_rate` | float | 0.001 | *(MLCNN, MLLSTM)* Adam learning rate. |
| `weight_decay` | float | 1e-4 | *(MLCNN, MLLSTM)* Adam weight-decay (L2 regularization). |
| `batch_size` | int | 16 | *(MLCNN, MLLSTM)* Training mini-batch size. |
| `epochs` | int | 8 | *(MLCNN, MLLSTM)* Number of training epochs. |

## Spectral-exponent and timescale estimators {#spectral-exponent-and-timescale-estimators-periodogrambeta-acfdecay}

Applies to: PeriodogramBeta, ACFDecay.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `m` | int | `n^0.5` | *(PeriodogramBeta)* Number of low-frequency Fourier frequencies for the slope fit. |
| `taper` | str | `"none"` | *(PeriodogramBeta)* Spectral taper (`"none"` or `"cosine"`). |
| `max_lag` | int | automatic, capped at `n//4` | *(ACFDecay)* Maximum lag bound (`min(max_lag, n-1)`). Uses unbiased finite-sample ACF `n/(n-k)` scaling and stops at the first lag where `acf[k] <= max(rho_floor, 0)`, even when `max_lag` is supplied. Identifiable range is roughly `tau0 in [2, n/20]`. |
| `rho_floor` | float | 0.1 | *(ACFDecay)* Threshold ending the contiguous leading ACF band; applies both with automatic and explicit `max_lag`. |
| `n_bootstrap`, `bootstrap_block_len`, `ci_levels` | | | Shared block-bootstrap CI parameters (see temporal estimators). |

## LRD discriminators {#lrd-discriminators-thresholdhurst-lowfreqspectral-scalecrossover-icmodelselect}

Applies to: ThresholdHurst / LowFreqSpectral / ScaleCrossover / ICModelSelect.

All target `lrd_class` and emit a `[0, 1]` score.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `base` | str | `"dfa"` | *(ThresholdHurst)* Underlying Hurst estimator: `"dfa"`, `"gph"`, or `"rs"`. |
| `h0` | float | 0.55 | *(ThresholdHurst, ScaleCrossover)* Logistic decision centre on the Hurst / large-scale-slope axis. |
| `width` | float | ThresholdHurst / LowFreqSpectral: 0.05; ScaleCrossover: 0.06 | Logistic scale. |
| `m_power` | float | 0.45 | *(LowFreqSpectral)* Low-frequency bandwidth as `m = max(8, int(n^m_power))`. |
| `d0` | float | 0.075 | *(LowFreqSpectral)* Logistic centre on the memory-parameter axis. |
| `ar_orders` | list[int] | `[0, 1, 2]` | *(ICModelSelect)* Short-memory AR orders compared against ARFIMA(0,d,0) via Whittle BIC (includes `p = 0` white noise). |
| `scale` | float | 4.0 | *(ICModelSelect)* Logistic scale on the ΔBIC axis. |

## Generator & contamination options

- `fGn` / `fBm` `method`: `"davies_harte"` (default $O(n \log n)$ exact stationary Gaussian / summed-fGn sampling) or `"cholesky"` ($O(n^3)$ exact Toeplitz Cholesky).
- `ARFIMA` `method`: `"davies_harte"` (default $O(n \log n)$ exact stationary Gaussian sampling), `"cholesky"` ($O(n^3)$ exact), or `"truncated_ma"` (legacy finite-MA approximation). Supports only `p = 0, q = 0`.
- `fOU` `method`: `"exact_continuous"` (default, Cheridito, Kawaguchi & Maejima 2003 exact stationary Gaussian covariance) or `"euler"`/`"discrete"` (discrete AR(1)-filtered fGn without post-burnin sample demeaning). Large-scale covariance decays algebraically ($\sim k^{2H-2}$ for $H \neq 0.5$), causing a scale-dependent crossover around $\tau = 1/(\theta \, dt)$.
- `heavy_tail_noise` `normalization` & `center`: `"realized_std"` (default, preserving realized noise-to-signal scale) or `"theoretical_std"` (requiring `df > 2`, normalizing by $\sqrt{\mathrm{df}/(\mathrm{df}-2)}$); optional `center: true` subtracts the sample noise mean before scaling.

## Execution block

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `max_workers` | int | 1 | Worker-pool size for parallel estimator fits. |
| `executor` | str | `"thread"` | Parallel execution backend (`"thread"` or spawn `"process"`). |
| `estimate_cache_dir` | str | `None` | Directory for portable JSON (`v4`) on-disk estimate caches. |
| `cache_read` | bool | `True` | Allow reading from the estimate cache. |
| `cache_write` | bool | `True` | Allow writing to the estimate cache. |
