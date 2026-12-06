# Mathematical Scope and Qualification Notes (`NonstationaryLRD`)

These methodological notes clarify the stochastic assumptions, estimator filtering mechanics, and generator scope governing the synthetic `NonstationaryLRD` benchmark (`src/lrdbench/generators/nonstationary_lrd.py`). All signals in this experiment are synthetic controls for evaluating robustness under nonstationarity; they are not empirical neural recordings or clinical validations.

---

## 1. Zero-Mean Independent Multiplicative Gain vs. Shift/Trend Mechanisms

In `NonstationaryLRDGenerator`, the purely multiplicative short-memory cases (`short_smooth_gain`, `short_piecewise_gain`, `short_randomwalk_gain`, `short_qsoc`) construct a latent observation via:

$$
Z_t = g_t \eta_t + \varepsilon_t, \qquad t = 0, \dots, n - 1,
$$

followed by sample standardization $X_t = \sigma \frac{Z_t - \bar{Z}}{s_Z + 10^{-12}}$, where $\eta_t$ is a zero-mean unit-variance stationary AR(1) process with autocorrelation function $\gamma_\eta(k) = \phi^{|k|}$ ($|\phi| < 1$), $\varepsilon_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_\varepsilon^2)$ is independent background noise, and $g_t > 0$ is either deterministic (`_smooth_gain`) or drawn independently of $(\eta_t, \varepsilon_t)$.

- **Asymptotic covariance decay is short-memory**: Because $\mathbb{E}[\eta_t] = 0$ and $g_t \perp \!\!\! \perp \eta_t$, the population covariance of $Z_t$ satisfies

  $$
  \operatorname{Cov}(Z_t, Z_{t+k}) = \mathbb{E}[g_t g_{t+k}] \, \gamma_\eta(k) + \sigma_\varepsilon^2 \mathbf{1}_{\{k = 0\}}.
  $$

  Whenever $\sup_t \mathbb{E}[g_t^2] < \infty$, the autocovariance decays at least as fast as $|\phi|^{|k|}$, so $\sum_{k=-\infty}^{\infty} |\operatorname{Cov}(Z_t, Z_{t+k})| < \infty$. Pure zero-mean independent multiplicative gain modulation induces heteroskedasticity and finite-sample variance weighting, **not** asymptotic hyperbolic autocovariance decay or true long-range dependence ($d > 0$). Sample demeaning ($-\bar{Z}$) adds at most an $O_p(n^{-1})$ global constant offset.
- **Mechanism contrast (trends, nonzero levels, and regime shifts)**: Classical spurious LRD arises when nonstationarity shifts the **local conditional mean** across blocks — for example, smooth monotonic or low-frequency deterministic trends (`_smooth_drift`), nonzero-mean structural breaks, or Markov switching between distinct **nonzero levels** (Klemeš 1974; Diebold & Inoue 2001; Mikosch & Stărică 2004). Those mechanisms inject power at the fundamental frequencies $\lambda_j = 2\pi j / n$ and create positive sample autocovariances across large lags $|k| \propto n$, unlike symmetric zero-mean amplitude modulation $g_t \eta_t$.
- **Finite-sample bias vs. asymptotic memory**: Even without asymptotic LRD, time-varying gain $g_t$ re-weights the effective sample across epochs (reducing effective sample size when energy concentrates into bursts or subsets of blocks) and can interact badly with nonlinear or scale-dependent preprocessing. Empirically distinguishing true finite-sample heteroskedastic estimator bias from false-positive spectral LRD is therefore essential.

---

## 2. Unified "Variance Trap" Criterion Across Time-Domain and Spectral Estimators

Sliding-window demeaning — whether applied explicitly before analysis or inside `RollingZScorePreprocessing` — subtracts a local moving average of window length $w$ (in samples):

$$
\tilde{X}_t = X_t - \frac{1}{w} \sum_{|j| \le (w-1)/2} X_{t-j}
\quad \text{(or causal counterpart over } w \text{ samples).}
$$

Its frequency response for angular frequency $\lambda \in (0, \pi]$ is $1 - W_w(\lambda)$, where the rectangular moving-average kernel has Dirichlet modulus:

$$
W_w(\lambda) = \frac{\sin(w\lambda / 2)}{w \sin(\lambda / 2)}
= 1 - \frac{w^2 - 1}{24} \lambda^2 + O(\lambda^4) \qquad (w\lambda \ll 1).
$$

Consequently, local demeaning acts as a fourth-order high-pass spectral zero on the power spectrum:

$$
|1 - W_w(\lambda)|^2 = \frac{(w^2 - 1)^2}{576} \lambda^4 + O(\lambda^6) \qquad \text{for } \lambda \lesssim \frac{2\pi}{w}.
$$

When applied to a genuine long-memory process with pole $f_X(\lambda) \sim c \, |\lambda|^{-2d}$ ($0 < d < \frac{1}{2}$), the filtered spectrum becomes $\tilde{f}_X(\lambda) \sim c' |\lambda|^{4 - 2d}$ over wavelengths longer than $w$, completely destroying the low-frequency power-law divergence needed to identify $d$.

This produces one **unified Variance Trap condition** parameterized by each estimator's effective maximum probe scale $s_{\max}^{\text{eff}}$:

$$
\text{Safe recovery requires } w \gg s_{\max}^{\text{eff}}, \qquad
s_{\max}^{\text{eff}} =
\begin{cases}
s_{\max}, & \text{scale-windowed estimators (e.g., DFA, DMA, RS fitting scales } [s_{\min}, s_{\max}]), \\
n, & \text{full-record Fourier estimators (e.g., GPH, Periodogram, WhittleMLE) using } \lambda_1 = \frac{2\pi}{n}.
\end{cases}
$$

- **Time-domain / wavelet windowed estimators**: Setting $w$ comfortably above $s_{\max}$ preserves power-law scaling over $[s_{\min}, s_{\max}]$, whereas setting $w \lesssim s_{\max}$ attenuates large-scale fluctuations and depresses $\hat{H}$ toward or below $0.5$.
- **Full-record Fourier estimators**: Because `GPH`, `Periodogram`, and `WhittleMLE` evaluate the lowest fundamental frequencies $\lambda_j = 2\pi j / n$ near zero, their effective maximum wavelength is the entire record length $n$. Any rolling filter with $w < n$ removes energy from the lowest Fourier bins and biases full-record spectral estimators downward even if $w > s_{\max}$ of time-domain comparators.

---

## 3. Formal Scope of `NonstationaryLRDGenerator` Case Families

`NonstationaryLRDGenerator` (version `0.2.0`) provides 13 discrete synthetic cases under `CASES`:

1. **Stationary controls (`pure_short`, `pure_lrd`)**:
   - `pure_short`: standardized stationary AR(1) ($\phi = \text{ar\_phi} = 0.35$ by default, exact stationary initialization $\eta_0 \sim \mathcal{N}(0, (1 - \phi^2)^{-1})$) plus background Gaussian noise $\varepsilon_t$ (`noise_scale = 0.04`). Declared target $H = 0.5$.
   - `pure_lrd`: standardized exact ARFIMA$(0, d, 0)$ with $d = H - \frac{1}{2}$ (via exact $O(n \log n)$ Davies–Harte circulant embedding by default, `arfima_method="davies_harte"`) plus background noise. Declared target is latent $H \in [0.5, 1)$.
2. **Gain-modulated observation effects (`short_smooth_gain`, `short_piecewise_gain`, `short_randomwalk_gain`, `lrd_smooth_gain`, `lrd_piecewise_gain`, `lrd_randomwalk_gain`)**:
   - Modulate stationary $\eta_t$ (`short`) or ARFIMA (`lrd`) by a strictly positive gain $g_t > 0$ (`_smooth_gain`, `_piecewise_gain`, or `_randomwalk_gain`).
   - Because $Z_t = g_t \eta_t + \varepsilon_t$ keeps $\mathbb{E}[\eta_t] = 0$, these probe variance nonstationarity and effective sample reduction rather than additive level shifts.
3. **Heavy-tailed bursty short memory (`short_bursty_t`)**:
   - Modulates a Student-$t$ ($\text{df} = 3.0$) AR(1) process (initialized after stationary burn-in) by Gaussian kernel bursts (`_burst_envelope`), testing robustness to infinite-fourth-moment innovations and intermittent variance spikes under nominal null $H = 0.5$.
4. **Zero-mean variance + persistence regime switching (`short_regime_switch`)**:
   - Uses a symmetric two-state Markov indicator (`switch_prob = 0.004`) to switch between $(\eta^{(1)}_t, g_1)$ ($\phi_1 = \text{ar\_phi} = 0.35$, $g_1 = e^{-A/2}$) and $(\eta^{(2)}_t, g_2)$ ($\phi_2 = \text{regime\_ar\_phi} = 0.75$, $g_2 = e^{A}$), both zero-mean standardized AR(1) series.
   - Removing state-dependent variance scaling via `oracle_state_zscore` isolates the variance switch while **retaining** the active $\phi_2 = 0.75$ high-persistence short-memory AR(1) dynamics in state 1 (whose correlation time $(1 - \phi_2)^{-1}$ elevates finite-scale slopes without representing true asymptotic $d > 0$).
5. **Linear driven-AR(1) QSOC gain proxy (`short_qsoc`, `lrd_qsoc`)**:
   - `_qsoc_state` evolves via the linear driven dissipative AR(1) recursion:

     $$
     S_i = (1 - \kappa - \gamma_{\text{diss}}) S_{i-1} + A_{\text{drive}} \sin\!\left(\frac{2\pi (i - 1)}{T_{\text{drive}}}\right) + \sigma_{\text{qsoc}} \xi_i,
     $$

     with default parameters $\kappa = 0.022$, $\gamma_{\text{diss}} = 0.004$, $A_{\text{drive}} = 0.03$, $\sigma_{\text{qsoc}} = 0.08$, and $T_{\text{drive}} = 3n$, standardized and mapped to $g_t = \exp(\text{gain\_amplitude} \cdot S_t / 2)$. It is therefore a slowly driven dissipative linear AR(1) gain-modulation proxy rather than a self-organized critical branching avalanche model.
6. **Additive multi-harmonic drift with LRD (`lrd_drift`)**:
   - Adds deterministic low-frequency sinusoidal drift `_smooth_drift` ($A_{\text{drift}} [\sin(2\pi t / P) + 0.35 \sin(8\pi t / P)]$) directly to the latent ARFIMA$(0, d, 0)$ process, creating a true non-zero local mean excursion target for detrending and oracle drift removal.

---

## 4. Local-Stationarity Diagnostics vs. Multiplicative Gain Bias

Tests for constancy of long-range dependence in nonstationary series — notably Dette, Preuss & Sen (2017, *Econometric Theory*) — test whether the local memory parameter $d(u)$ varies across normalized time $u = t / n$ under a **locally stationary long-memory** model whose time-varying spectral density behaves locally like $f(u, \lambda) \sim c(u) |\lambda|^{-2d(u)}$ as $\lambda \to 0$.

- That theory characterizes time-varying **memory** $d(u)$ (as opposed to time-varying local variance $c(u) = g(u)^2$ at fixed $d$); it does **not** assert that deterministic smooth multiplicative variance modulation $g(u)$ on a stationary process shifts asymptotic $d$.
- In `NonstationaryLRD`, diagnostic constancy checks and gain-correction evaluations (`oracle_gain`, `rolling_zscore`) therefore test finite-sample variance weighting, boundary/detrending leakage, and variance-trap attenuation, not an asymptotic change in $d$.

---

## References

- Abry, P., & Veitch, D. (1998). Wavelet analysis of long-range-dependent traffic. *IEEE Transactions on Information Theory*, 44(1), 2–15.
- Dette, H., Preuss, P., & Sen, K. (2017). Detecting changes in the long-range dependence parameter. *Econometric Theory*, 33(4), 901–931.
- Diebold, F. X., & Inoue, A. (2001). Long memory and regime switching. *Journal of Econometrics*, 105(1), 131–159.
- Klemeš, V. (1974). The Hurst phenomenon: A puzzle? *Water Resources Research*, 10(4), 675–688.
- Mikosch, T., & Stărică, C. (2004). Nonstationarities in financial time series, the long-range dependence, and the IGARCH effects. *Review of Economics and Statistics*, 86(1), 378–390.
