# Method

This page states exactly what `variational_wrapper` computes. Notation: n is the size of the observed context, H the
horizon (continuation steps per path), e = `readout_every`, J = H / e + 1 the number of wrapper updates (H must be a multiple of e), P = `num_paths`,
M = `aux_draws`, c the scale.

## 1. Forecaster and exponential-family output

The forecaster maps a context C and an input x to a predictive distribution in a regular minimal exponential family,
p(y | C, x) = exp{<T(y), eta> - A(eta)}, with natural parameter eta = h(C, x):

- **Gaussian**: N(mu, r), T(y) = (y, y^2), eta = (mu / r, -1 / (2 r)). The forecaster returns the mean mu and the
  variance r.
- **Categorical** over classes 1..K with reference class `ref`: T(y) is the one-hot indicator of the K - 1 non-reference
  classes and eta_k = log(p_k / p_ref).

For each family, Psi = Cov(T(Y)) is the Fisher information and Lambda = Psi^{-1} its inverse.

## 2. Predictive resampling (continuation)

Each path starts from the observed context C_0. At step s = 0, ..., H - 1:

1. draw X_{s+1} ~ `sample_next_input(C_s, rng_input)` (the continuation input law);
2. draw Y_{s+1} from the forecaster's predictive at X_{s+1} given C_s (`rng_outcome`);
3. set C_{s+1} = `append_observation(C_s, X_{s+1}, Y_{s+1})`.

The queries are read out at steps t_j = j e, j = 0, ..., J - 1 (so t_0 = 0 and t_{J-1} = H): eta_j = h(C_{t_j}, x). The
step-0 (root) readout is the forecaster's prediction on the observed context; it is one call shared by all paths.
`wrap` raises `ValueError` if H is not a multiple of e. `metadata["readout_steps"]` lists t_0, ..., t_{J-1} and
`metadata["num_updates"]` is J. With H = 0 no continuation is simulated: J = 1 (the root readout only) and the run makes
a single forecaster call; for H >= 1 it makes 1 + P (H + 1) calls.
`tabular_continuation()` implements the empirical input law: the next input is a uniformly chosen row among the
observed and already imputed inputs.

## 3. Wrapper update

Per query and path, the wrapper starts at lambda_0 = eta_0. For j = 0, ..., J - 1, with p_j the readout at t_j,
nu_j = E_{p_j}[T(Y)] and Lambda_j the inverse Fisher information at p_j:

    Y_aux ~ p_j   (auxiliary outcome; never appended to any context)
    S_j = T(Y_aux) - nu_j                    (centred score: E[S_j | past] = 0)
    lambda_{j+1} = lambda_j + gamma_j Lambda_j S_j
    gamma_j = c * min(1, sqrt(b_j / tr(Lambda_j))) / (n + j + 1),   j = 0, ..., J - 1

with one of two conventions for b_j, selected by `b_shift`:

    b_shift = 1 (default):  b_j = log(e + n + j + 1)     (the authors' released experiment code)
    b_shift = 0:            b_j = log(e + n + j)         (the formula as printed in the accompanying manuscript)

Here e inside the logarithm is Euler's number. This is not a re-indexing of the update: the denominator n + j + 1 and
the update index are the same in both conventions, and only the sequence b_j is shifted by one. For the same readout
(hence the same T = tr(Lambda_j)), with b1 = log(e + n + j + 1) and b0 = log(e + n + j), the ratio of the two steps is

    gamma_j(b_shift=1) / gamma_j(b_shift=0) = min(1, sqrt(b1 / T)) / min(1, sqrt(b0 / T)).

It equals 1 when neither cap is active (T <= b0), equals sqrt(b1 / b0) when both are active (T >= b1), and lies in
between otherwise; sqrt(b1 / b0) is thus the upper bound, and it tends to 1 as n + j grows. Because step sizes depend
only on the readouts, this comparison holds step by step for a given bank of readouts. Both sequences increase to infinity with
sum_j b_j / (n + j + 1)^2 < infinity, the condition required of b_j by the method. The default reproduces the released
experiment code exactly; `b_shift = 0` reproduces the printed formula. It is a convention switch, not a tuning
parameter.

**Centring.** Each auxiliary score S_j has conditional mean zero given the past. Three conditions are distinct: a
predictable multiplier gamma_j Lambda_j (here a function of the readout p_j, which holds when the scale is fixed before
the run), conditionally mean-zero increments, and integrability of the increments. When all three hold, the unprojected
recursion (lambda_j) is a martingale with respect to the readouts and auxiliary draws. A fixed scale supplies
predictability only and is not sufficient on its own: the Gaussian projection below breaks exact conditional centring
whenever the precision floor is active, also with a fixed scale. The domain-preserving Gaussian and the categorical
updates involve no projection.

**Gaussian, projection** (`Gaussian(update="projection")`). After each step the natural parameter is projected onto
{kappa >= `precision_floor` * kappa_0} (default floor 0.5): h = kappa m is left unchanged and kappa is clipped. With
Y_aux = mu_j + sqrt(r_j) xi and z = xi^2 - 1 the update is

    h     <- h + gamma_j (xi / sqrt(r_j) - mu_j z / r_j)
    kappa <- max(kappa - gamma_j z / r_j, floor * kappa_0)

**Gaussian, domain-preserving** (`Gaussian(update="domain-preserving")`). The precision is held at kappa_0 and
h <- h + gamma_j xi / sqrt(r_j).

**Categorical** (`Categorical(classes, reference)`). With r_j the non-reference probabilities of p_j,
Lambda_j = diag(1 / r_j) + 1 1^T / p_{j,ref} and tr(Lambda_j) = sum_k 1 / r_{j,k} + (K - 1) / p_{j,ref}. No projection is
needed. Readouts are floored before use: p <- max(p, `prob_floor`) / sum(max(p, `prob_floor`)) (default 1e-12); the
auxiliary class is drawn from the floored readout. Because the step sizes do not depend on lambda,
lambda_J = lambda_0 + c U with U = sum_j a_j Lambda_j (T(Z_j) - r_j), a_j = gamma_j / c.

`aux_draws = M` runs M independent auxiliary sequences along each path (no extra model calls); the wrapper law then has
A = P M equally weighted atoms.

## 4. Scale

- `FixedScale(c)` (or a number): a pre-specified update multiplier, fixed before the run, for example chosen on
  held-out calibration data by a proper scoring rule. c = 0 returns the initial prediction. A fixed scale keeps the
  step sizes predictable, one of the conditions in Section 3; it does not by itself guarantee exact centring (see the
  projection caveat there).
- `RelativeDispersionScale(rho)`, categorical only: a finite-horizon, post-hoc rule computed from the run's own bank of
  readouts and auxiliary draws. For each query, c = sqrt(rho * D_eta / D_U), where D_eta is the mean squared deviation
  (ddof 0) of the terminal forecaster natural parameters eta_{J-1} across paths and D_U the weighted mean squared
  deviation of the unit atoms U. The wrapper law then has rho times the dispersion of the forecaster's own resampling
  law in natural coordinates. It needs at least two paths with distinct terminal readouts, and `rho` must be chosen by
  the user.

  c is computed after all paths have been simulated, from every path's terminal readout (D_eta) and from the realised
  dispersion D_U of the same increments U that it multiplies, so the final parameters are lambda_0 + c(U) U. The
  unscaled auxiliary increments are centered conditional on the readout bank. RelativeDispersionScale also uses their
  realized dispersion, so the final rescaled law is not guaranteed to remain exactly centered. The original martingale
  and asymptotic guarantees are not claimed for this post-hoc construction.

Neither rule comes with a universally appropriate value: c and rho depend on the forecaster, the continuation law, the
horizon and the task, and values used in particular experiments are not defaults. The chosen rule and the resulting c
are recorded in `result.metadata["scale"]`.

## 5. Outputs

- Parameter law: atoms (lambda_J for every path and auxiliary sequence) with weights.
- Predictive mixture: sum_a w_a q_{lambda_a}. Gaussian mixture mean, variance (E[1/kappa] + Var[m]) and quantiles (by
  bisection on the mixture CDF); categorical mixture probabilities (the average of the atoms' probability vectors, not
  the softmax of the average parameter).
- Parameter intervals: lower weighted quantiles of the atoms (smallest atom whose cumulative weight reaches the level),
  for the Gaussian mean parameter m or for each class probability separately.

## 6. Several queries, `wrap` and `wrap_readouts`

`wrap` simulates the continuation paths and reads the forecaster at every query along the same paths, so the queries
share the continuation; each query has its own auxiliary draws. All outputs are per query (marginal). Dependence
between queries induced by the shared paths is neither modelled nor calibrated.

`wrap_readouts` runs Sections 3 to 5 on readouts you have already recorded, shaped (Q, P, J) for Gaussian means and
variances or (Q, P, J, K) for probabilities, where readout j = 0 is the shared prediction on the observed context and
n is the observed context size. It makes no model calls. Given the same readouts and seed, `wrap_readouts` returns the
same wrapper atoms as `wrap`.

## 7. Randomness

`seed` initialises `numpy.random.SeedSequence(seed)`, which spawns one child per path; each child spawns three
independent streams: continuation inputs, continuation outcomes, and auxiliary outcomes. Changing the scale, the number
of auxiliary draws or the number of queries does not change the continuation paths. `metadata["seed"]` holds the
SeedSequence entropy, which reproduces a run started with `seed=None` (for a deterministic forecaster).
