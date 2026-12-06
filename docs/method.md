# Method

This page states exactly what `variational_wrapper` computes. Notation: n is the size of the observed context, H the
horizon (continuation steps per path), e = `readout_every`, J = H / e + 1 the number of wrapper updates, P = `num_paths`,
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
step-0 readout is the forecaster's prediction on the observed context and is shared by all paths.
`tabular_continuation()` implements the empirical input law: the next input is a uniformly chosen row among the
observed and already imputed inputs.

## 3. Wrapper update

Per query and path, the wrapper starts at lambda_0 = eta_0. For j = 0, ..., J - 1, with p_j the readout at t_j,
nu_j = E_{p_j}[T(Y)] and Lambda_j the inverse Fisher information at p_j:

    Y_aux ~ p_j   (auxiliary outcome; never appended to any context)
    S_j = T(Y_aux) - nu_j                    (centred score: E[S_j | past] = 0)
    lambda_{j+1} = lambda_j + gamma_j Lambda_j S_j
    gamma_j = c * min(1, sqrt(b_j / tr(Lambda_j))) / (n + j + 1),   b_j = log(e + n + j + b_shift)

`b_shift = 1` (default) is the convention of the authors' released experiment code; `b_shift = 0` is the formula as
printed in the manuscript (the two differ by one index inside the logarithm only). Without projection, (lambda_j) is a
martingale with respect to the readouts and auxiliary draws.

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

- `FixedScale(c)` (or a number): c is fixed before the run, for example chosen on held-out calibration data by a
  proper scoring rule. c = 0 returns the initial prediction.
- `RelativeDispersionScale(rho)`, categorical only: for each query,
  c = sqrt(rho * D_eta / D_U), where D_eta is the mean squared deviation (ddof 0) of the terminal forecaster natural
  parameters eta_{J-1} across paths and D_U the weighted mean squared deviation of the atoms U. The wrapper law then has
  rho times the dispersion of the forecaster's own resampling law in natural coordinates. This rule is post hoc (it uses
  the query's own paths), needs at least two paths with distinct terminal readouts, and `rho` must be chosen by the user.

The chosen rule and the resulting c are recorded in `result.metadata["scale"]`.

## 5. Outputs

- Parameter law: atoms (lambda_J for every path and auxiliary sequence) with weights.
- Predictive mixture: sum_a w_a q_{lambda_a}. Gaussian mixture mean, variance (E[1/kappa] + Var[m]) and quantiles (by
  bisection on the mixture CDF); categorical mixture probabilities (the average of the atoms' probability vectors, not
  the softmax of the average parameter).
- Parameter intervals: lower weighted quantiles of the atoms (smallest atom whose cumulative weight reaches the level),
  for the Gaussian mean parameter m or for each class probability separately.

## 6. Randomness

`seed` initialises `numpy.random.SeedSequence(seed)`, which spawns one child per path; each child spawns three
independent streams: continuation inputs, continuation outcomes, and auxiliary outcomes. Changing the scale, the number
of auxiliary draws or the number of queries does not change the continuation paths. `metadata["seed"]` holds the
SeedSequence entropy, which reproduces a run started with `seed=None` (for a deterministic forecaster).
