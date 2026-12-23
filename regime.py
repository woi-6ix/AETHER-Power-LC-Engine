"""Two-state Gaussian HMM with scaled forward/backward fitting and causal filtering."""

import numpy as np

STEPS = 20
MIN_VARIANCE = 0.10  # In standardized grid-pressure units squared
PRIOR_DAYS = 4.0
START = np.array([0.5, 0.5])


def emissions(values, means, variances):
    """Relative observation likelihoods. Row normalization cancels in Bayes' rule."""
    x = np.asarray(values, dtype=float).reshape(-1, 1)
    logp = -0.5 * (np.log(variances) + (x - means) ** 2 / variances)
    weights = np.exp(logp - logp.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def forward(likelihood, transition, reset, initial=START):
    """Only condition on observations through the current step. Reset after gaps."""
    alpha = np.empty_like(likelihood, dtype=float)
    prior = initial
    for t, weights in enumerate(likelihood):
        predicted = START if reset[t] else prior @ transition
        joint = predicted * weights
        alpha[t] = prior = joint / joint.sum()
    return alpha


def expectation(likelihood, transition, reset):
    """Baum-Welch sufficient statistics, restricted to the training partition."""
    alpha = forward(likelihood, transition, reset)
    gamma = alpha.copy()
    counts = np.zeros((2, 2))
    beta = np.ones(2)
    for t in reversed(range(len(alpha) - 1)):
        if reset[t + 1]:
            beta = np.ones(2)
            continue
        weights = likelihood[t + 1] * beta
        joint = alpha[t, :, None] * transition * weights
        counts += joint / joint.sum()
        beta = transition @ weights
        beta /= beta.sum()
        gamma[t] = alpha[t] * beta
        gamma[t] /= gamma[t].sum()
    return gamma, counts


def fit(pressure, reset):
    x = np.asarray(pressure, dtype=float)
    if x.ndim != 1 or len(x) < 10 or not np.isfinite(x).all():
        raise ValueError("HMM needs at least ten finite daily observations")
    if len(reset) != len(x) or not reset[0]:
        raise ValueError("The first training observation starts a new sequence")
    center = float(x.mean())
    scale = float(x.std()) or 1.0
    z = (x - center) / scale
    means = np.array([-0.75, 0.75])
    variances = np.ones(2)
    transition = np.array([[0.8, 0.2], [0.2, 0.8]])
    for _ in range(STEPS):
        gamma, counts = expectation(emissions(z, means, variances), transition, reset)
        # One pseudo transition per cell avoids absorbing states in short samples.
        transition = (counts + 1) / (counts.sum(axis=1, keepdims=True) + 2)
        mass = gamma.sum(axis=0)
        if min(mass) < 1e-8:
            raise ValueError("Degenerate HMM state")
        means = (z @ gamma) / mass
        variances = np.maximum(MIN_VARIANCE, (gamma * (z[:, None] - means) ** 2).sum(axis=0) / mass)
    # Align state IDs across refits before associating them with outcomes.
    order = np.argsort(means, kind="stable")
    means, variances = means[order], variances[order]
    transition = transition[np.ix_(order, order)]
    filtered = forward(emissions(z, means, variances), transition, reset)
    state = dict(
        center_mw=center,
        scale_mw=scale,
        means_z=means.tolist(),
        variances_z=variances.tolist(),
        transition=transition.tolist(),
        last_filtered=filtered[-1].tolist(),
        effective_days=filtered.sum(axis=0).tolist(),
    )
    return state, filtered


def project(state, pressure, gap):
    """Assimilate D-1 and D grid forecasts without either day's realized spread."""
    z = (np.asarray(pressure) - state["center_mw"]) / state["scale_mw"]
    likelihood = emissions(z, np.asarray(state["means_z"]), np.asarray(state["variances_z"]))
    if len(z) != 2 or not np.isfinite(z).all():
        raise ValueError("Expected two consecutive forecast days")
    posterior = forward(
        likelihood,
        np.asarray(state["transition"]),
        [gap, False],
        np.asarray(state["last_filtered"]),
    )
    return posterior, likelihood[:, 1]


def state_prices(filtered, spreads):
    """Soft conditional means by hour, shrunk toward the hour's training mean."""
    return (filtered.T @ spreads + PRIOR_DAYS * spreads.mean(axis=0)) / (
        filtered.sum(axis=0)[:, None] + PRIOR_DAYS
    )
