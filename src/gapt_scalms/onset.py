"""
Onset temperature of diffusive motion from alpha(T).

alpha(T) of each shell is fitted with a Boltzmann sigmoid

    alpha(T) = A2 + (A1 - A2) / (1 + exp((T - T0) / dT))

(A1: low-T plateau, A2: high-T plateau, T0: inflection, dT: width), and the
onset is the temperature where the fitted curve crosses alpha = 0.5, midway
between caged (0) and Fickian (1) motion. T0 is not used as the onset: it sits
at alpha = (A1 + A2)/2, which moves with the fitted plateaus, and A2 is often
an extrapolation past 773 K.

The onset uncertainty of one fit is the std of the crossing over 20000
parameter sets drawn from the fit's full covariance matrix (the parameters are
strongly correlated, so marginal errors would overstate it).
"""

import numpy as np
from scipy.optimize import curve_fit

ALPHA_ONSET = 0.5
MC_SAMPLES = 20000

# Fit bounds on (A1, A2, T0, dT); the lower bound on T0 is the start of the
# heating run, see fit_onset.
A1_BOUNDS = (-0.1, 0.9)
A2_BOUNDS = (0.3, 1.5)
T0_MAX = 773.0
DT_BOUNDS = (5.0, 200.0)


def boltzmann(T, A1, A2, T0, dT):
    return A2 + (A1 - A2) / (1 + np.exp((T - T0) / dT))


def temperature_at_alpha(c, A1, A2, T0, dT):
    """
    Temperature where the sigmoid equals *c*, from inverting boltzmann():

        T = T0 + dT * ln((A1 - A2) / (c - A2) - 1)

    NaN where *c* is not between A1 and A2 (no crossing). Works element-wise
    on arrays of parameters, as used by the Monte Carlo error.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (A1 - A2) / (c - A2) - 1.0
        ratio = np.where(ratio > 0, ratio, np.nan)
        return T0 + dT * np.log(ratio)


def onset_uncertainty(popt, pcov, c=ALPHA_ONSET, n_samples=MC_SAMPLES, seed=0):
    """
    (std of the crossing, fraction of draws without a crossing), Monte Carlo
    over the full covariance.
    """
    if pcov is None or not np.all(np.isfinite(pcov)):
        return np.nan, 1.0
    rng = np.random.default_rng(seed)
    try:
        draws = rng.multivariate_normal(popt, pcov, size=n_samples, method="eigh")
    except Exception:
        return np.nan, 1.0
    t = temperature_at_alpha(c, *draws.T)
    ok = np.isfinite(t)
    frac_bad = float(1.0 - ok.mean())
    if ok.sum() < 100:
        return np.nan, frac_bad
    return float(np.std(t[ok])), frac_bad


def fit_onset(T, alpha, t0_min, c=ALPHA_ONSET):
    """
    Fit one shell's alpha(T) and read off the onset.

    *t0_min* is the lower bound on T0, the starting temperature of the heating
    run. Returns a dict with ``onset`` and ``onset_err`` (K, rounded to 0.1),
    the fitted ``A1, A2, T0, dT``, ``mc_undefined_frac``, and a ``note`` when
    no onset is defined:

      - fewer than 4 temperatures with data;
      - alpha already high (> 0.8) and flat (range < 0.15) over the whole
        window, i.e. the onset lies below the first sampled temperature;
      - the fitted plateau never reaches *c*;
      - the fit did not converge.
    """
    T = np.asarray(T, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    out = {"onset": None, "onset_err": None, "note": ""}
    mask = ~np.isnan(alpha)
    if mask.sum() < 4:
        out["note"] = "not enough data"
        return out
    if np.nanmin(alpha) > 0.8 and np.nanmax(alpha) - np.nanmin(alpha) < 0.15:
        out["note"] = f"< {T[0]:.0f} K"
        return out

    lo = [A1_BOUNDS[0], A2_BOUNDS[0], float(t0_min), DT_BOUNDS[0]]
    hi = [A1_BOUNDS[1], A2_BOUNDS[1], T0_MAX, DT_BOUNDS[1]]
    p0 = [float(np.clip(np.nanmin(alpha), lo[0], hi[0])),
          float(np.clip(np.nanmax(alpha), lo[1], hi[1])), 550.0, 50.0]
    try:
        popt, pcov = curve_fit(boltzmann, T[mask], alpha[mask], p0=p0,
                               bounds=(lo, hi), maxfev=10000)
    except RuntimeError:
        out["note"] = "fit did not converge"
        return out

    out.update(A1=popt[0], A2=popt[1], T0=popt[2], dT=popt[3])
    onset = float(temperature_at_alpha(c, *popt))
    if not np.isfinite(onset):
        out["note"] = f"plateau below alpha = {c}"
        return out
    err, frac_bad = onset_uncertainty(popt, pcov, c)
    out.update(onset=round(onset, 1),
               onset_err=round(err, 1) if np.isfinite(err) else None,
               mc_undefined_frac=round(frac_bad, 4))
    # Parameters that ended on a fit bound: their uncertainty is unreliable.
    out["at_bound"] = []
    for name, value, low, high in zip(("A1", "A2", "T0", "dT"), popt, lo, hi):
        if np.isclose(value, low) or np.isclose(value, high):
            out["at_bound"].append(name)
    return out


def fit_shells(alpha_table, t0_min, c=ALPHA_ONSET):
    """
    :func:`fit_onset` for every shell of an alpha(T) table (columns
    ``temperature, shell, alpha``). Returns {shell: fit dict}.
    """
    fits = {}
    for shell, g in alpha_table.groupby("shell"):
        g = g.sort_values("temperature")
        fits[int(shell)] = fit_onset(g["temperature"], g["alpha"], t0_min, c)
    return fits


def replicate_mean(values, errors):
    """
    Mean of per-replicate onsets and its uncertainty.

    The error is the larger of the propagated fit error, sqrt(sum sigma_i^2)/n,
    and the standard error of the mean, SD / sqrt(n). With n = 3 the
    SEM alone can be smaller than the individual fits support.
    """
    values = np.asarray(values, dtype=float)
    errors = np.asarray(errors, dtype=float)
    n = len(values)
    if n == 0:
        return np.nan, np.nan

    se_fit = np.sqrt(np.sum(errors ** 2)) / n          # NaN if any fit has no error
    se_mean = np.std(values, ddof=1) / np.sqrt(n) if n > 1 else np.nan
    # the larger of the two; np.fmax ignores a NaN in either one
    return float(np.mean(values)), float(np.fmax(se_fit, se_mean))
