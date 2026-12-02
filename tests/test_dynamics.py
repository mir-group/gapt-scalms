import numpy as np
import pandas as pd

from gapt_scalms import timeline
from gapt_scalms.dynamics import (alpha_vs_temperature, squared_displacements,
                                  temperature_ladder)
from gapt_scalms.onset import boltzmann, fit_onset, replicate_mean, temperature_at_alpha


def test_heating_frame_is_exact():
    # Every ladder temperature maps to an integer frame without truncation loss
    for t_start in (300.0, 50.0):
        for T in temperature_ladder(t_start):
            assert timeline.heating_frame(T, t_start) == round((T - t_start) * 50)


def test_temperature_ladder():
    ladder = temperature_ladder(300.0)
    assert ladder[:2] == [325, 350] and ladder[-2:] == [750, 773]
    assert temperature_ladder(50.0)[0] == 100


def snap(shells, xs):
    return pd.DataFrame({"id": range(len(xs)), "shell": shells, "x": xs,
                         "y": 0.0, "z": 0.0})


def test_squared_displacements_lagrangian():
    # Atom 1 moves from shell 1 to shell 0; its displacement counts for shell 1
    snaps = {0: snap([0, 1], [0.0, 0.0]), 5: snap([0, 0], [1.0, 2.0]),
             10: snap([0, 0], [2.0, 4.0])}
    sd = squared_displacements(snaps, 5)
    assert sd[sd["shell"] == 1]["sd"].tolist() == [4.0]
    assert sorted(sd[sd["shell"] == 0]["sd"]) == [1.0, 1.0, 4.0]
    assert len(squared_displacements(snaps, 15)) == 0


def test_alpha_from_power_law():
    lags = np.array([10, 20, 40, 80])
    md = pd.DataFrame({"temperature": 500, "shell": 0, "lag_time_ps": lags,
                       "median_sd_A2": 0.3 * lags ** 0.7})
    assert np.isclose(alpha_vs_temperature(md)["alpha"].item(), 0.7)


def test_onset_of_clean_sigmoid():
    T = np.arange(325, 776, 25.0)
    fit = fit_onset(T, boltzmann(T, 0.05, 1.0, 550.0, 30.0), t0_min=300.0)
    assert np.isclose(fit["onset"], float(temperature_at_alpha(0.5, 0.05, 1.0, 550.0, 30.0)),
                      atol=0.1)


def test_onset_below_window():
    T = np.arange(325, 776, 25.0)
    assert fit_onset(T, np.full(T.size, 0.95), t0_min=300.0)["note"] == "< 325 K"


def test_replicate_mean_takes_larger_error():
    m, e = replicate_mean([500, 501, 502], [10, 10, 10])
    assert m == 501 and np.isclose(e, np.sqrt(300) / 3)       # fit error dominates
    m, e = replicate_mean([480, 500, 520], [1, 1, 1])
    assert np.isclose(e, 20 / np.sqrt(3))                       # SEM dominates
