import numpy as np

from gapt_scalms.lindemann import crossing_temperature, lindemann_per_atom, neighbor_pairs


def lattice():
    g = np.arange(3) * 2.5
    return np.array(np.meshgrid(g, g, g)).reshape(3, -1).T


def test_rigid_motion_gives_zero():
    x = lattice()
    angle = np.linspace(0, 1, 20)
    rot = [np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
           for a in angle]
    traj = np.array([x @ r.T + 3.0 * a for r, a in zip(rot, angle)])
    d = lindemann_per_atom(traj, neighbor_pairs(x))
    assert np.allclose(d, 0, atol=1e-12)


def test_known_fluctuation():
    # Two atoms whose distance alternates 0.9 / 1.1: std/mean = 0.1
    traj = np.array([[[0, 0, 0], [r, 0, 0]] for r in (0.9, 1.1) * 50], float)
    d = lindemann_per_atom(traj, np.array([[0, 1]]))
    assert np.allclose(d, 0.1)


def test_independent_of_atom_order():
    rng = np.random.default_rng(0)
    x = lattice()
    traj = x + 0.1 * rng.standard_normal((30,) + x.shape)
    perm = rng.permutation(len(x))
    a = lindemann_per_atom(traj, neighbor_pairs(x))
    b = lindemann_per_atom(traj[:, perm], neighbor_pairs(x[perm]))
    assert np.allclose(a[perm], b)


def test_crossing_temperature():
    T = [300, 325, 350, 375]
    assert crossing_temperature(T, [0.05, 0.10, 0.20, 0.30], 0.15) == 337.5
    assert np.isnan(crossing_temperature(T, [0.05, 0.06, 0.07, 0.08], 0.15))
    assert np.isnan(crossing_temperature(T, [0.20, 0.30, 0.30, 0.30], 0.15))
