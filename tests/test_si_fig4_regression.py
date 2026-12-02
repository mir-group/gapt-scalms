"""
SI Fig. 4 (Lindemann check): the agreement with the Fig. 4 onsets quoted in the SI.
"""

import numpy as np

import fig4  # scripts/figures, see conftest.py
import si_fig4
from gapt_scalms import data
from gapt_scalms.lindemann import melting_temperatures
from gapt_scalms.systems import SETS


def test_parity_with_diffusion_onsets():
    t = si_fig4.comparison(fig4.onset_table())
    assert len(t) == 36 and t["T_L"].notna().all()
    d = t["T_L"] - t["T_alpha"]
    assert np.isclose(np.corrcoef(t["T_L"], t["T_alpha"])[0, 1], 0.975, atol=0.001)
    assert np.isclose(d.mean(), 8, atol=1) and np.isclose(d.abs().mean(), 19, atol=1)


def test_shells_melt_surface_first_in_every_run():
    for size in fig4.PANEL_SIZES:
        for comp in fig4.COMPOSITIONS:
            for s in SETS:
                tl = melting_temperatures(data.load_table("lindemann", s, size, comp, "heating"))
                assert np.all(np.diff([tl[k] for k in sorted(tl)]) > -10), (size, comp, s)
