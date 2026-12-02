# Figures

Which script and data make each panel. Figure scripts write to `figures/<name>/`
as PNG and PDF (most also SVG).

Error bars are mean ± standard deviation over the three replicates (set2–4)
unless stated otherwise.

## Figure 2 — radial elemental segregation

`python scripts/figures/fig2.py`

| Panel | Content | Data (`data/pt_vs_shell/`) | Compute |
|---|---|---|---|
| a | ΔPt vs shell, 597 atoms, Ga10/30/50/70/90 | `*_597_*_ss_last5ns_frames.csv` | `pt_vs_shell.py --label ss_last5ns` |
| b | ΔPt vs shell, Ga20Pt80, 129/303/597 atoms | `*_{129,303,597}_Ga20Pt80_ss_last5ns_frames.csv` | same |
| c | surface ΔPt vs time, 597 atoms, Ga10/30/50/70/90 | `*_597_*_{rampup,ss_full}_frames.csv` | `pt_vs_shell.py --label rampup`, `--label ss_full` |
| d | surface / sub-surface / core ΔPt vs time, 597 atoms Ga20Pt80 | `*_597_Ga20Pt80_{rampup,ss_full}_frames.csv` | same |

ΔPt is the shell Pt at.% minus the nominal Pt at.%. a, b: average over the last
5 ns of the hold. c, d: 100 ps rolling mean; the core in d pools shells 2–4.

## Figure 3 — core structure and chemical ordering

`python scripts/figures/fig3.py` (also prints the core compositions quoted in the text)

| Panel | Content | Data | Compute |
|---|---|---|---|
| a | crystalline fraction vs composition, 597 atoms, end of the quench | `crystalline_fraction/*_597_*_full_frames.csv` | `crystalline_fraction.py --label full` |
| c | crystalline fraction vs T during the quench, 129 atoms Ga20Pt80, 20/10/5 K/ns | `crystalline_fraction/*_129_Ga20Pt80_quench{20,10,5}_frames.csv` | `crystalline_fraction.py --quench_rate` |
| d | DUC classification of the core Ga, Ga40Pt60, 597 and 1936 atoms, per replicate, end of the quench | `duc/duc_core_structure.csv` | — (classifier run not included) |
| f | core vs bulk partial RDFs, Ga40Pt60, 597 and 1936 atoms | `prdf/` | `prdf.py core`, `prdf.py bulk` |

a: crystalline = PTM FCC + HCP + BCC, averaged over the last 5 ns of the quench.
c: single runs (set2), rolling mean ± std over 20 K. d: percent of core Ga
atoms carrying each ordered-phase label, pooled over the last 5 ns of the
quench. f: each curve scaled to its own maximum.

## Figure 4 — shell-resolved onset of diffusive motion

`python scripts/figures/fig4.py` (also writes `onset_temperatures.csv` with every fit)

| Panel | Content | Data | Compute |
|---|---|---|---|
| a | onset temperature of surface and core vs composition, 597 and 303 atoms | `median_sd/*_heating.csv` | `median_sd.py` |
| b | α(T) per shell with Boltzmann fits, 597 atoms Ga70Pt30, set2 | `median_sd/median_sd_set2_597_Ga70Pt30_heating.csv` | same |

α is the slope of log MedSD vs log lag time (10–150 ps). The onset is where a
Boltzmann sigmoid fitted to α(T) crosses α = 0.5. Error bars in a are the
larger of the propagated fit error and the standard error of the mean.

## Figure 5 — surface ensembles and Ga monomer dynamics

`python scripts/figures/fig5.py` (also prints the surface numbers quoted in the text)

| Panel | Content | Data | Compute |
|---|---|---|---|
| a | monomer % of Pt and Ga surface ensembles vs composition, 303 atoms | `surface_ensembles/*_303_*_ss_last5ns_frames.csv` | `surface_ensembles.py --label ss_last5ns` |
| c | Jaccard index and coordination number of Ga atoms 7, 114, 108; 129 atoms Ga10Pt90, set2 | `neighbor_tracking/*_set2_129_Ga10Pt90_ss_7to8ns_frames.csv` | `neighbor_tracking.py --label ss_7to8ns` |

c: 1 ns window of the 773 K hold, 10 ps rolling mean.

## SI Figure 1 — energy vs volume of the bulk phases

`python scripts/figures/si_fig1.py`

| Content | Data |
|---|---|
| energy vs volume relative to each phase's DFT minimum (meV/atom), DFT and Allegro, eight Ga–Pt phases | `bulk_energies/bulk_energies_ev.csv` |

## SI Figure 2 — convex hull

`python scripts/figures/si_fig2.py` (also prints the MAE quoted in the SI)

| Content | Data |
|---|---|
| formation energy vs composition, DFT and Allegro, with the Allegro − DFT residual | `bulk_energies/bulk_energies_ev.csv` |

Each phase's energy is the minimum of its volume scan; formation energies are
referenced to the Ga and Pt minima of the same method.

## SI Figure 3 — diffusion onset, 597 atoms Ga70Pt30

`python scripts/figures/si_fig3.py`

| Panel | Content | Data |
|---|---|---|
| a | MedSD vs lag time per shell at 12 temperatures | `median_sd/median_sd_set2_597_Ga70Pt30_heating.csv` |
| b | α(T) measured and fitted, with the α = 0.5 onsets | same |

## SI Figure 4 — Lindemann criterion

`python scripts/figures/si_fig4.py` (also prints the agreement with the Fig. 4 onsets)

| Panel | Content | Data | Compute |
|---|---|---|---|
| a | local Lindemann index per shell vs T, 597 atoms Ga80Pt20, Ga70Pt30, Ga60Pt40, set2 | `lindemann/lindemann_set2_597_*_heating.csv` | `lindemann.py` |
| b | Lindemann melting temperature T_L vs the Fig. 4 onset, all shells, sizes and compositions | `lindemann/`, `median_sd/` | `lindemann.py`, `median_sd.py` |

T_L is where the index first crosses 0.15. a: dotted lines mark the Fig. 4
onsets of the same run. b: error bars on T_L are the standard error of the mean.
