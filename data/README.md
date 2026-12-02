# Data

## pt_vs_shell/

Ga and Pt counts per onion-peel shell, one row per (frame, shell):
`frame, shell, n_Ga, n_Pt, n_total, pt_fraction, ga_fraction`.
Fractions are rounded to 3 decimals. Shells: 3 (129 atoms), 4 (303), 5 (597).
Produced by `scripts/compute/pt_vs_shell.py` (alpha-shape radius 2.8 Å,
smoothing level 3).

| label | segment | frames | systems |
|---|---|---|---|
| `ss_last5ns` | 773 K hold | 15000–19990, every 10 (last 5 ns) | all sizes, Ga10Pt90–Ga90Pt10, set2–4 |
| `ss_full` | 773 K hold | 0–19990, every 10 | 597 atoms; Ga10/20/30/50/70/90, set2–4 |
| `rampup` | heating 300 → 773 K | 0–23640, every 10 | 597 atoms; Ga10/20/30/50/70/90, set2–4 |

```bash
python scripts/compute/pt_vs_shell.py --sets set2 set3 set4 --sizes 129 303 597 \
    --compositions Ga10Pt90 Ga20Pt80 Ga30Pt70 Ga40Pt60 Ga50Pt50 Ga60Pt40 Ga70Pt30 Ga80Pt20 Ga90Pt10 \
    --segments ss --frame_start -5000 --frame_step 10 --label ss_last5ns
python scripts/compute/pt_vs_shell.py --sets set2 set3 set4 --sizes 597 \
    --compositions Ga10Pt90 Ga20Pt80 Ga30Pt70 Ga50Pt50 Ga70Pt30 Ga90Pt10 \
    --segments ss --frame_step 10 --label ss_full
python scripts/compute/pt_vs_shell.py --sets set2 set3 set4 --sizes 597 \
    --compositions Ga10Pt90 Ga20Pt80 Ga30Pt70 Ga50Pt50 Ga70Pt30 Ga90Pt10 \
    --segments rampup --frame_step 10 --label rampup
```

## surface_ensembles/

Same-species ensembles in the surface monolayer, one row per frame. Columns per
species X (Ga, Pt): `n_X_surface`, `X_coverage` (fraction of surface atoms),
`X_n_clusters`, `X_monomers/dimers/trimers/four_plus` (ensemble counts),
`X_*_pct` (percent of X's ensembles), `X_monomer_atom_pct` (percent of X's
surface atoms in monomers). Surface: alpha-shape radius 2.8 Å; ensemble cutoff
3.5 Å. Produced by `scripts/compute/surface_ensembles.py`.

| label | segment | frames | systems |
|---|---|---|---|
| `ss_last5ns` | 773 K hold | 15000–19990, every 10 (last 5 ns) | all sizes, Ga10Pt90–Ga90Pt10, set2–4 |

```bash
python scripts/compute/surface_ensembles.py --sets set2 set3 set4 --sizes 129 303 597 \
    --compositions Ga10Pt90 Ga20Pt80 Ga30Pt70 Ga40Pt60 Ga50Pt50 Ga60Pt40 Ga70Pt30 Ga80Pt20 Ga90Pt10 \
    --segments ss --frame_start -5000 --frame_step 10 --label ss_last5ns
```

## neighbor_tracking/

Coordination of selected atoms, one row per (frame, atom): `cn`, `n_Ga`,
`n_Pt`, and `neighbor_ids` (space-separated particle identifiers), all
neighbors within 3.5 Å. Produced by `scripts/compute/neighbor_tracking.py`.

| label | system | atoms | frames |
|---|---|---|---|
| `ss_7to8ns` | set2, 129 atoms, Ga10Pt90, 773 K hold | Ga 7, 114, 108 (surface monomers chosen by inspection) | 7000–8000, every frame (1 ps) |

```bash
python scripts/compute/neighbor_tracking.py --set set2 --size 129 --composition Ga10Pt90 \
    --segment ss --atoms 7 114 108 --frame_start 7000 --frame_end 8000 --label ss_7to8ns
```

## median_sd/

Shell-resolved median squared displacement along the heating ramp, one row per
(temperature, shell, lag): `temperature` (K), `shell`, `lag_time_ps`,
`median_sd_A2` (Å²). At each temperature a 250 ps window centred on it is
onion-peeled every 5 ps; squared displacements over each lag are pooled over
atoms and origins with Lagrangian shell membership (shell at the origin).
Lags 10–150 ps; near 773 K the window is clamped to the end of the ramp, so
the longest lags drop out. Produced by `scripts/compute/median_sd.py`.

| label | heating run | temperatures | systems |
|---|---|---|---|
| `heating` | from 50 K (Ga90Pt10, Ga80Pt20) or 300 K (Ga70Pt30, Ga60Pt40), 20 K/ns | 100 or 325 K to 750 K in 25 K steps, and 773 K | 303 and 597 atoms, set2–4 |

```bash
python scripts/compute/median_sd.py --sets set2 set3 set4 --sizes 303 597 \
    --compositions Ga90Pt10 Ga80Pt20 Ga70Pt30 Ga60Pt40
```

`pt_vs_shell/` also holds `rampdown_last5ns` (last 5 ns of the quench, every
10 ps) for Ga40Pt60 at 597 and 1936 atoms, set2–4: the core composition quoted
with Fig. 3 (shells 2 and deeper = atoms left after peeling two shells).

```bash
python scripts/compute/pt_vs_shell.py --sets set2 set3 set4 --sizes 597 1936 --compositions Ga40Pt60 \
    --segments rampdown --frame_start -5000 --frame_step 10 --label rampdown_last5ns
```

## lindemann/

Shell-resolved local Lindemann index along the heating ramp, one row per
(temperature, shell): `temperature` (K), `shell`, `n_atoms`,
`lindemann_mean`, `lindemann_median`, and the same two for the central 100 ps
of the window (`*_100ps`). Same heating runs, temperatures and 250 ps windows
as `median_sd/`, read every 1 ps. Per atom, the mean over its neighbours
(within 3.5 Å at the start of the window) of std(r_ij) / mean(r_ij); shell
membership at the start of the window. Near 773 K the window is clamped to the
end of the ramp. Produced by `scripts/compute/lindemann.py`; label `heating`,
303 and 597 atoms, set2–4, Ga90Pt10–Ga60Pt40.

```
python scripts/compute/lindemann.py --sets set2 set3 set4 --sizes 303 597 \
    --compositions Ga90Pt10 Ga80Pt20 Ga70Pt30 Ga60Pt40
```

## crystalline_fraction/

PTM crystalline fraction (FCC + HCP + BCC over all atoms) per frame: `frame`,
`crystalline_fraction`. Produced by `scripts/compute/crystalline_fraction.py`.

| label | run | frames | systems |
|---|---|---|---|
| `full` | heating + hold + quench, concatenated | every 100 (100 ps) | 597 atoms, Ga10Pt90–Ga90Pt10 and Ga0Pt100, set2–4 |
| `quench20`, `quench10`, `quench5` | quench 773 → 300 K at 20, 10, 5 K/ns | every 10 (10 ps) | 129 atoms Ga20Pt80, set2 |

The 10 and 5 K/ns quenches restart from the end of the set2 773 K hold. Ga0Pt100
was dumped one file per segment, so its full run is a few frames longer and its
last 50 samples end 0.1 ns later (about 2 K) than the other compositions'.

```bash
python scripts/compute/crystalline_fraction.py --sets set2 set3 set4 --sizes 597 \
    --compositions Ga10Pt90 Ga20Pt80 Ga30Pt70 Ga40Pt60 Ga50Pt50 Ga60Pt40 Ga70Pt30 Ga80Pt20 Ga90Pt10 Ga0Pt100 \
    --frame_step 100 --label full
for r in 20 10 5; do
  python scripts/compute/crystalline_fraction.py --sets set2 --sizes 129 --compositions Ga20Pt80 \
      --quench_rate $r --frame_step 10 --label quench$r
done
```

## prdf/

Partial RDFs, cutoff 6 Å, 200 bins, mean and std over frames:
`r, g_{total,GaGa,GaPt,PtPt}_{mean,std}`. Produced by `scripts/compute/prdf.py`.

- `prdf_core_set4_{597,1936}_Ga40Pt60_rampdown_last5ns.csv`: centres are the
  core atoms (left after peeling two shells), neighbours all atoms; last 5 ns
  of the quench, every 10 ps. Unnormalised shape (counts / shell volume).
- `prdf_bulk_{gapt2,ga3pt5}.csv`: periodic cells at 300 K (NPT), last 1500 ps
  every 10 ps, OVITO coordination analysis.

```bash
python scripts/compute/prdf.py core --sets set4 --sizes 597 1936 --composition Ga40Pt60 \
    --frame_start -5000 --frame_step 10 --label rampdown_last5ns
python scripts/compute/prdf.py bulk --phases gapt2 ga3pt5 --frame_start -1500 --frame_step 10
```

## duc/

`duc_core_structure.csv`: output of the density-based unsupervised classifier
(DUC) for the core of Ga40Pt60 at 597 (2.7 nm) and 1936 (3.8 nm) atoms, three
replicates each, one row per (trajectory, structure):
`diameter, replica, n_atoms, structure, core_percentage`. `core_percentage` is
the percent of core Ga atoms carrying that ordered-phase label (GaPt, Ga3Pt5,
GaPt2, GaPt3 cubic, GaPt3 tetragonal), pooled over the last 5 ns of the quench.
The per-atom labels and the classifier run are not part of this repository.

## bulk_energies/

`bulk_energies_ev.csv`: energy vs volume of eight ordered bulk phases (Ga,
Ga5Pt, Ga7Pt3, Ga2Pt, GaPt, GaPt2, GaPt3, Pt), 21 isotropically scaled cells
each, one row per (phase, volume point):
`phase, point, nGa, nPt, N, x_Pt, volume_A3, volume_per_atom, E_dft_total, E_dft_per_atom, E_allegro_total, E_allegro_per_atom`.
Energies in eV, volumes in Å³; point 11 is the reference cell.

- DFT: VASP 5.4.4 single points, PBE + D3 (`IVDW = 11`), PAW `Ga_d` and `Pt`,
  `ENCUT = 450`, `KSPACING = 0.1`, `ISMEAR = 1`, `SIGMA = 0.2`, `EDIFF = 1e-5`,
  non-spin-polarized. Energy: free energy (`free energy TOTEN`).
- Allegro: the production model (r_max = 6 Å, l_max = 4), LAMMPS `run 0` on the
  same cells.
