<p align="center">
  <img src="assets/banner.png" alt="Ga–Pt nanoparticles of increasing size" width="100%">
</p>

# gapt-scalms

Analysis code and data for *Size and composition dependent structure of alloy nano-catalysts*
(Lorenzo Russotto, Cameron J. Owen, Laura Zichi, Kevin Rossi, Anders Johansson, Boris Kozinsky).

The MD trajectories of Ga–Pt nanoparticles (129, 303, 597 and 1936 atoms,
Ga10Pt90–Ga90Pt10) are analysed with [OVITO](#references). Please email lorenzor [at] mit [dot] edu if you are requesting MD data.
Per-frame results are stored as CSVs in `data/`, so every figure can be rebuilt
from this repository.

## Install

```bash
git clone https://github.com/mir-group/gapt-scalms.git
cd gapt-scalms
pip install -e .            # Python 3.11
```

## Rebuild the figures

```bash
python scripts/figures/fig2.py        # -> figures/fig2/
python scripts/figures/fig3.py        # -> figures/fig3/ (also prints the core compositions in the text)
python scripts/figures/fig4.py        # -> figures/fig4/ (plus onset_temperatures.csv, every fit)
python scripts/figures/fig5.py        # -> figures/fig5/ (also prints the surface numbers in the text)
python scripts/figures/si_fig1.py     # -> figures/si_fig1/
python scripts/figures/si_fig2.py     # -> figures/si_fig2/ (also prints the hull MAE)
python scripts/figures/si_fig3.py     # -> figures/si_fig3/
python scripts/figures/si_fig4.py     # -> figures/si_fig4/
```

See [FIGURES.md](FIGURES.md) for which script and data file make each panel.

## Recompute the data from trajectories

The MD trajectories are not included in this repository; they are available
from the authors on request. With them, copy `config.example.toml` to
`config.toml`, set `trajectory_root`, and run the scripts in `scripts/compute/`.
The command behind each data set is listed in [data/README.md](data/README.md).

## Layout

```
src/gapt_scalms/     library
  systems.py           sizes, compositions, replicates, trajectory files, frame selection
  shells.py            onion-peeling shell assignment (alpha-shape surface mesh)
  composition.py       shell-resolved Ga/Pt composition and replicate statistics
  surface.py           same-species surface ensembles, monomer fractions, ML coverage
  neighbors.py         coordination number and neighbor-list (Jaccard) stability
  dynamics.py          shell-resolved median squared displacement and diffusive exponent
  onset.py             Boltzmann fit of alpha(T) and the alpha = 0.5 onset temperature
  lindemann.py         shell-resolved local Lindemann index and melting temperature T_L
  structure.py         PTM crystalline fraction, core and bulk partial RDFs
  bulk.py              bulk E-V scans and convex hull, DFT vs Allegro
  timeline.py          frame -> time / temperature for the heating-hold-quench protocol
  data.py              naming and loading of the CSVs in data/
  config.py            local paths to the trajectories (config.toml)
  plotting.py          shared figure style
scripts/compute/     trajectory -> CSV
scripts/figures/     CSV -> figure panels
data/                cached analysis results
tests/               unit tests and regression tests against reference values
assets/              README banner
```

## Tests

```bash
pip install -e .[test]
pytest                      # trajectory tests are skipped unless config.toml is set
```

## Conventions

- Atom types: 1 = Ga, 2 = Pt.
- Shell 0 is the surface, shell 1 the sub-surface; shells 2, 3, … are labelled
  Core 1, Core 2, … in the figures.
- Replicates are `set2`, `set3`, `set4`. Error bars are the standard
  deviation across replicates unless stated otherwise.
- One frame = 1 ps. Heating 300 → 773 K and quenching 773 → 300 K run at
  20 K/ns, with a 20 ns hold at 773 K.

## License

Code: MIT (see [LICENSE](LICENSE)). Data in `data/`: CC BY 4.0 (see
[data/LICENSE](data/LICENSE)).

## References
If you use or make references to data or code contained in this repo, please cite:

- L. Russotto, C.J. Owen, L. Zichi, K. Rossi, A. Johansson, B. Kozinsky, *Size and composition dependent structure of alloy nano-catalysts*. 
https://doi.org/10.48550/arXiv.2612.04710

```bibtex
@article{russotto2026,
  author        = {Russotto, Lorenzo and Owen, Cameron J. and Zichi, Laura and Rossi, Kevin and Johansson, Anders and Kozinsky, Boris},
  title         = {Size and composition dependent structure of alloy nano-catalysts},
  journal       = {arXiv preprint arXiv:2612.04710},
  year          = {2026},
  eprint        = {2612.04710},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  doi           = {10.48550/arXiv.2612.04710},
  url           = {https://arxiv.org}
}
```

If you use this code, please also cite OVITO, which performs the trajectory analysis:

- A. Stukowski, *Visualization and analysis of atomistic simulation data with
  OVITO – the Open Visualization Tool*, Modelling Simul. Mater. Sci. Eng. **18**,
  015012 (2010). [doi:10.1088/0965-0393/18/1/015012](https://doi.org/10.1088/0965-0393/18/1/015012)

```bibtex
@article{stukowski2010ovito,
  author  = {Stukowski, Alexander},
  title   = {Visualization and analysis of atomistic simulation data with {OVITO}--the {O}pen {V}isualization {T}ool},
  journal = {Modelling and Simulation in Materials Science and Engineering},
  volume  = {18},
  number  = {1},
  pages   = {015012},
  year    = {2010},
  doi     = {10.1088/0965-0393/18/1/015012}
}
```
