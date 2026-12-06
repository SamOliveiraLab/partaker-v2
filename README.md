# PARTAKER v2

[![Paper: Bioinformatics 2026](https://img.shields.io/badge/paper-Bioinformatics%202026-blue)](https://doi.org/10.1093/bioinformatics/btag675)
[![PARTAKER v1 on Zenodo](https://img.shields.io/badge/v1-Zenodo%2010.5281%2Fzenodo.18844425-lightgrey)](https://doi.org/10.5281/zenodo.18844425)
![Python 3.10 | 3.11](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Analyze your time-lapse microscopy straight from the microscope, from raw ND2 files to single cells, biofilms and a digital twin.**

PARTAKER is a graphical Python tool from the [Oliveira Lab](https://www.oliveiralab.me) for deep-learning segmentation, tracking and fluorescence quantification of microbial cells in long, multi-position, multi-channel time-lapse experiments, such as microfluidic chambers. Version 1 is published in *Bioinformatics* ([doi:10.1093/bioinformatics/btag675](https://doi.org/10.1093/bioinformatics/btag675)).

PARTAKER v2 is a rewrite that adds **biofilm analysis** alongside single-cell analysis, and connects tracked cell data to a **digital twin** built on [Vivarium](https://github.com/vivarium-collective/process-bigraph).

## Features

- **Data ingest:** reads Nikon ND2 files with multiple positions, channels and time points.
- **Two analysis modes:** pick *Single Cell Analysis* or *Biofilm Cloud Analysis* at start-up.
- **Segmentation:** Cellpose and Omnipose, with per-position cached masks.
- **Tracking and lineage:** btrack (Bayesian tracking) and Trackastra (transformer-based), with an animated Cell View that plays back a cell's life, trajectory and morphology.
- **Environment View:** per-grid density and mean-speed maps across the chamber over time.
- **Fluorescence and morphology:** per-cell area, intensity and position, and RPU fluorescence units.
- **Biofilm analysis:** biofilm stages and dispersion analysis.
- **Digital twin:** exports tracked cells to [Viva-munk](https://github.com/vivarium-collective/Viva-munk), an agent-based simulator on Vivarium, to compare measured growth with simulated growth.

See [ROADMAP.md](ROADMAP.md) for what's done and what's next.

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
git clone https://github.com/SamOliveiraLab/partaker-v2.git
cd partaker-v2
uv run gui
```

Python 3.10 or 3.11. The first run installs everything. At start, pick the mode: Single Cell Analysis or Biofilm Cloud Analysis.

## Digital twin (Vivarium)

- [Viva-munk](https://github.com/vivarium-collective/Viva-munk), the twin simulator ([lab copy](https://github.com/SamOliveiraLab/Viva-munk), [documentation](https://vivarium-collective.github.io/Viva-munk/))
- [process-bigraph](https://github.com/vivarium-collective/process-bigraph), the Vivarium engine it runs on

The current twin was built from one recording: position 0, frames 0 to 27 (5 minutes per frame, 135 minutes in total), 0.0645 µm per pixel, registered, cropped to the chamber region. The tracking export used is `enhanced_tracking_data_all_tracks_registered_p0_f0-27.csv`. Ask the lab for access to the raw data.

## Related

- [PARTAKER v1](https://github.com/SamOliveiraLab/partaker), the published version ([tutorials and docs](https://samoliveiralab.github.io/partaker))
- Segmentation benchmark and U-Net training datasets on [Zenodo](https://zenodo.org/records/20577330)

## Citing PARTAKER

If PARTAKER helps your research, please cite:

> Libutti-Núñez HH, Akindipe BA, Rastaghi H, Hashemi N, Oliveira SMD. Partaker: deep-learning-based single-cell-resolution analysis of multi-dimensional, long-term, microfluidic-based time-lapse microscopy data. *Bioinformatics*. 2026;42(9):btag675. [doi:10.1093/bioinformatics/btag675](https://doi.org/10.1093/bioinformatics/btag675)

GitHub's "Cite this repository" button uses [CITATION.cff](CITATION.cff).

## Contributing

Bug reports, feature requests and pull requests are welcome. Please open an [issue](https://github.com/SamOliveiraLab/partaker-v2/issues) first for larger changes.

## License

PARTAKER v2 is released under the [MIT License](LICENSE), the same license as PARTAKER v1.

## Acknowledgements

Developed at the Oliveira Lab, North Carolina A&T State University. The published work was supported by the National Science Foundation, DARPA and the North Carolina Collaboratory.
