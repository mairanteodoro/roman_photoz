# roman_photoz

Tool for determining photometric redshift from Roman catalogs.

## Installation

```bash
pip install roman_photoz
```

## Setup and run

For the full step-by-step guide — setting the required environment
variables, running `roman-photoz --setup`, creating a simulated catalog, and
running `roman-photoz` — see
[`docs/installation.rst`](docs/installation.rst).

### Photo-z algorithms

Default production path remains **LePhare** via RAIL (`--algorithm lephare`).
A second RAIL-backed algorithm, **BPZ** (BPZlite), is available behind the same
CLI/process interface:

```bash
pip install "roman_photoz[bpz]"   # pulls pz-rail-bpz
roman-photoz --algorithm bpz --input-filename catalog.parquet \
  --output-filename out.parquet
```

Base installs keep `pz-rail` + `pz-rail-lephare` only (no pure-LePhare fork).

## Development

To install the development version, clone the repository and install it in
editable mode:

```bash
git clone https://github.com/spacetelescope/roman_photoz.git
cd roman_photoz
pip install -e ".[dev]"
```
