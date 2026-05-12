# rtn-analysis

rtn-analysis is a group of Python scripts that assist in analysis of HCD data.
It is designed to create noisecubes, detect RTN, visualize RTN, and simulate RTN.

# Installation

Start by cloning the repository:

```bash
git clone git@github.com:BlackCAT-CubeSat/rtn-analysis.git
```

## With Rye

Navigate to the repository directory and install the library's dependencies. The easiest way is to use [the Python dependency manager, `rye`](https://rye.astral.sh/):

```bash
rye sync
```

## With Pip

If you don't have `rye` installed, you can install the dependencies manually:

```bash
python -m venv .venv
source .venv/bin/activate
pip install .
```

# Usage

All files can be accessed through jupyter notebooks. 
rtn_noisecube provides a way to make noisecubes from a given path.
rtn_run provides a way to input a noisecube and output the percentage of rtn along with amplitude and frequency detection.
rtn_sim provides a way to simulate rtn.
rtn_viz provides a way to look at the rtn from the output of rtn_run.
