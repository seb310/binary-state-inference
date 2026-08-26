# Binary-State Dynamics and Inference

This repository provides a clean implementation of the forward AME–LNA framework for stochastic binary-state dynamics on networks. It currently includes a generic neighbourhood-resolved AME framework, a reduced LNA covariance implementation for SIS dynamics, and utilities for generating configuration-model networks and simulating SIS processes on fixed graphs. The package retains its original `bsinference` name because it was primarily developed as the foundation for an inference framework; the inferential machinery is not yet implemented.

## Covariance scaling

The reduced LNA covariance computed by the codebase is stored on the fluctuation scale:

$$
C(t)=N\,\operatorname{Cov}\!\left[\boldsymbol{\phi}(t)\right].
$$

Covariances of the reduced densities are recovered by dividing by the realised
population size. For example,

$$
\operatorname{Var}[\phi_S(t)] \approx \frac{C_{\phi_S,\phi_S}(t)}{N}.
$$

## Repository layout

```text
.
├── README.md
├── LICENSE
├── pyproject.toml
├── environment.yml
├── src/
│   └── bsinference/
│       ├── ame/
│       ├── lna/
│       ├── ssm/
│       ├── inference/
│       └── simulation/
├── notebooks/
└── tests/
```

The directories have the following roles:

### `src/bsinference/ame/`

Deterministic AME equations, closures, degree-distribution utilities, and ODE solvers.


### `src/bsinference/lna/`

Jacobian, diffusion matrix, covariance ODE solvers.


### `src/bsinference/ssm/`

Observation models, Gaussian transition models, Kalman filtering, and smoothing.


```text
Currently not implemented.
```

### `src/bsinference/inference/`

Planned likelihood, optimisation, and Bayesian-inference utilities.

```text
Currently not implemented.
```

### `src/bsinference/simulation/`

Simulation utilities used for validation and synthetic-data generation.

### `notebooks/`

Exploratory and explanatory notebooks.

### `tests/`

Unit and regression tests.

## Development environment

This project uses conda for local development. The environment file installs the package in editable mode with the development and
simulation dependencies. It also installs `graph-tool` from conda-forge, as required
by the graph-generation utilities.

## Installation

To install the package, simply create and activate the provided virtual environment as follows:

```bash
conda env create -f environment.yml
conda activate binary-state-inference
```

### Registering the Jupyter kernel

After activating the environment, VS Code and Jupyter should normally detect it
automatically. If it does not appear in the available notebook kernels, register
it manually:

```bash
python -m ipykernel install \
    --user \
    --name binary-state-inference \
    --display-name "Python (binary-state-inference)"
```

## Usage

Please see the two provided notebooks for usage instructions.

- `notebooks/01_sis_lna_workflow.ipynb` – Explains the package's main interfaces and workflow.
- `notebooks/02_sis_example.ipynb` – Provides a worked end-to-end example that computes the variance of the susceptible-node fraction across repeated SIS processes on a configuration-model graph.
