# CoTF

CoTF is a time-series forecasting implementation for cloud workload data. The
training entry point is configured with YAML files so that small checks and full
experiment grids use the same code.

## Project structure

```text
.
|-- configs/
|   |-- cotf_example.yaml
|   `-- cotf_full.yaml
|-- data/
|-- main/
|   `-- main_cotf.py
|-- model/
|-- scripts/
|   `-- run_example.sh
|-- config.py
|-- requirements.txt
`-- utils.py
```

## Installation

Python 3.7 or newer is required. Create an environment and install dependencies:

```bash
python -m pip install -r requirements.txt
```

For a CUDA-enabled GPU, install the PyTorch build matching the local CUDA
version first, then install the remaining requirements.

## Run

Run the lightweight example from the project root:

```bash
bash scripts/run_example.sh
```

The equivalent direct command is:

```bash
python main/main_cotf.py --config configs/cotf_example.yaml
```

Run the complete parameter grid:

```bash
python main/main_cotf.py --config configs/cotf_full.yaml
```

Results are written below the `output_dir` configured in YAML. Each run saves
`MAPE.npy`, `RMSE.npy`, and `model.pt`.

## Configuration

- `datasets`: dataset names declared in `config.py`.
- `seeds`: random seeds; each seed creates an independent run.
- `training`: window sizes, optimizer settings, epochs, and early stopping.
- `evaluation`: optional validation/test batch limits. Use `null` for all data.
- `search`: one value for a single run or multiple values for a grid search.
- `output_dir`: output directory, relative to the project root unless absolute.
