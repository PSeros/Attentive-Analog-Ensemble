# Attentive Analog Ensemble (A2E)

Attentive Analog Ensemble (A2E) is a TensorFlow/Keras 3 framework for probabilistic weather postprocessing. It rethinks the traditional Analog Ensemble (AnEn) by replacing hard analog retrieval with a differentiable cross-attention mechanism, enabling end-to-end learning of analog similarity directly from probabilistic scoring rules such as CRPS and SCRPS.

The framework includes three model variants:

- **A2E** – single-location attentive analog retrieval
- **CA2E** – conditional multi-location variant with shared model weights and location-specific embeddings
- **SA2E** – spatial extension for spatiotemporal modeling across multiple locations

## Motivation

The classical Analog Ensemble is effective for generating probabilistic forecasts, but it has several limitations:

- similarity is based on manually weighted linear predictor combinations
- weight optimization becomes expensive in higher dimensions
- locations are typically modeled independently
- temporal context is short
- analog retrieval is non-differentiable and cannot be trained end-to-end with backpropagation

A2E addresses these limitations by treating:

- the **current forecast** as the **query**
- **historical forecasts** as **keys**
- **historical observations** as **values**

Cross-attention then acts as a soft analog retrieval mechanism, with attention weights defining how strongly each historical observation contributes to the predictive distribution. Because this retrieval is differentiable, the model can learn nonlinear similarity representations in latent space.

## Core idea

A2E combines two main components:

### 1. Embedding Network

A Siamese WaveNet-inspired encoder maps forecast sequences into a shared latent space. The encoder is designed to capture:

- nonlinear feature interactions
- long temporal context
- efficient sequence processing through dilated causal convolutions
- optional conditioning or spatial structure depending on the model variant

### 2. Cross-Attention Retrieval

The query embedding attends to historical forecast embeddings. The resulting weights are used to construct a weighted ensemble of historical observations, which defines the predictive distribution for the target timestep.

## Model variants

### A2E

The base model for single-location probabilistic forecasting. It uses a Siamese encoder and a differentiable cross-attention retrieval layer.

A2E, CA2E and SA2E are trained with "encode once, query many": every training step encodes whole series once and takes the archive keys of each sample as rows of these shared embeddings. With the receptive field of the encoder equal to `seq_len`, every key equals the embedding of its archive window encoded on its own. Queries are encoded from their own windows. For cosine similarity, Pearson correlation and the scaled dot product, the logits of each query are computed against the whole encoded series and the archive windows of the query are gathered from them. `key_stride = n` uses every n-th archive window as key (default 1: all).

### CA2E

Conditional A2E extends the embedding network with location embeddings, allowing a single model to generalize across multiple locations. This supports transfer learning across sites and makes it easier to add new locations later by learning only their latent representation.

### SA2E

Spatial A2E extends the temporal encoder with spatial convolutions so that the latent state of one location can incorporate information from neighboring or jointly modeled locations.

## Repository structure

The package is organized into modular subpackages:

```
A2E/
    callbacks/
    factory/
    io/
    layer/
    loss/
    metrics/
    model/
    pipeline/
```

These modules cover model definitions, neural layers, training pipelines, callbacks, metrics, loss functions, and high-level workflow orchestration.

## Adding a custom encoder

A2E is designed to be extensible. To add a custom encoder, you need to register it across the model, pipeline, factory, and configuration layers so that it can be instantiated through the standard API.

In general, adding a new encoder requires the following steps:

1. **Implement the encoder layer** in `layer/`  
   Add the encoder implementation as a reusable neural network layer. This layer should define how forecast inputs are mapped into the latent representation used for attention-based retrieval.

2. **Create the model definition** in `model/`  
   Add the model class that uses your new encoder as part of the A2E architecture.

3. **Create the corresponding pipeline** in `pipeline/`  
   Implement the data-preparation pipeline required by your encoder. This includes any model-specific preprocessing, reshaping, or dataset construction.

4. **Register the encoder in the factory** in `factory/factory.py`  
   Extend the factory logic so the framework can instantiate your model and pipeline from the configuration.

5. **Register the configuration** in `io/config.py`  
   Add the required configuration fields and make sure the new encoder or model type can be selected through `ModelConfig`.

After these steps, the encoder should be available through the regular training and inference workflow exposed by the API.

As a rule of thumb:

- use `layer/` for the reusable encoder implementation
- use `model/` for the architecture that integrates the encoder
- use `pipeline/` for data preparation
- use `factory/factory.py` for object creation and dispatch
- use `io/config.py` for user-facing configuration and registration

This design keeps custom extensions aligned with the existing A2E structure and ensures that new encoder types can be used consistently across training, embedding generation, and retrieval workflows.

## Key components

### `model/`

Contains the model implementations for A2E, CA2E, SA2E, and the classical Analog Ensemble baseline. The core A2E model:

1. encodes current and historical forecasts with a shared encoder
2. computes similarity-based attention weights
3. returns aligned historical observations and weights for training against probabilistic losses

### `layer/`

Contains the neural building blocks:

- `cross_attention.py` – differentiable retrieval with configurable similarity metrics
- `encoder.py` – WaveNet-style temporal encoder
- `spatial_encoder.py` – spatiotemporal extension for SA2E

The cross-attention layer supports multiple similarity metrics, including cosine similarity, Pearson correlation, scaled dot product, and Euclidean distance. It also supports optional top-k selection during retrieval.

### `pipeline/`

Builds training datasets and preprocessing workflows for the supported model types. The pipeline layer handles train/test splitting, normalization, and model-specific data preparation. The normalization statistics are computed from the time steps before the validation period. A2E, CA2E and SA2E steps hold whole series and the indices of `batch_size` samples into them (CA2E: the series of `sites_per_step` locations per step; SA2E: one series with the forecasts of the location and its neighbours); MiniA2E samples carry their own sliding windows.

### `io/`

Provides the main workflow interface through an `Api` class that covers:

- training
- embedding generation
- embedding-based retrieval

It also includes model configuration serialization and plotting utilities.

## Training workflow

The repository exposes a high-level API for training. The general workflow is:

1. create a `ModelConfig`
2. initialize the `Api`
3. prepare forecast and observation tensors
4. provide optimizer, loss, metrics, and training parameters
5. call `train(...)`

The training API supports:

- model creation or loading from disk
- resuming training
- checkpointing and epoch tracking
- saving model config and normalization parameters
- training-history plotting after completion

### Example outline

```python
import tensorflow as tf

from a2e.io.config import ModelConfig
from a2e.io.api import Api
from a2e.loss import SCRPS
from a2e.metrics.keras import CRPSMetric, EntropyMetric

config = ModelConfig(
    model_type="A2E",
    similarity_metric="cosine_similarity",
    d_model=32,
    n_blocks=5,
    seq_len=16,
    lookback=160,
    foresight=1,
    time_to_target=2,
    d_vars=2,
    dropout=0.3,
)

api = Api(config=config)

model, history = api.train(
    forecasts=forecasts,
    observations=observations,
    save_path=save_path,
    epochs=100,
    batch_size=64,
    test_size=0.3,
    optimizer=tf.keras.optimizers.AdamW(),
    loss=SCRPS(),
)
```

### Missing values

Forecasts and observations may contain gaps, marked as NaN. A window counts as complete if the rows that determine its embedding have no missing value.

- **Training:** The pipelines use only samples with a complete query window and an observed target. Every sample carries an archive mask, and the cross-attention gives masked archive windows the weight 0.
- **Evaluation:** `a2e.io.evaluation_split` marks the usable queries and archive windows (`query_valid`, `archive_valid`). AnEn never selects incomplete analogs.

Without missing values, all masks are true and the results are unchanged.

## Evaluation

The framework supports evaluation with:

- **CRPS**
- **SCRPS**
- **RMSE**
- **Bias**
- **Rank histograms** for calibration analysis

These metrics allow assessment of both probabilistic forecast quality and deterministic point accuracy.

## Data

This repository uses [Weather data by Open-Meteo.com](https://open-meteo.com/).

### DWD stations with IFS HRES forecasts

`experiments/dwd_ifs/` trains and evaluates the models on a dataset of DWD station observations and ECMWF IFS HRES forecasts. The dataset file is written by the a2e-data project (`scripts/a2e_export.py`) and is read from `experiments/data/dwd_ifs/dwd_ifs_hres.npz` (git ignores this folder) or from the path in `A2E_DWD_IFS_FILE`.

- **Observations:** 10 m wind speed at 69 DWD stations, 10-minute mean `FF_10` at the full hour, 2017–2024. Missing values are NaN and are masked (see *Missing values*).
- **Forecasts:** IFS HRES from the Open-Meteo Historical Forecast API at the nearest grid point, 16 variables: wind speed and u/v components at 10 m and 100 m, gusts, 2 m temperature and dew point, mean sea level pressure, cloud cover (total, low, mid, high), precipitation and shortwave radiation.
- **Periods of the target times:** 2017–2018 only serve as archive (`lookback`, two years), training 2019–2022, validation 2023 (early stopping and checkpoint), test 2024 (evaluation only). Training uses only the data before the test period. In the evaluation, the archive of each test query holds all windows whose value is known at its issue time (rolling archive).

`StationData` (`experiments/dwd_ifs/data.py`) returns the inputs for a model config, so the scripts contain no data preparation:

```python
data = StationData()
for station in data.stations_from_argv():                                        # A2E: one model per station
    features, targets, validation_fraction = data.training_inputs(config, station)
    api.train(forecasts=features, observations=targets, test_size=validation_fraction, ...)

features, targets, validation_fraction = data.training_inputs(config, stations)   # CA2E: one model, all stations
```

Model configuration and training settings (batch size, learning rate, `sites_per_step`, XLA, ...) are set in `experiments/dwd_ifs/settings.py`. Every setting can be overridden on the command line; runs with `--tag` are written to `Trained_Models/<model type>/<tag>/` and leave the default models untouched.

```bash
bash experiments/dwd_ifs/run_training.sh                                   # all methods: training and evaluation
.venv/bin/python -m experiments.dwd_ifs.A2E_Train 00298 00342              # A2E for these stations
.venv/bin/python -m experiments.dwd_ifs.A2E_Train 00298 --batch-size 256 --learning-rate 2e-4 --tag b256
.venv/bin/python -m experiments.dwd_ifs.CA2E_Train                         # CA2E, all stations of the dataset
.venv/bin/python -m experiments.dwd_ifs.a2e_metrics                        # test period: A2E and the raw IFS wind speed
.venv/bin/python -m experiments.dwd_ifs.ca2e_metrics                       # test period: CA2E and the raw IFS wind speed
```

Training speed on the server:

```bash
.venv/bin/python -m experiments.dwd_ifs.throughput A2E --batch-size 64 128 256 512 1024
.venv/bin/python -m experiments.dwd_ifs.throughput CA2E --batch-size 256 1024 --sites-per-step 1 4
.venv/bin/python -m experiments.dwd_ifs.training_report A2E                # val_loss and time of all runs (incl. tags)
```

`throughput` measures seconds per training and validation step, the estimated epoch time and the peak GPU memory for every combination of the given settings (`experiments/dwd_ifs/speed/`). `training_report` compares finished runs by their best validation loss and training time.

Trained models are written to `experiments/dwd_ifs/Trained_Models/A2E/<station>/` and `experiments/dwd_ifs/Trained_Models/CA2E/`, the scores to `experiments/dwd_ifs/evaluation/metrics_evaluation.csv`. Stations with a finished training run are skipped, so the A2E training script can be run again after the dataset file has been extended by further stations. CA2E stores the station IDs of its location embeddings in `location_ids` of its config.

## Why this repository is useful

This repository is intended for researchers and practitioners interested in:

- postprocessing deterministic weather forecasts
- analog ensemble methods
- differentiable retrieval
- similarity learning in latent space

## Citation

If you use this repository in academic work, please cite the associated article:

**Phillip Schlicht, Ralf Schemm**  
_Attentive Analog Ensemble (A2E): End-To-End Learning of Analog Similarity by Optimizing Probabilistic Scoring Rules via Differentiable Retrieval_

> Not published so far.

- Add bibtex when published.
