# ML Downscaling Emulator

A machine learning emulator of a dynamical downscaling regional climate model based on a diffusion model.

This is the code for the paper [Addison et al. (2026) "Machine Learning Emulation of Precipitation From km-Scale UK Regional Climate Simulations Using a Diffusion Model"](https://doi.org/10.1029/2025MS005140).

Diffusion model implementation forked from PyTorch implementation for the paper [Score-Based Generative Modeling through Stochastic Differential Equations](https://openreview.net/forum?id=PxTIG12RRHS) by [Yang Song](https://yang-song.github.io), [Jascha Sohl-Dickstein](http://www.sohldickstein.com/), [Diederik P. Kingma](http://dpkingma.com/), [Abhishek Kumar](http://users.umiacs.umd.edu/~abhishek/), [Stefano Ermon](https://cs.stanford.edu/~ermon/), and [Ben Poole](https://cs.stanford.edu/~poole/).

## Dependencies

Assumes you have [pixi](https://pixi.sh) installed for managing dependencies.

1. Clone repo and cd into it
2. \[Optional\] Install U-Net code: `git clone --depth 1 https://github.com/henryaddison/Pytorch-UNet.git src/ml_downscaling_emulator/unet` - this is only necessary if you wish to use the deterministic comparison emulators (for now in this branch U-Net has been disabled even if installed).
3. Configure application behaviour with environment variables. See `.env.example` for variables that can be set.

Any datasets are assumed to be found in `${DATA_PATH}/datasets/{dataset_name}/`. In particular, the config key config.data.dataset_name is the name of the dataset to use to train the emulator.

### Updating dependencies

To add new packages or update their version, can update the dependencies in pixi.toml then run
```sh
pixi install
```
or add them using:
```sh
pixi add NEW_DEP
```
then commit any changes to pixi.toml and pixi.lock

## Developing an emulator on a dataset like those from CORDEX ML Bench

1. Download data
2. Change directory layout, including renaming GCM name folders to remove hyphens (see bin/reorg-cordex-ml-data)
Expected directory layout to be: `$DATA_PATH/datasets/$dataset_name/$split/{predictors,train}` where $DATA_PATH is an environment variable, which can be set in .env file, $dataset_name is name of dataset to be used in emulator config files (suggested convention is $domain-$experiment-$gcm-$framework, where $gcm is name of gcm with dashes removed). Alternatively, adapt cordex_ml_data.py.
3. Create an emulator configuration file. In particular, the following keys will need to be considered for a new dataset: data.dataset_name, data.target_variables, data.static_variables, data.input_transform_key, data.target_transform_key, data.target_transform_overrides. See src/ml_downscaling_emulator/configs/subvpsde/cordex_ml_mv_hist_fut_alps_cncsnpp_continuous.py and the configs it inherits from as an example.
CAVEAT: non-static predictor variables are hardcoded in src/ml_downscaling_emulator/cordex_ml_data.py
4. Run training script with config file (with any commandline overrides). [See below for more detail](#training).
CAVEAT: the train and val subsets used in training are a splitting of the data in train directory is computed at runtime. The years to use for validation are hardcoded in cordex_ml_data.py.
5. Generate samples from checkpoints using a given dataset of examples. [See below for more detail](#sampling)
6. May need to re-format the samples netCDF files to match the expectations of evaluation code.

## Diffusion Model Usage

### Data

Datasets for use with the emulator can be created using [[https://github.com/henryaddison/mlde-data]].
This repo contains further information about dataset specification.
The datasets used in the paper can be found on [Zenodo](https://doi.org/10.5281/zenodo.11504859).

**NB** the interface commonly takes just the name of a dataset name. It is expected to be found at `${DATA_PATH}/datasets/{dataset_name}/` (where DATA_PATH is a configurable environment variable).

### Smoke test

```sh
pixi run tests/smoke-test
```

Uses a simpler network to test the full training and sampling regime.
Recommended to run with a sample of the dataset.

### Training

Train emulators through `bin/main.py`, e.g. to train the emulator used in the paper use

```sh
pixi run python bin/main.py --config src/ml_downscaling_emulator/configs/subvpsde/cordex_ml_mv_hist_fut_alps_cncsnpp_continuous.py --workdir path/to/emulators/my-emulator-name --mode train
```

```sh
main.py:
  --mode: <train>: Running mode: train
  --workdir: Working directory for storing data related to emulator such as NN snapshots, tranforms or samples
  --config: Training configuration.
    (default: 'None')
```

* `mode` is "train". When set to "train", it starts the training of a new emulator, or resumes the training of an old emulator if its meta-checkpoints (for resuming running after pre-emption in a cloud environment) exist in `workdir/checkpoints-meta`.

* `workdir` is the path that stores all artifacts of one emulator, like checkpoints, transforms and samples.

* `config` is the path to the config file. Config files for emulators are provided in `src/configs/`. They are formatted according to [`ml_collections`](https://github.com/google/ml_collections) and heavily based on ncsnpp config files.

  **Naming conventions of config files**: the path of a config file is a combination of the following dimensions:
  * SDE: `subvpsde`
  * data source: `cordex_ml`
  * variable: `mv` (for multivariate)
  * dataset: `hist_fut_alps` (for ALPS domain in the experiment combining historic and future data)
  * backbone neural network model: `cncsnpp`
  * `continuous`: train the diffusion model with continuously sampled time steps.

Functionalities can be configured through config files, or more conveniently, through the command-line support of the `ml_collections` package.


### Sampling

Once have trained an emulator create samples from it with `bin/predict.py`, e.g.

```sh
pixi run python bin/predict.py --checkpoint epoch_20 --dataset ALPS_domain-Emulator_hist_future-CNRMCM5-perfect --split test  --ensemble-member 01 --input-transform-dataset ALPS_domain-Emulator_hist_future-CNRMCM5-perfect --input-transform-key stan --num-samples 1 path/to/emulators/my-emulator-name
```

This example command will:
* use the checkpoint of the neural network in `path/to/emulators/my-emulator-name/checkpoints/{checkpoint}.pth` and emulator config from training `path/to/emulators/my-emulator-name/config.yml`.
* store samples generated in `path/to/emulators/my-emulator-name/samples/{dataset}/{input_transform_data}-{input_transform_key}/{split}/{ensemble_member}/`. Sample files are named like `predictions-{uuid}.nc`.
* generate samples conditioned on examples from ensemble member `01` in the `test` subset of the `ALPS_domain-Emulator_hist_future-CNRMCM5-perfect` dataset.
* transform the inputs based on the `ALPS_domain-Emulator_hist_future-CNRMCM5-perfect` dataset using the `stan` approach.
* generate 1 set of samples.
