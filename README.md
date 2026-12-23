# Combining Knowledge and Deep Learning for Machinery Fault Diagnosis

This repository contains the experiments for Maximilian-Peter Radtke’s doctoral dissertation *Combining Knowledge and Deep Learning for Machinery Fault Diagnosis*

The dissertation investigates how knowledge about a machine can help deep learning models classify known faults and detect novel ones.

## Experiments by dissertation chapter

| Chapter | Knowledge integration method | Experiment script |
| --- | --- | --- |
| 4 · Condition Space Knowledge Integration | **K(Y)** encodes relationships between fault classes in a knowledge graph. The experiments use these relationships in supervised contrastive pretraining and evaluate classification and novel fault detection. | [experiments_output_space.py](experiments_output_space.py) |
| 5 · Decision Function Knowledge Integration | **K(f)** expresses how bearing fault scores relate to diagnoses through first-order logic axioms. Logic Tensor Networks (LTNs) let the model learn from axiom satisfaction alongside class labels. | [experiments_model_function.py](experiments_model_function.py) |
| 6 · Input Space Knowledge Integration | **K(X)** represents sensor data as graphs structured by phases. The experiments compare graph neural networks (GNNs) with convolutional neural networks (CNNs). | [experiments_input_space.py](experiments_input_space.py) |
| 7 · A Combined Knowledge Integration Framework for Fault Diagnosis | The framework combines input graphs and fault hierarchies. The CWRU experiments also incorporate bearing score axioms to evaluate all three methods together. | [experiments_combined_approach.py](experiments_combined_approach.py) |

## Run experiments

Run all commands from the repository root so the scripts can find the YAML files and knowledge graphs.

### 1. Install dependencies

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Training uses CUDA when available and falls back to CPU. On systems with multiple GPUs, set `cuda_device` in [configs/config.yaml](configs/config.yaml).

### 2. Download data

Hydraulic rock drill: https://www.kaggle.com/datasets/erikjakobsson/fault-classification-in-rock-drills

CWRU bearing: https://engineering.case.edu/bearingdatacenter

Spacecraft propulsion: https://phmap.jp/program-data/

Update the paths in the config and experiment files to match, where you save the data.

### 3. Train and inspect the results

```bash
python main.py
```

The default configuration illustrates the combined framework from Chapter 7. It trains a graph neural network for one embedding epoch with knowledge graph and bearing score losses, then one classification epoch with cross-entropy. This short run is useful for checking the setup.

Look under `experiments/CWRU/test/<run>/` for the following files.

| File | Contents |
| --- | --- |
| `metrics.yaml` | Classification and OOD detection metrics |
| `config.yaml` | Run settings and model summary |
| `model.pt` | PyTorch model saved by the single-run entry point |
| `embedding.png` | Optional t-SNE plot when `viz_embedding` is enabled |

The general output path is `experiments/<dataset>/<experiment_name>/<run>/`.

## Configure another run

In [configs/config.yaml](configs/config.yaml), set `dataset` to an identifier below and edit the matching section under `data`. Check the linked loader for the expected raw file layout.

| Dataset identifier | Sensor data | Loader |
| --- | --- | --- |
| `CWRU` | Bearing vibration, drive and fan ends | [cwru.py](data/cwru.py) |
| `MFPT` | Bearing vibration | [mfpt.py](data/mfpt.py) |
| `PHM22Rockdrill` | Rock drill measurements | [phm22_rockdrill.py](data/phm22_rockdrill.py) |
| `PHMAP23Spacecraftpropulsion` | Spacecraft propulsion measurements | [phmap23_spacecraftpropulsion.py](data/phmap23_spacecraftpropulsion.py) |

- Use `train_settings` to select operating conditions for training and `load.ood_faults` to hold out fault classes for OOD evaluation.
- Choose the architecture with `model.type`. Configure training stages under `loss.embedding` and `loss.clf`.
- Adapt the default losses when switching datasets. Bearing score axioms apply only to CWRU and MFPT. MFPT has no bundled knowledge graph, so remove or replace the default graph loss for that dataset.
- Set `data.force_reload` to `True` after changing the knowledge graph. Set it to `False` to reuse compatible cached data.

## Run the chapter experiments

The chapter scripts generate multiple runs across seeds and experimental settings. They read [config_experiments.yaml](configs/config_experiments.yaml) separately from the single-run configuration. Set the dataset paths there for Chapters 4, 6, and 7. The scripts select loss configurations from [config_loss_options.yaml](configs/config_loss_options.yaml).

**Chapter 5 has separate dataset settings.** Edit the CWRU paths directly in [experiments_model_function.py](experiments_model_function.py). For MFPT, the script’s dataset block lacks the `path_to_dataset` key required by `main.py`. Add it with your local MFPT directory before running that experiment.

### CWRU examples

Run one command at a time. Chapters 4, 6, and 7 use reduced sweeps here. Remove `--test` for the full experiment grids. Chapter 5 has no reduced mode, so its example launches a full sweep.

```bash
# Chapter 4 — condition space
python experiments_output_space.py --dataset CWRU --exp_name ch4_condition --test

# Chapter 5 — decision function
python experiments_model_function.py --dataset CWRU --exp_name ch5_decision

# Chapter 6 — input space
python experiments_input_space.py --dataset CWRU --exp_name ch6_input --test

# Chapter 7 — combined framework
python experiments_combined_approach.py --dataset CWRU --exp_name ch7_combined --test
```

For Chapter 5, use `--setting_transfer` to vary the combinations of CWRU operating settings used for training or `--data_frac` to vary the training fraction from 10% to 90% in steps of 20 percentage points.

Use `--save_models` to retain checkpoints and `--help` to inspect each script’s options. To compare a run with a dissertation result, check the dataset, operating settings, held-out faults, loss configuration, and seeds against the evaluation section of the corresponding chapter.
