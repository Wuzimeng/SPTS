<a name="platform-selection"></a>

**Choose your platform:** [openPangu (Ascend Platform)](#openpangu-ascend) | [LLaMA/Qwen (NVIDIA GPUs)](#llama-qwen-nvidia)

<div align="center">
  <h1>Probe and Skip: Self-Predictive Token Skipping for Efficient Long-Context LLM Inference</h1>
  Zimeng Wu<sup>1,2,*</sup>, Donghao Wang<sup>1,2,*</sup>, Chaozhe Jin<sup>1,2</sup>, Jiaxin Chen<sup>1,2,†</sup>, Yunhong Wang<sup>1,2</sup>

  <sup>1</sup> School of Computer Science and Engineering, Beihang University <br>
  <sup>2</sup>State Key Laboratory of Virtual Reality Technology and Systems, Beihang University

  📝 Paper: https://arxiv.org/abs/2601.13155
</div>

## Introduction
We propose **SPTS** (Self-Predictive Token Skipping), a training-free framework for efficient long-context LLM inference. Specifically, motivated by the thought of *probing the influence of targeted skipping layers*, we design two component-specific strategies for selective token skipping: Partial Attention Probing (PAP) for multi-head attention, which selects informative tokens by performing partial forward attention computation, and Low-rank Transformation Probing (LTP) for feed forward network, which constructs a low-rank proxy network to predict token transformations. Furthermore, a Multi-Stage Delayed Pruning (MSDP) strategy reallocates the skipping budget and progressively prunes redundant tokens across layers.
Extensive experiments demonstrate the effectiveness of our method, achieving up to 2.46× and 2.29× speedups for prefilling and end-to-end generation, respectively, while maintaining state-of-the-art model performance.

![Overview of SPTS](asset/spts.png)

## TODO List

- ✅ Open-source the implementation on openPangu (Ascend platform).
- ✅ Open-source the implementation on LLaMA/Qwen (NVIDIA GPUs).

<a name="openpangu-ascend"></a>

## Codebase Overview

- `SPTS/`
  - `scripts/run_SPTS_pangu.sh`: Run SPTS (our method) and perform evaluation.
  - `scripts/run_fullmodel_pangu.sh`: Run the full model baseline and perform evaluation.
  - `scripts/prepare_lowrank_ffn_pangu.sh`: Generate the intermediate-dimension index file (`intermid_file`) for low-rank FFN.
  - `pred.py`: Inference entry.
  - `eval.py`: Evaluate the generated outputs on LongBench (`--report_detail` supports detailed summarization on all subsets).
  - `modeling_openpangu_dense.py` / `configuration_openpangu_dense.py`: Modified files for openPangu to support our method.
  - `environment_npu.yml`: Environment specification for openPangu on Ascend.
  - `data/`: Cached intermediate files (*e.g.* `reduced_interdim_1024.json`).
- `LongBench/`: Directory for LongBench data (*manual download recommended*).
- `openPangu-Embedded-1B-V1.1/`: Directory for openPangu weights&tokenizer (*manual download recommended*).


## Setup and Usage for openPangu (Ascend Platform)

### Requirements and Installation

The environment is specified in [environment_npu.yml](environment_npu.yml). Its main dependencies are:

- python==3.11
- torch==2.5.1
- transformers==4.53.2

To get started quickly, you can use the following script.
```bash
git clone https://github.com/Wuzimeng/SPTS.git
cd SPTS
conda env create -f environment_npu.yml
conda activate pangu
```

### Model and Dataset Preparation

For a quick start, we recommend manually downloading the original [openPangu-Embedded-1B-V1.1](https://ai.gitcode.com/ascend-tribe/openPangu-Embedded-1B-V1.1) weights and [LongBench](https://huggingface.co/datasets/zai-org/LongBench) dataset, and placing them according to the following directory structure:

```text
root_dir/
 |-- SPTS/
 |-- openPangu-Embedded-1B-V1.1/
 |-- LongBench/
```

By default, `SPTS/config/model2path.json` maps `openPangu-Embedded-1B-V1.1` to `../openPangu-Embedded-1B-V1.1` relative to the `SPTS/` directory. Alternatively, if you use a custom storage path, you may need to modify it. 

By default, LongBench uses the dataset from `../LongBench` relative to the `SPTS/` directory. If you prefer a custom path, you can specify it by setting the following environment variable:

```bash
export LONGBENCH_PATH=/abs/path/to/LongBench
```

### Quick Start with Full Model (No Acceleration)

For a quick start to evaluate the full model performace on LongBench, run:
```bash
bash scripts/run_fullmodel_pangu.sh
```

### Quick Start with SPTS (Our Method)

For a quick start to evaluate the model performace with SPTS on LongBench, run:
```bash
bash scripts/run_SPTS_pangu.sh
```

Outputs are stored in the following directory:
- Logs: `SPTS/logs/pred_SPTS/<timestamp>/`
- Predictions: `SPTS/pred/<MODEL>/<dataset>.jsonl`
- Scores: `SPTS/pred/<MODEL>/result.json`
- Time/FLOPs: `SPTS/pred/<MODEL>/time.json`

### More Details
We have released the pre-extracted intermediate-dimension files for openPangu to facilitate the construction of the low-rank proxy network. To regenerate these files, you can run:
```bash
bash scripts/prepare_lowrank_ffn_pangu.sh
```

By default, it will sequentially:

- Run `calibrate_saliency_openpangu_dense.py` and save the calibrated saliency values to `SPTS/data/<MODEL>/<dataset>_layer_ActMultUp_sum.pt`
- Run `prune_intermediate_dim.py --rank 1024` and to retain the most import `1024` channels per layer and save the realtive indices to `SPTS/data/<MODEL>/reduced_interdim_1024.json`

This enables utilizing the low-rank proxy network for token skipping in FFN as:

```bash
  --low_rank --rank 128 \
  --intermid_file data/openPangu-Embedded-1B-V1.1/reduced_interdim_1024.json
```

[Back to platform selection](#platform-selection)

<a name="llama-qwen-nvidia"></a>

## Codebase Overview for LLaMA/Qwen (NVIDIA GPUs)

- `SPTS/`
  - `scripts/run_SPTS_llama.sh` / `scripts/run_SPTS_qwen2.sh`: Run SPTS (our method) and perform evaluation.
  - `scripts/run_fullmodel_llama.sh` / `scripts/run_fullmodel_qwen2.sh`: Run the full model baseline and perform evaluation.
  - `scripts/prepare_lowrank_ffn_llama.sh` / `scripts/prepare_lowrank_ffn_qwen2.sh`: Generate the intermediate-dimension index file (`intermid_file`) for low-rank FFN.
  - `pred.py`: Inference entry.
  - `eval.py`: Evaluate the generated outputs on LongBench (`--report_detail` supports detailed summarization on all subsets).
  - `modeling_llama.py` / `configuration_llama.py`: Modified files for LLaMA to support our method.
  - `modeling_qwen2.py` / `configuration_qwen2.py`: Modified files for Qwen to support our method.
  - `environment_cuda.yml`: Environment specification shared by LLaMA and Qwen on NVIDIA GPUs.
  - `data/`: Cached intermediate files (*e.g.* `reduced_interdim_512.json`).
- `LongBench/`: Directory for LongBench data (*manual download recommended*).
- `Llama-3.1-8B-Instruct/`: Directory for LLaMA weights&tokenizer (*manual download recommended*).
- `Qwen2.5-7B-Instruct/`: Directory for Qwen weights&tokenizer (*manual download recommended*).

## Setup and Usage for LLaMA/Qwen (NVIDIA GPUs)

### Requirements and Installation

LLaMA and Qwen share the environment specified in [environment_cuda.yml](environment_cuda.yml). Its main dependencies are:

- python==3.10.19
- torch==2.9.0+cu128
- transformers==4.46.3

To get started quickly, you can use the following script. The PyTorch CUDA 12.8 wheels are installed from the official [PyTorch wheel index](https://download.pytorch.org/whl/cu128).

```bash
git clone https://github.com/Wuzimeng/SPTS.git
cd SPTS
export PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu128
conda env create -f environment_cuda.yml
conda activate spts
```

### Model and Dataset Preparation

For a quick start, we recommend manually downloading the original [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) or [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) weights and [LongBench](https://huggingface.co/datasets/zai-org/LongBench) dataset, and placing them according to the following directory structure:

```text
root_dir/
 |-- SPTS/
 |-- Llama-3.1-8B-Instruct/
 |-- Qwen2.5-7B-Instruct/
 |-- LongBench/
```

For the directory structure above, set the corresponding entries in `SPTS/config/model2path.json` as follows. Alternatively, if you use a custom storage path, you may need to modify it.

```json
{
    "Llama-3.1-8B-Instruct": "../Llama-3.1-8B-Instruct",
    "Qwen2.5-7B-Instruct": "../Qwen2.5-7B-Instruct"
}
```

By default, LongBench uses the dataset from `../LongBench` relative to the `SPTS/` directory. This directory should contain `LongBench.py` and `data.zip`. If you prefer a custom path, you can specify it by setting the following environment variable:

```bash
export LONGBENCH_PATH=/abs/path/to/LongBench
```

Run the following scripts from the `SPTS/` directory. Set `CUDA_VISIBLE_DEVICES` inside each script to the GPU you want to use, and use the same GPU for the full model and SPTS evaluations.

### Quick Start with Full Model (No Acceleration)

For a quick start to evaluate the full model performace on LongBench, run:

**LLaMA:**

```bash
bash scripts/run_fullmodel_llama.sh
```

**Qwen:**

```bash
bash scripts/run_fullmodel_qwen2.sh
```

### Quick Start with SPTS (Our Method)

For a quick start to evaluate the model performace with SPTS on LongBench, run:

**LLaMA:**

```bash
bash scripts/run_SPTS_llama.sh
```

**Qwen:**

```bash
bash scripts/run_SPTS_qwen2.sh
```

Outputs are stored in the following directory:

- Logs: `SPTS/logs/pred_SPTS/<timestamp>/`
- Predictions: `SPTS/pred/<MODEL>/<dataset>.jsonl`
- Scores: `SPTS/pred/<MODEL>/result.json`
- Time/FLOPs: `SPTS/pred/<MODEL>/time.json`

The `flops` field is currently a placeholder for LLaMA/Qwen.

<a name="nvidia-lowrank-ffn"></a>

### More Details

The pre-extracted intermediate-dimension files for LLaMA and Qwen are provided in `data/` to facilitate the construction of the low-rank proxy network. To regenerate these files, you can run:

**LLaMA:**

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/prepare_lowrank_ffn_llama.sh
```

**Qwen:**

```bash
bash scripts/prepare_lowrank_ffn_qwen2.sh
```

By default, it will sequentially:

- Run `calibrate_saliency_llama_qwen.py` and save the calibrated saliency values to `SPTS/data/<MODEL>/<dataset>_layer_ActMultUp_sum.pt`
- Run `prune_intermediate_dim.py --rank 512` for LLaMA or `--rank 1024` for Qwen to retain `512` or `1024` channels per layer and save the relative indices to `SPTS/data/<MODEL>/reduced_interdim_512.json` or `SPTS/data/<MODEL>/reduced_interdim_1024.json`, respectively.

This enables utilizing the low-rank proxy network for token skipping in FFN as:

**LLaMA:**

```bash
  --low_rank --rank 192 \
  --intermid_file data/Llama-3.1-8B-Instruct/reduced_interdim_512.json
```

**Qwen:**

```bash
  --low_rank --rank 256 \
  --intermid_file data/Qwen2.5-7B-Instruct/reduced_interdim_1024.json
```

[Back to platform selection](#platform-selection)

<a name="explanation-on-configs"></a>

## Explanation on Configs

- Token pruning
  - `--static_prune_layers ...`
  - `--static_lengths ...`
- Partial Attention Probing (PAP) for MHA token skipping
  - `--mha_layers ...`
  - `--skipmha_retain_length ...`
- Low-rank Transformation Probing (LTP) for FFN token skipping
  - `--ffn_layers ...`
  - `--skipffn_retain_length ...`
  - Use low-rank FFN for token selection
    - `--low_rank --rank <r>`
    - `--intermid_file <path.json>`
  - Use attention conditioned token selection criterion
    - `--use_attn --attn_layers ...`

## Citation

If you find this repository helpful, please consider citing with this BibTeX:

```
@misc{wu2026probeskipselfpredictivetoken,
  title={Probe and Skip: Self-Predictive Token Skipping for Efficient Long-Context LLM Inference}, 
  author={Zimeng Wu and Donghao Wang and Chaozhe Jin and Jiaxin Chen and Yunhong Wang},
  year={2026},
  eprint={2601.13155},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2601.13155}, 
}
```

## Acknowledgements
The project is built upon the following projects. We sincerely thank the original authors for their outstanding contributions!

- [LongBench](https://github.com/THUDM/LongBench) for the benchmark and evaluation protocol.
- [openPangu](https://ai.gitcode.com/ascend-tribe/openPangu-Embedded-1B-V1.1) for the released model weights, tokenizer and technical report.
- [LLaMA](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) for the released model weights, tokenizer and technical report.
- [Qwen](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) for the released model weights, tokenizer and technical report.
- PyTorch and Transformers for the foundational frameworks.
