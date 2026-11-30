<div align="center">

# Rectifying Latent Dynamics inside Looped Transformers

Jizhihui Liu<sup>1,2</sup>, Mingyue Guo<sup>1†</sup>, Jinpeng Wang<sup>2†</sup>, Lu Wang<sup>3</sup>, Yaowei Wang<sup>1,2</sup>

<sup>1</sup>PengCheng Laboratory · <sup>2</sup>Harbin Institute of Technology, Shenzhen · <sup>3</sup>University of Chinese Academy of Sciences

<sub>† Corresponding authors.</sub>

[![Arxiv Link](https://img.shields.io/badge/arXiv-2611.37814-red?style=for-the-badge)](https://arxiv.org/abs/2611.37814)
[![Huggingface](https://img.shields.io/badge/HuggingFace-Models-yellow?style=for-the-badge)](https://huggingface.co/collections/Danielement321/rld)

</div>

## News

- **2026-11-30** Release paper, evaluation code, and model weights for Ouro-1.4B/2.6B.

### TODO

- [ ] Release model weights for LoopVL-1B.
- [ ] Release training code.

## Overview

Looped transformers iteratively refine token representations in the hidden space, providing a promising way for latent reasoning. However, the test-time scaling of looped transformers is limited by the overthinking issue: the performance first peaks and then drops with the growth of loop iterations. We analyse the latent dynamics and identify two potential causes for this phenomenon: 1) an excessively large update in the first loop directly leads tokens into the wrong space; 2) the persistent and stochastic late-stage drift pushes the tokens from right to wrong. To address these issues, we propose Rectifying Latent Dynamics (RLD), an explicit regulation approach comprising three components: **1) Recurrent Depth Modulator** to inject recurrence depth signal and dynamically control the update magnitude according to token difficulty and loop iteration; **2) Latent Residual Rectifier** to capture evolving update directions and rectify distorted traces, making the trace smoother and more coherent; **3) Update Clipping** to constrain and slow down excessive latent updates and underscore step-by-step reasoning potential. With fewer than 5M trainable parameters, RLD is easy to deploy and generalizes well to multiple tasks and unseen recurrence depths. We evaluate RLD on both language and vision-language models across 18 benchmarks. Specifically, the vanilla LoopVL model suffers an 80.7\% performance degradation on ChartQA when the inference depth is $2\times$ the default depth, while RLD preserves 95.2\% of the vanilla model score at default depth. For looped language models, standard SFT faces a 77.2\% drop on GSM8k when the depth exceeds the training depth, while RLD only loses 0.8\% of the highest score under this setting.

![RDM](assets/RDM.png)

## Results

![](assets/loopvl.png)
![](assets/ouro.png)

## Setup

Please install anaconda or miniconda to create environments at first.

```bash
conda create -n rld python=3.10 -y
conda activate rld
pip install -r requirements.txt
```

## Inference and Evaluation

### Inference

There is a minimal demo in `demo.py`. Try the vanilla model and RLD model by

```bash
python demo.py --model models/Ouro-1.4B --num-steps 8               ### Question: What is 9 + 3 × 6? Answer:\n 33
python demo.py --model Danielement321/RLD-Ouro-1.4B --num-steps 8   ### Question: What is 9 + 3 × 6? Answer:\n 27
```

### Evaluation

We use [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness) to conduct evaluations for Ouro. The `models` dir contains code for the vanilla Ouro, we add `get_mask_sizes` method in line 198-203 to support batch-size > 1 evaluation in lm-eval, all the other code and settings are identical to the official models ([ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B), [ByteDance/Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B)). Before starting evaluations on the vanilla model, please download the model weights for these two models by

```bash
hf download ByteDance/Ouro-1.4B model.safetensors --local-dir models/Ouro-1.4B
hf download ByteDance/Ouro-2.6B model.safetensors --local-dir models/Ouro-2.6B
```

Then start evaluation for vanilla Ouro-1.4B/2.6B and RLD-Ouro-1.4B/2.6B the following command. The scripts will use all the `CUDA_VISIBLE_DEVICES` and choose backend engine automatically.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash evaluate_ouro.sh
```

This will automatically download the trained RLD model. If you want to download it manually, below are the model links.

|Vanilla Model|RLD Model|
|:---:|:---:|
|[ByteDance/Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B)|[Danielement321/RLD-Ouro-1.4B](https://huggingface.co/Danielement321/RLD-Ouro-1.4B)|
|[ByteDance/Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B)|[Danielement321/RLD-Ouro-2.6B](https://huggingface.co/Danielement321/RLD-Ouro-2.6B)|

## Acknowledgements

The evaluation is supported by [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) and [LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval). Thanks for their great work for providing convenient and rigorous evaluation toolkit!
