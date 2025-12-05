# RL Training - Tool-Aware Policy Optimization (TAPO)

This directory contains the implementation of **Tool-Aware Policy Optimization (TAPO)**, the reinforcement learning framework for CodeV.

## Hardware Requirements

**Recommended Configuration:**
- **GPUs**: 8x NVIDIA H200 (or equivalent)
- **Training Time**: ~24 hours for 200 steps on 8x H200
- **RAM**: 512GB+ system memory recommended

**Note:** Training with fewer GPUs is possible but will require longer training time and potentially reduced batch sizes.

## Installation

### Prerequisites
- Docker/Singularity with GPU support
- Recommended container: `docker://verlai/verl:app-verl0.4-vllm0.8.5-mcore0.12.1`

### Setup

```bash
# 1. Install verl package
cd rl
pip install -e . --no-deps

# 2. Install required dependencies for CodeV agent
pip install -r requirements_codev.txt

# 3. Login to Weights & Biases (for training monitoring)
wandb login
```

## Training

Training CodeV requires three main steps: data preparation, LLM judge setup, and running the training script.

### Step 1: Data Preparation

Download and prepare the training data:

```bash
# Download training data from HuggingFace
hf download RenlyH/CodeV-RL-Data --local-dir data/

# Extract images from parquet file
python scripts/extract_images_from_parquet.py \
    --parquet_path data/codev_rl_data.parquet \
    --image_save_path data/images
```

This creates:
- `data/codev_rl_data_with_image_paths.parquet` - Training data with updated image path at `data/images`
- `data/images/` - Extracted image files for agent to use

### Step 2: Setup LLM-as-a-Judge as reward model

On a **separate node** with GPU, start the reward model server:

```bash
# On reward model node
vllm serve Qwen/Qwen2.5-VL-32B-Instruct --port 8000
```

This provides an OpenAI-compatible API endpoint for the judge model.

**Important:** Ensure the reward model node is accessible from your training node by using `curl http://ip:port/v1/models`.

### Step 3: Configure Reward Model Endpoint

Set the environment variable pointing to your judge model:

```bash
# Replace with your actual reward model node IP
export LLM_AS_A_JUDGE_BASE="http://REWARD_NODE_IP:8000/v1"
```

**Note:** The IP address must be accessible from your training Docker container.

### Step 4: Start Training

```bash
cd rl/examples/agent
bash codev.sh
```

## Dependencies

### Pre-installed in Docker Container
- PyTorch, transformers, datasets, peft
- Ray (distributed training)
- accelerate, wandb
- vllm (for rollout generation)
- All GPU packages (CUDA libraries)

### Installed via requirements_codev.txt
- gymnasium, playwright, math_verify
- scikit-learn, scikit-image, seaborn, scipy
- huggingface_hub[cli]
