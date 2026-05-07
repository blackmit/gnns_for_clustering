# Do Graph Neural Networks Learn Generalizable Algorithms for Clustering Graphs?
Experiments for clustering graphs with graph neural networks.

## Installation

```bash
# Clone the repository
git clone https://github.com/blackmit/gnns_for_clusters.git
cd gnns_for_clustering

# Install dependencies
pip install -r requirements.txt
```

## Training Scripts

### 1. `train_gnn.py` - Main Training Script


**Example Usage**:

The `train_gnn.py` takes a list of yaml config files as command line arguments. These yaml files are then combined to make the file config. For each of the experiments, there are scripts describing the test data, train data, and model. Additionally, any of the config options can also be specified as a keyword argument (e.g., `seed 1`).

```bash
python train_gnn.py configs/graphs/size_generalization/all_train.yaml configs/graphs/size_generalization/test.yaml configs/graphs/size_generalization/vnrgcn_8_layers.yaml seed 1
```
**Outputs**:
- Trained model saved to `models/` directory
- Weights & Biases logging (if configured)

### 2. `train_gnn_probes.py` - Probing Analysis

**Purpose**: Analyze pre-trained models by training linear probes on each layer to predict optimal clustering after each layer. 

**Example Usage**:

This requires that a model matching the config has already been trained. If so, the weights will be stored as `models/{network.name}`, where `network.name` is the name stored in the config file.

```bash
python train_gnn.py configs/graphs/size_generalization/all_train.yaml configs/graphs/size_generalization/test.yaml configs/graphs/size_generalization/vnrgcn_8_layers.yaml 
```
