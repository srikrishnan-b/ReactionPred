# RxnPred


**A generative framework for enzymatic reaction prediction.**

RxnPred predicts reaction SMILES directly from protein sequence and structure, 
rather than assigning an EC number or retrieving a reaction from a fixed catalogue. It is an
encoder–decoder model built on pretrained protein language-model representations with an
autoregressive SMILES decoder.


![Model overview](figures/RxnPred-overview.png)
*Figure 1. `RxnPred architecture`*

---

## Installation

**Requirements:** Linux (tested on Ubuntu 22.04), Python 3.10, CUDA `13.0`, ≥`16` GB GPU memory.

Clone this repository. 
```bash

conda create -n rxnpred python=3.10
conda activate rxnpred
cd ReactionPred
pip install requirements.txt

```

PyTorch installation can be done according to your Operating System and CUDA version, referring [this](https://pytorch.org/get-started/locally/). 

---
## Data
The training data and the model checkpoint can be downloaded from [here](https://drive.google.com/drive/folders/1vna1lEsy3JMQMeaXtwI7YBhKYaed1fsa?usp=sharing). 

Before training and inference, ESM-2 and ESM-IF1 embeddings of all the proteins need to be extracted and stored on the disk. Convert the csv files to fasta files with Entry and Sequence. To get ESM-IF1 embeddings, please download the structures of the proteins in the dataset.

```bash
git clone https://github.com/facebookresearch/esm.git
mkdir embeddings/esm
python esm/scripts/extract.py esm2_t12_35M_UR50D <fasta-file-path> embeddings/esm --include per_tok --truncation_seq_length 510

```

```bash
mkdir embeddings/esmif
python src/esmif_embeddings.py --csv <csv-file-path> --pdb_dir <pdb-dir> --out_dir <embeddings/esmif>

```

## Training
The hyperparameters, file-paths for training/inference data can be set in ```src/config.py``` file. Training runs are logged in ```wandb```. You need to login to your account the first time it is running. 

```bash
cd src
python train.py --run_name <run-name> 
```
---

## Inference

Inference can be done with or without evaluation. 

```bash
#greedy
cd src
python infer.py --model_path <model-path> --input_path <input-csv-path> --output_path <output-csv-path> --dataset_name <dataset-name> --model_name <model-name>

#beam-search
python infer.py --model_path <model-path> --input_path <input-csv-path> --output_path <output-csv-path> --dataset_name <dataset-name> --model_name <model-name> --num-beams 10

```

- To do evaluation, the input csv file should have a column with the ground truth SMILES.

```bash
python infer.py --model_path <model-path> --input_path <input-csv-path> --output_path <output-csv-path> --dataset_name <dataset-name> --model_name <model-name> --evals
```


---

