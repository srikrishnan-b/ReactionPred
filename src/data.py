import torch
import os
import numpy as np
import re
import random
from torch.utils.data import Dataset
from collections import OrderedDict
from config import SPECIAL_TOKENS, DATA_CONFIG

EC_LEN = 3
EC_PAD_LABEL = -100
EC_PAD_TOKEN_ID = 0  # from ec vocab

PAD_TOKEN_ID = SPECIAL_TOKENS["<PAD>"]
START_TOKEN_ID = SPECIAL_TOKENS["<START>"]
END_TOKEN_ID = SPECIAL_TOKENS["<END>"]
ESM_PAD_TOKEN_ID = 1  # ESM2 uses 1 as padding token
MAX_SEQ_LENGTH = DATA_CONFIG["seq_len"]


def set_seed(seed=42, deterministic=True):
    """Set random seeds for reproducibility on CPU and CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(worker_id):
    """Set random seed for dataloader workers."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class ReactionDataset(Dataset):
    def __init__(
        self,
        data,
        vocab,
        ec_vocab,
        ec_pos_vocab,
        max_reaction_length=512,
        load_embeddings_path=None,
        struct_embeddings_path=None,
        max_cache=5000,
        esm_layer=12,
        seq_col="Sequence",
        smiles_col="sorted_smiles",
        ec_col="EC 3digits",
        use_struct=True,
    ):

        self.data = data
        self.vocab = vocab
        self.ec_vocab = ec_vocab  # global EC vocab
        self.ec_pos_vocab = ec_pos_vocab  # position wise labels for output heads
        self.load_embeddings_path = load_embeddings_path
        self.struct_embeddings_path = struct_embeddings_path
        self.max_reaction_length = max_reaction_length
        self.smiles_pad_token_id = PAD_TOKEN_ID
        self.protein_cache = OrderedDict()
        self.protein_structure_cache = OrderedDict()
        self._reaction_cache = {}
        self.max_cache = max_cache
        self.esm_layer = esm_layer
        self.seq_col = seq_col
        self.smiles_col = smiles_col
        self.ec_col = ec_col
        self._split_pattern = re.compile(r"(>>|\.)")  # tokenize smiles by metabolites
        self.smiles_col = smiles_col
        self.seq_col = seq_col
        self.use_struct = use_struct
        self.get_tokens = {k: v for k, v in self.vocab.items()}
        self.get_ec_tokens = {k: v for k, v in self.ec_vocab.items()}
        self.data_records = data.to_dict("records")

    def load_embeddings(self, seq_id):
        if seq_id in self.protein_cache:
            return self.protein_cache[seq_id]

        path = os.path.join(self.load_embeddings_path, f"{seq_id}.pt")
        data = torch.load(path, map_location="cpu")
        rep = data["representations"][self.esm_layer]

        # reducing the batch dimension (batch siz 1)
        if rep.dim() == 3 and rep.size(0) == 1:
            rep = rep.squeeze(0)

        mask = torch.ones(rep.size(0), dtype=torch.float32)
        self.protein_cache[seq_id] = (rep, mask)
        self.protein_cache.move_to_end(seq_id)
        if len(self.protein_cache) > self.max_cache:
            self.protein_cache.popitem(last=False)
        return rep, mask

    def load_resnet_embeddings(self, seq_id):
        seq_id = seq_id.split("_")[0]
        if seq_id in self.protein_structure_cache:
            return self.protein_structure_cache[seq_id]
        path = os.path.join(self.struct_embeddings_path, f"{seq_id}.pt")
        struct_emb = torch.load(path, map_location="cpu")
        self.protein_structure_cache[seq_id] = struct_emb
        self.protein_structure_cache.move_to_end(seq_id)
        if len(self.protein_structure_cache) > self.max_cache:
            self.protein_structure_cache.popitem(last=False)
        return struct_emb

    def load_esmif_embeddings(self, seq_id):
        seq_id = seq_id.split("_")[0]
        if seq_id in self.protein_structure_cache:
            return self.protein_structure_cache[seq_id]
        path = os.path.join(self.struct_embeddings_path, f"{seq_id}.pt")
        struct_emb = torch.load(path, map_location="cpu")['embedding'][:DATA_CONFIG['seq_len'], :]  # (L, 512)
        self.protein_structure_cache[seq_id] = struct_emb
        self.protein_structure_cache.move_to_end(seq_id)
        if len(self.protein_structure_cache) > self.max_cache:
            self.protein_structure_cache.popitem(last=False)
        return struct_emb

    def _tokenize_reaction(self, reaction):
        """Tokenize a reaction string into tokens with caching."""
        if reaction in self._reaction_cache:
            return self._reaction_cache[reaction]
        split_tokens = self._split_pattern.split(reaction)
        if len(split_tokens) > self.max_reaction_length - 1:
            split_tokens = split_tokens[: (self.max_reaction_length - 1)]
        token_ids = [
            self.get_tokens.get(token, self.get_tokens["<UNK>"])
            for token in split_tokens
        ]
        input_ids = torch.tensor([self.get_tokens["<START>"]] + token_ids)
        label_ids = torch.tensor(token_ids + [self.get_tokens["<END>"]])
        input_mask = torch.ones(len(input_ids))

        tokenized_data = {
            "reaction_ids": input_ids,
            "labels": label_ids,
            "reaction_mask": input_mask,
        }
        self._reaction_cache[reaction] = tokenized_data

        return tokenized_data

    def _tokenize_ec(self, ec):
        prefixes = [f"{i+1}_" for i in range(EC_LEN)]
        tokens = [prefixes[i] + x for i, x in enumerate(ec.split("."))]
        token_ids = [self.get_ec_tokens.get(token) for token in tokens]
        while len(token_ids) < EC_LEN:
            token_ids.append(self.ec_vocab["<PAD>"])
        input_ec_ids = torch.tensor([self.get_ec_tokens["<START>"]] + token_ids[:-1])
        label_ec_ids = [
            self.ec_pos_vocab[str(i + 1)].get(token, EC_PAD_LABEL)
            for i, token in enumerate(tokens)
        ]
        while len(label_ec_ids) < EC_LEN:
            label_ec_ids.append(EC_PAD_LABEL)
        label_ec_ids = torch.tensor(label_ec_ids)
        input_ec_mask = (input_ec_ids != self.ec_vocab["<PAD>"]).float()
        tokenized_ec = {
            "ec_ids": input_ec_ids,
            "ec_labels": label_ec_ids,
            "ec_mask": input_ec_mask,
        }
        return tokenized_ec

    def __len__(self):
        return len(self.data_records)

    def __getitem__(self, idx):

        row = self.data_records[idx]
        seq_id = row["Entry"]
        reaction = row[self.smiles_col]
        ec = row[self.ec_col]
        emb, mask = self.load_embeddings(seq_id)
        struct_emb = self.load_esmif_embeddings(seq_id) if self.use_struct else None
        return {
            "seq_id": seq_id,
            "emb": emb,
            "emb_mask": mask,
            "smiles": reaction,
            "ec": ec,
            "struct_emb": struct_emb,
        }

    def collate_fn(self, batch):
        """
        Collate function to pad sequences and create batch tensors.
        """
        seq_ids = [item["seq_id"] for item in batch]
        emb = torch.nn.utils.rnn.pad_sequence(
            [item["emb"] for item in batch], batch_first=True, padding_value=0.0
        )
        emb_mask = torch.nn.utils.rnn.pad_sequence(
            [item["emb_mask"] for item in batch], batch_first=True, padding_value=0.0
        )
        ec_out = [self._tokenize_ec(item["ec"]) for item in batch]
        ec_tokenized = {
            "ec_input_ids": torch.nn.utils.rnn.pad_sequence(
                [item["ec_ids"] for item in ec_out],
                batch_first=True,
                padding_value=EC_PAD_TOKEN_ID,
            ),
            "ec_labels": torch.nn.utils.rnn.pad_sequence(
                [item["ec_labels"] for item in ec_out],
                batch_first=True,
                padding_value=EC_PAD_LABEL,
            ),
            "ec_mask": torch.nn.utils.rnn.pad_sequence(
                [item["ec_mask"] for item in ec_out],
                batch_first=True,
                padding_value=0.0,
            ),
        }
        smiles_tokenized = [
            self._tokenize_reaction(item["smiles"])["reaction_ids"] for item in batch
        ]
        smiles_tokenized = torch.nn.utils.rnn.pad_sequence(
            smiles_tokenized, batch_first=True, padding_value=PAD_TOKEN_ID
        )
        smiles_mask = [
            self._tokenize_reaction(item["smiles"])["reaction_mask"] for item in batch
        ]
        smiles_mask = torch.nn.utils.rnn.pad_sequence(
            smiles_mask, batch_first=True, padding_value=0.0
        )
        smiles_labels = [
            self._tokenize_reaction(item["smiles"])["labels"] for item in batch
        ]
        smiles_labels = torch.nn.utils.rnn.pad_sequence(
            smiles_labels, batch_first=True, padding_value=-100
        )
        out = {
            "seq_id": seq_ids,
            "emb": emb,
            "emb_mask": emb_mask,
            "decoder_input_ids": smiles_tokenized,
            "decoder_input_mask": smiles_mask,
            "labels": smiles_labels,
            **ec_tokenized}
        if batch[0].get("struct_emb") is not None:
        # only for esmif embeddings
            out['struct_emb'] = torch.nn.utils.rnn.pad_sequence(
                [item["struct_emb"] for item in batch], batch_first=True, padding_value=0.0
            ) 

        return out