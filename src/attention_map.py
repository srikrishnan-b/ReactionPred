"""
Cross-attention maps for the current struct-aware RxnPred (model_struct_noec.RxnPred).

Key differences vs the old script:
  - predict() takes emb / emb_mask / struct_emb (not protein_ids / protein_mask / is_precomputed)
  - predict() returns 5 values, and the 4th is CROSS-attention, the 5th is decoder SELF-attention
  - decode_reactions() takes only token_ids
  - dataset/collate now carry ESM-IF1 structure embeddings

Attention is recomputed with a single teacher-forced decoder pass on the chosen beam,
because beam_search only returns attentions from the last decode step in pre-reorder
beam order.
"""

import os
import sys
import json
import re
from pathlib import Path
from collections import OrderedDict

sys.path.append("../utils")
sys.path.append("../src")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from ReactionPred.src.model import RxnPred
from config import TRAIN_CONFIG, DATA_CONFIG, SPECIAL_TOKENS

PAD_TOKEN_ID = SPECIAL_TOKENS["<PAD>"]
BOS_TOKEN_ID = SPECIAL_TOKENS["<START>"]
EOS_TOKEN_ID = SPECIAL_TOKENS["<END>"]

EC_POS_VOCAB_PATH = "../data/psb/mappings/ec_position_wise_labels.json"
EC2METS_PATH = "../data/psb/mappings/ec3seqmets.json"


# --------------------------------------------------------------------------------------
# Dataset (struct-aware)
# --------------------------------------------------------------------------------------
class ReactionDataset(Dataset):
    def __init__(
        self,
        data,
        vocab_path,
        max_protein_length=1024,
        max_reaction_length=512,
        load_embeddings_path=None,
        struct_embeddings_path=None,
        smiles_col=None,
        seq_col="Sequence",
        zero_shot=True,
        evals=False,
        use_struct=True,
    ):
        self.max_protein_length = max_protein_length
        self.max_reaction_length = max_reaction_length

        self._reaction_cache = {}
        self._protein_cache = {}
        self.protein_structure_cache = OrderedDict()
        self._max_protein_cache = TRAIN_CONFIG.get("max_protein_cache", 10000)
        self._split_pattern = re.compile(r"(>>|\.)")

        self.smiles_col = smiles_col
        self.seq_col = seq_col
        self.zero_shot = zero_shot
        self.evals = evals
        self.use_struct = use_struct

        if evals:
            for col in ["EC number", "sorted_smiles", "Rhea ID"]:
                if col not in data.columns:
                    raise ValueError(f"Column '{col}' not found in data for evaluation.")

        with open(vocab_path, "r") as f:
            self.vocabulary = json.load(f)
        self.get_tokens = dict(self.vocabulary)

        self.data_records = data.to_dict("records")
        self.load_embeddings_path = load_embeddings_path
        self.struct_embeddings_path = struct_embeddings_path if use_struct else None

        if not self.load_embeddings_path:
            raise ValueError("Embeddings path not specified; on-the-fly embedding is not implemented.")
        print(f"Loading sequence embeddings from {self.load_embeddings_path}")
        if self.use_struct:
            print(f"Loading structure embeddings from {self.struct_embeddings_path}")

    def load_embedding(self, seq_id):
        if seq_id in self._protein_cache:
            return self._protein_cache[seq_id]

        data = torch.load(os.path.join(self.load_embeddings_path, f"{seq_id}.pt"), map_location="cpu")
        rep = data["representations"][12]
        if rep.dim() == 3 and rep.size(0) == 1:
            rep = rep.squeeze(0)
        mask = torch.ones(rep.size(0), dtype=torch.float32)

        if len(self._protein_cache) < self._max_protein_cache:
            self._protein_cache[seq_id] = (rep, mask)
        return rep, mask

    def load_esmif_embeddings(self, seq_id):
        # same id-normalisation rule as the eval script
        tmp = seq_id.split("_")[0]
        seq_id = seq_id if len(tmp) == 2 else tmp

        if seq_id in self.protein_structure_cache:
            self.protein_structure_cache.move_to_end(seq_id)
            return self.protein_structure_cache[seq_id]

        path = os.path.join(self.struct_embeddings_path, f"{seq_id}.pt")
        struct_emb = torch.load(path, map_location="cpu")["embedding"][: DATA_CONFIG["seq_len"], :]
        self.protein_structure_cache[seq_id] = struct_emb
        self.protein_structure_cache.move_to_end(seq_id)
        if len(self.protein_structure_cache) > self._max_protein_cache:
            self.protein_structure_cache.popitem(last=False)
        return struct_emb

    def _tokenize_reaction(self, reaction):
        if reaction in self._reaction_cache:
            return self._reaction_cache[reaction]
        split_tokens = self._split_pattern.split(reaction)
        if len(split_tokens) > self.max_reaction_length - 1:
            split_tokens = split_tokens[: self.max_reaction_length - 1]
        token_ids = [self.get_tokens.get(t, self.get_tokens["<UNK>"]) for t in split_tokens]
        out = {
            "reaction_ids": torch.tensor([self.get_tokens["<START>"]] + token_ids),
            "labels": torch.tensor(token_ids + [self.get_tokens["<END>"]]),
            "reaction_mask": torch.ones(len(token_ids) + 1),
        }
        self._reaction_cache[reaction] = out
        return out

    def __len__(self):
        return len(self.data_records)

    def __getitem__(self, idx):
        row = self.data_records[idx]
        seq_id = row["Entry"]
        protein_seq = row[self.seq_col]

        protein_embeddings, protein_mask = self.load_embedding(seq_id)
        protein_embeddings = protein_embeddings.squeeze()
        protein_mask = protein_mask.squeeze()

        struct_emb = self.load_esmif_embeddings(seq_id) if self.use_struct else None
        if struct_emb is not None and struct_emb.size(0) != protein_embeddings.size(0):
            # hard-fail here rather than blowing up inside torch.cat during the forward pass
            raise ValueError(
                f"{seq_id}: seq len {protein_embeddings.size(0)} != struct len {struct_emb.size(0)}"
            )

        reactions, ec, rhea, rxn_input = None, None, None, None
        tokenized_rxn = {"reaction_ids": None, "labels": None, "reaction_mask": None}

        if not self.zero_shot and self.smiles_col is not None and self.smiles_col in row:
            reactions = row[self.smiles_col].split(";")
            rxn_input = reactions[0].split(">>")[0]
            tokenized_rxn = self._tokenize_reaction(rxn_input)
        elif self.evals:
            reactions = row.get("sorted_smiles")
            ec = row.get("EC number")
            rhea = row.get("Rhea ID")

        return {
            "protein_ids": protein_embeddings,
            "struct_emb": struct_emb,
            "protein_mask": protein_mask,
            "seq_id": seq_id,
            "protein_seq": protein_seq,
            "reaction_ids": tokenized_rxn["reaction_ids"],
            "reaction_mask": tokenized_rxn["reaction_mask"],
            "labels": tokenized_rxn["labels"],
            "substrates": rxn_input,
            "reaction": reactions,
            "ec": ec,
            "rhea": rhea,
            "is_precomputed": True,
        }


def collate_fn(batch):
    protein_embeddings = torch.nn.utils.rnn.pad_sequence(
        [b["protein_ids"] for b in batch], batch_first=True, padding_value=0.0
    )
    protein_mask = torch.nn.utils.rnn.pad_sequence(
        [b["protein_mask"] for b in batch], batch_first=True, padding_value=0
    )

    if batch[0]["reaction_ids"] is not None:
        reaction_ids = torch.tensor([b["reaction_ids"] is not None for b in batch])
        substrates = [b["reaction_ids"] for b in batch]
    else:
        reaction_ids, substrates = None, None

    out = {
        "protein_ids": protein_embeddings,
        "protein_mask": protein_mask,
        "seq_id": [b["seq_id"] for b in batch],
        "protein_seq": [b["protein_seq"] for b in batch],
        "is_precomputed": True,
        "reaction_ids": reaction_ids,
        "substrates": substrates,
        "reactions": [b["reaction"] for b in batch],
        "ec": [b.get("ec") for b in batch],
        "rhea": [b.get("rhea") for b in batch],
    }
    if batch[0]["struct_emb"] is not None:
        out["struct_emb"] = torch.nn.utils.rnn.pad_sequence(
            [b["struct_emb"] for b in batch], batch_first=True, padding_value=0.0
        )
    return out


def get_data_collator():
    return collate_fn


# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------
def load_model(model_path, vocab_size, ec_vocab, ec_vocab_size, vocab, ec_pos_vocab,
               ec2mets, init_embeds_path, use_struct, device="cuda", **model_config):
    model = RxnPred(
        vocab_size=vocab_size,
        ec_vocab_size=ec_vocab_size,
        vocab=vocab,
        ec_vocab=ec_vocab,
        ec_pos_vocab=ec_pos_vocab,
        device=device,
        ec2mets=ec2mets,
        init_embeds=init_embeds_path,
        freeze_metabolite_embeddings=TRAIN_CONFIG.get("freeze_metabolite_embeddings", True),
        use_struct=use_struct,
        **model_config,
    )
    state_dict = torch.load(model_path, map_location=device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Warning: missing keys: {missing}")
    if unexpected:
        print(f"Warning: unexpected keys: {unexpected}")
    return model.to(device).eval()


# --------------------------------------------------------------------------------------
# Attention helpers
# --------------------------------------------------------------------------------------
@torch.no_grad()
def encode_protein(model, emb, emb_mask, struct_emb):
    """Replicates the encoder path inside RxnPred.predict()."""
    dtype = next(model.esm_projector.parameters()).dtype
    emb = emb.to(dtype)
    if model.use_struct:
        h = torch.cat([emb, struct_emb.to(dtype)], dim=-1)
    else:
        h = emb
    h = model.esm_projector(h)
    if model.encoder is not None:
        h = model.encoder(inputs_embeds=h, attention_mask=emb_mask, return_dict=True).last_hidden_state
    return h


@torch.no_grad()
def teacher_forced_cross_attention(model, encoder_hidden_states, encoder_mask, token_ids):
    """
    One clean decoder pass over the already-generated sequence.

    token_ids: 1-D LongTensor of generated ids for ONE sequence (PAD/EOS may be present).
    Returns (cross_attentions, decoder_input_ids) where cross_attentions is a tuple of
    per-layer tensors of shape (1, n_heads, T, S).
    """
    ids = token_ids[token_ids != PAD_TOKEN_ID]
    if ids.numel() and ids[-1].item() == EOS_TOKEN_ID:
        ids = ids[:-1]
    dec_in = torch.cat(
        [torch.tensor([BOS_TOKEN_ID], device=ids.device, dtype=ids.dtype), ids]
    ).unsqueeze(0)                              # (1, T) with T = n_tokens + 1
    dec_mask = torch.ones_like(dec_in)

    out = model._decoder_forward(
        reaction_ids=dec_in,
        reaction_mask=dec_mask,
        encoder_hidden_states=encoder_hidden_states,
        encoder_attention_mask=encoder_mask,
        use_cache=False,
        return_attention=True,
    )
    return out.cross_attentions, dec_in


def plot_cross_attention(attn_2d, reaction_tokens, protein_seq, title, savepath=None,
                         tick_every=25):
    """attn_2d: (T, S) tensor. S is expected to be len(protein_seq) + 2 (BOS/EOS)."""
    attn = attn_2d.float().cpu().numpy()
    S = attn.shape[1]

    x_labels = ["<s>"] + [f"{a}{i+1}" for i, a in enumerate(protein_seq)] + ["</s>"]
    if len(x_labels) != S:
        # fall back to bare indices if the encoder length doesn't match the raw sequence
        x_labels = [str(i) for i in range(S)]
    x_labels = [lab if i % tick_every == 0 else "" for i, lab in enumerate(x_labels)]

    plt.figure(figsize=(16, 8))
    sns.heatmap(
        attn,
        xticklabels=x_labels,
        yticklabels=[t[:12] for t in reaction_tokens],
        cmap="viridis",
        cbar_kws={"label": "attention weight"},
    )
    plt.xlabel("protein position")
    plt.ylabel("generated reaction token")
    plt.title(title)
    plt.yticks(rotation=0, fontsize=6)
    plt.xticks(rotation=90, fontsize=6)
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=200)
    plt.show()
    plt.close()


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(21)

    # ---- config / paths -------------------------------------------------------------
    model_path = "/data1/srikrishnan_data/rxnpred/outputs/models/e4d6_esmif1_noec_21_rand_pat5.pth"
    init_embeds = "/data1/srikrishnan_data/rxnpred/data/psb/chemberta_embeddings_psb_multiaug.pt"
    input_path = "../data/attn.csv"
    embeddings_path = "/home/srikrishnan/embeddings/bench"
    struct_embeddings_path = "/home/srikrishnan/embeddings/esmif512d/esmif512d"   # <-- set this
    figure_dir = "./figures/attention"
    use_struct = True
    beam_width = 1
    beam_to_plot = 0          # 0 = top-ranked beam
    max_examples = 500

    os.makedirs(figure_dir, exist_ok=True)

    with open(DATA_CONFIG.get("ec_vocab_path")) as f:
        ec_vocab = json.load(f)
    with open(EC_POS_VOCAB_PATH) as f:
        ec_pos_vocab = json.load(f)
    with open(DATA_CONFIG.get("vocab_path")) as f:
        vocab = json.load(f)
    with open(EC2METS_PATH) as f:
        ec2mets = json.load(f)

    model_config = {
        "d_model": TRAIN_CONFIG["d_model"],
        "nhead": TRAIN_CONFIG["nhead"],
        "esm_dim": TRAIN_CONFIG["encoder_dim"],
        "resnet_dim": TRAIN_CONFIG["resnet_dim"],
        "esm_if_dim": TRAIN_CONFIG["esm_if_dim"],
        "num_encoder_layers": TRAIN_CONFIG["num_encoder_layers"],
        "num_decoder_layers": TRAIN_CONFIG["num_decoder_layers"],
        "encoder_ffn_dim": TRAIN_CONFIG["encoder_ffn_dim"],
        "decoder_ffn_dim": TRAIN_CONFIG["decoder_ffn_dim"],
        "dropout": TRAIN_CONFIG.get("dropout", 0.1),
        "label_smoothing": TRAIN_CONFIG.get("label_smoothing", 0.0),
        "add_final_layer_norm": TRAIN_CONFIG.get("add_final_layer_norm", True),
        "attn_implementation": "eager",   # REQUIRED: sdpa/flash return no attention weights
        "max_protein_length": DATA_CONFIG.get("seq_len", 1024),
        "max_reaction_length": TRAIN_CONFIG.get("max_reaction_length", 512),
        "aux_weight": TRAIN_CONFIG.get("aux_weight", 1.0),
        "decoder_weight": TRAIN_CONFIG.get("decoder_weight", 1.0),
        "lambda_ec": TRAIN_CONFIG.get("lambda_ec", 0.1),
    }

    print("Loading model...")
    model = load_model(
        model_path=model_path,
        vocab_size=DATA_CONFIG.get("vocab_size", 8882),
        ec_vocab=ec_vocab,
        ec_vocab_size=len(ec_vocab),
        vocab=vocab,
        ec_pos_vocab=ec_pos_vocab,
        ec2mets=ec2mets,
        init_embeds_path=init_embeds,
        device=device,
        use_struct=use_struct,
        **model_config,
    )
    BAD_IDS = {
    # batch 1 (54)
    "P00346","P0DUN4","P18190","P33072","P29645","P45845","Q33375","Q69BJ7",
    "Q69BJ8","Q69BJ9","Q69BK1","Q715L4","A5UG02","B2S2W8","B5E2R3","B5E4N4",
    "B5E5N3","B5E6L9","B7JIE1","O03070","O03073","P0CH86","P22799","P43911",
    "P44431","P80081","P82607","P83373","Q29236","Q32G86","Q4QNZ0","Q51892",
    "Q694A3","Q7VNG0","Q9EVG3","Q9EVG9","Q9EVI4","Q9L3Q5","Q9P9M9","Q9P9N0",
    "Q9Z4Q7","B5E6K6","O61069","P12320","P72581","P80509","P80550","P83049",
    "P84722","P84752","P86699","Q732H8","Q8KAZ0","P46366",
    # batch 2 (8)
    "A0A2Z5P0W7","A0A4S4DBB3","A0A4S4ESS1","A0AA51VIL5","A0AAD6NF83",
    "A0AAD6NLP7","Q5CW91","W1Q7S6",
    # batch 3 (42)
    "P62341","P62342","Q9TWL9","A6QP01","O42449","O83774","Q5ZJN8","Q6PBD1",
    "Q9VKY8","A3MZ45","B5EBG1","C6E5Z5","O03063","O25595","O44111","P08748",
    "P0C1G4","P22416","P40129","P60819","P60820","P82608","Q39RJ9","Q6PHY8",
    "Q73DE0","Q74FK1","Q802F2","Q8TVM0","Q94497","B5E4T0","B5E4Y3","B7JIX2",
    "O23939","O87790","P23723","P27583","P29605","P37103","P80048","Q8VRZ1",
    "P55804","P80510",
}
    # ---- data -----------------------------------------------------------------------
    print("Loading sequences...")
    sequences_df = pd.read_csv(input_path)
    if len(sequences_df.columns) == 1:
        sequences_df = pd.read_csv(input_path, delimiter="\t")
    sequences_df = sequences_df.dropna(subset=["Sequence"]).drop_duplicates(subset=["Entry"])
    print(sequences_df.head())
    sequences_df = sequences_df[~sequences_df["Entry"].isin(BAD_IDS)].reset_index(drop=True)
    if use_struct:
        entry_col = "Entry original" if "Entry original" in sequences_df.columns else "Entry"
        available = {p.stem for p in Path(struct_embeddings_path).glob("*.pt")}
        print(f"{len(available)} structure embeddings found in {struct_embeddings_path}")
        sequences_df = sequences_df[sequences_df[entry_col].isin(available)].reset_index(drop=True)

        print(f"{len(sequences_df)} entries with available structure embeddings")
        # if you keep a BAD_IDS set for seq/struct length mismatches, filter it here too

    dataset = ReactionDataset(
        sequences_df,
        vocab_path=DATA_CONFIG["vocab_path"],
        load_embeddings_path=embeddings_path,
        struct_embeddings_path=struct_embeddings_path,
        max_protein_length=DATA_CONFIG.get("seq_len", 1024),
        smiles_col=None,
        seq_col="Sequence",
        zero_shot=True,
        evals=False,
        use_struct=use_struct,
    )
    dataloader = DataLoader(
        dataset, batch_size=1, shuffle=False,
        collate_fn=get_data_collator(), num_workers=0, pin_memory=True,
    )

    split_pattern = re.compile(r"(>>|\.)")

    # ---- generate + plot ------------------------------------------------------------
    with torch.no_grad():
        for i, batch in enumerate(tqdm(dataloader, desc="Generating reactions")):
            if i >= max_examples:
                break

            emb = batch["protein_ids"].to(device).float()
            emb_mask = batch["protein_mask"].to(device)
            struct_emb = batch["struct_emb"].to(device).float() if use_struct else None

            # NOTE: 4th return value is cross-attention, 5th is decoder self-attention
            predicted_ids, _, scores, _beam_cross_attn, _beam_self_attn = model.predict(
                emb=emb,
                emb_mask=emb_mask,
                struct_emb=struct_emb,
                beam_width=1,
                max_length=250,
                length_normalization=0.0,
                use_sampling=False,
                temperature=1.0,
                top_k=None,
                num_samples=1,
                filter_tokens=False,
            )                                   # predicted_ids: (B, beam, L)

            reactions = model.decode_reactions(predicted_ids[0])
            rxn = reactions[beam_to_plot]
            seq_id = batch["seq_id"][0]
            protein_seq = batch["protein_seq"][0]
            print(f"\n{seq_id}  score={scores[0][beam_to_plot].item():.4f}\n{rxn}")

            # clean, correctly-aligned cross attention for the chosen beam
            enc_h = encode_protein(model, emb, emb_mask, struct_emb)
            cross_attn, dec_in = teacher_forced_cross_attention(
                model, enc_h, emb_mask, predicted_ids[0, beam_to_plot]
            )
            if cross_attn is None:
                raise RuntimeError(
                    "cross_attentions is None - the decoder is not using the eager "
                    "attention implementation."
                )

            # (layers, heads, T, S) -> mean over heads then layers
            stacked = torch.stack([a[0].mean(dim=0) for a in cross_attn])   # (layers, T, S)
            avg_attn = stacked.mean(dim=0)                                  # (T, S)

            tokens = split_pattern.split(rxn) + ["<END>"]
            if len(tokens) != avg_attn.shape[0]:
                print(f"  token/row mismatch: {len(tokens)} tokens vs {avg_attn.shape[0]} rows")
                tokens = [str(k) for k in range(avg_attn.shape[0])]

            plot_cross_attention(
                avg_attn, tokens, protein_seq,
                title=f"{seq_id} - cross-attention (mean over layers & heads)",
                savepath=os.path.join(figure_dir, f"{seq_id}_crossattn_avg.png"),
            )

            # per-layer, head-averaged
            for layer_idx, layer_attn in enumerate(cross_attn):
                plot_cross_attention(
                    layer_attn[0].mean(dim=0), tokens, protein_seq,
                    title=f"{seq_id} - layer {layer_idx} (head-averaged)",
                    savepath=os.path.join(figure_dir, f"{seq_id}_crossattn_L{layer_idx}.png"),
                )


if __name__ == "__main__":
    main()