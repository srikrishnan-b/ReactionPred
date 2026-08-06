import os
import sys
sys.path.append("../utils")
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from collections import OrderedDict
from model import RxnPred
import json, re
import numpy as np
from data import set_seed
from config import TRAIN_CONFIG, DATA_CONFIG, SPECIAL_TOKENS
import argparse
from tqdm import tqdm
from metrics import *
from eval_utils import *
from rdkit import RDLogger

ESM_PAD_TOKEN_ID = 1
PAD_TOKEN_ID = SPECIAL_TOKENS["<PAD>"]
EC_POS_VOCAB_PATH = "../data/mappings/ec_position_wise_labels.json"
EC2METS_PATH = "../data/mappings/ec3seqmets.json"


class ReactionDataset(Dataset):
    def __init__(
        self,
        data,
        vocab_path,
        max_protein_length=1024,
        max_reaction_length=512,
        load_embeddings_path=None,
        struct_embeddings_path=None,
        smiles_col="None",
        seq_col="Sequence_variant",
        zero_shot=True,
        evals=True,
        use_struct=True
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
            required_cols = ["EC number", "sorted_smiles", "Rhea ID"]
            for col in required_cols:
                if col not in data.columns:
                    raise ValueError(
                        f"Column '{col}' not found in data for evaluation."
                    )
        with open(vocab_path, "r") as f:
            self.vocabulary = json.load(f)
        self.get_tokens = {k: v for k, v in self.vocabulary.items()}

        self.data_records = data.to_dict("records")

        self.load_embeddings_path = load_embeddings_path
        self.struct_embeddings_path = struct_embeddings_path if use_struct else None
        if self.load_embeddings_path:
            print(f"Loading embeddings from {self.load_embeddings_path}")
        else:
            print(
                "Embeddings path not specified, current implementation cannot compute embeddings on-the-fly."
            )

    def load_embedding(self, seq_id):
        cache_key = seq_id
        if cache_key in self._protein_cache:
            return self._protein_cache[cache_key]

        embed_path = os.path.join(self.load_embeddings_path, f"{cache_key}.pt")
        data = torch.load(embed_path, map_location="cpu")

        # extract representations[6]
        rep = data["representations"][12]

        # squeeze possible leading batch dim (1, seq_len, dim) -> (seq_len, dim)
        if rep.dim() == 3 and rep.size(0) == 1:
            rep = rep.squeeze(0)

        seq_len = rep.size(0)
        mask = torch.ones(seq_len, dtype=torch.float32)

        if len(self._protein_cache) < self._max_protein_cache:
            self._protein_cache[cache_key] = (rep, mask)

        return rep, mask
    
    def load_resnet_embeddings(self, seq_id):
        tmp = seq_id.split("_")[0]
        if len(tmp)==2:
            seq_id = seq_id
        else:
            seq_id = tmp
        if seq_id in self.protein_structure_cache:
            return self.protein_structure_cache[seq_id]
        path = os.path.join(self.struct_embeddings_path, f"{seq_id}.pt")
        struct_emb = torch.load(path, map_location="cpu")
        self.protein_structure_cache[seq_id] = struct_emb
        self.protein_structure_cache.move_to_end(seq_id)
        if len(self.protein_structure_cache) > self._max_protein_cache:
            self.protein_structure_cache.popitem(last=False)
        return struct_emb



    def load_esmif_embeddings(self, seq_id):
        tmp = seq_id.split("_")[0]
        if len(tmp)==2:
            seq_id = seq_id
        else:
            seq_id = tmp
        if seq_id in self.protein_structure_cache:
            return self.protein_structure_cache[seq_id]
        path = os.path.join(self.struct_embeddings_path, f"{seq_id}.pt")
        struct_emb = torch.load(path, map_location="cpu")['embedding'][:DATA_CONFIG['seq_len'], :]  # (L, 512)
        self.protein_structure_cache[seq_id] = struct_emb
        self.protein_structure_cache.move_to_end(seq_id)
        if len(self.protein_structure_cache) > self._max_protein_cache:
            self.protein_structure_cache.popitem(last=False)
        return struct_emb


    def _tokenize_reaction(self, reaction):
        """Tokenize a reaction string into tokens with caching."""
        if reaction in self._reaction_cache:
            return self._reaction_cache[reaction]

        split_tokens = self._split_pattern.split(reaction)
        if len(split_tokens) > self.max_reaction_length - 1:
            split_tokens = split_tokens[: (self.max_reaction_lenth - 1)]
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

    def __len__(self):
        return len(self.data_records)

    def __getitem__(self, idx):

        row = self.data_records[idx]
        seq_id = row["Entry"]
        protein_seq = row[self.seq_col]
        if self.load_embeddings_path:

            protein_data = self.load_embedding(seq_id)
            if protein_data is None:
                raise ValueError(f"Embedding not found for Entry: {seq_id}")
            protein_embeddings, protein_mask = protein_data
            is_precomputed = True
        else:
            raise ValueError("Embeddings path not specified, cannot load embeddings.")

    
        protein_embeddings = protein_embeddings.squeeze()
        protein_mask = protein_mask.squeeze()
        struct_emb = self.load_esmif_embeddings(seq_id) if self.use_struct else None
        reactions = None
        # Substrate wont work as we will be giving sorted smiles during inference #NOTE: eval cnnot be done in zero shot mode
        if (
            not self.zero_shot
            and self.smiles_col is not None
            and self.smiles_col in row
        ):
            reactions = row[self.smiles_col] if self.smiles_col is not None else None
            reactions = reactions.split(";")
            rxn_input = reactions[0].split(">>")[
                0
            ]  # Onlysubstrates of the first reaction in case of multifunctional
            tokenized_rxn = self._tokenize_reaction(rxn_input)

        elif self.evals:
            reactions = row["sorted_smiles"] if "sorted_smiles" in row else None
            ec = row["EC number"] if "EC number" in row else None
            rhea = row["Rhea ID"] if "Rhea ID" in row else None
            rxn_input = None

            tokenized_rxn = {
                "reaction_ids": None,
                "labels": None,
                "reaction_mask": None,
            }
        else:
            ec = None
            rhea = None
            tokenized_rxn = {
                "reaction_ids": None,
                "labels": None,
                "reaction_mask": None,
            }
            rxn_input = None

        batch_item = {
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
            "is_precomputed": is_precomputed,
        }
        return batch_item


def collate_fn(batch):
    """
    Collate function to pad sequences and create batch tensors.
    """

    batch_size = len(batch)
    is_precomputed = batch[0].get("is_precomputed", False)

    if is_precomputed:
        protein_embeddings = torch.nn.utils.rnn.pad_sequence(
            [item["protein_ids"] for item in batch], batch_first=True, padding_value=0.0
        )
        protein_mask = torch.nn.utils.rnn.pad_sequence(
            [item["protein_mask"] for item in batch], batch_first=True, padding_value=0
        )
    else:
        raise ValueError(
            "Embedding generation on the fly is not implemented in this version."
        )
    
    #struct_emb = torch.stack([item["struct_emb"] for item in batch], dim=0)  # (B, d_model)

    if batch[0]["reaction_ids"] is not None:
        test_list = []
        substrates = []
        reactions = []
        for i, item in enumerate(batch):
            test_list.append(item["reaction_ids"] is not None)
            substrates.append(item["reaction_ids"])
            reactions.append(item["reaction"])
        reaction_ids = torch.tensor(test_list)

    else:
        reaction_ids = None
        substrates = None
        reactions = [item["reaction"] for item in batch]

    ec = [item.get("ec", None) for item in batch]
    rhea = [item.get("rhea", None) for item in batch]
    out = {
        "protein_ids": protein_embeddings,
        "protein_mask": protein_mask,
        "seq_id": [item["seq_id"] for item in batch],
        "protein_seq": [item["protein_seq"] for item in batch],
        "is_precomputed": is_precomputed,
        "reaction_ids": reaction_ids,
        "substrates": substrates,
        "reactions": reactions,
        "ec": ec,
        "rhea": rhea,
    }
    if batch[0]["struct_emb"] is not None:
        # only for esmif embeddings
        out["struct_emb"] = torch.nn.utils.rnn.pad_sequence(
            [item["struct_emb"] for item in batch], batch_first=True, padding_value=0.0
        )
    

    return out


def get_data_collator():
    return collate_fn


def load_model(
    model_path,
    vocab_size,
    ec_vocab,
    ec_vocab_size,
    vocab,
    ec_pos_vocab,
    ec2mets,
    init_embeds_path,
    use_struct, 
    device="cuda",
    **model_config,
):
    """Load trained model from checkpoint."""
    # Create model with same config as training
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

    # Load saved weights
    state_dict = torch.load(model_path, map_location=device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Warning: Missing keys in state_dict: {missing}")
    if unexpected:
        print(f"Warning: Unexpected keys in state_dict: {unexpected}")
    model = model.to(device)
    model.eval()
    return model


def main(args):
    # Set device
    set_seed(args.seed)
    device = torch.device(
        f"cuda:{args.gpu_id}" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    print(f"Using device: {device}")

    # Disable warnings and info messages globally
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.info")
    ec_vocab_path = args.ec_vocab_path
    vocab_path = args.vocab_path
    seed = args.seed
    g = torch.Generator()
    g.manual_seed(seed)

    with open(ec_vocab_path) as f:
        ec_vocab = json.load(f)
    with open(EC_POS_VOCAB_PATH) as f:
        ec_pos_vocab = json.load(f)
    with open(vocab_path) as f:
        vocab = json.load(f)
    with open(EC2METS_PATH, "r") as f:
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
        "attn_implementation": TRAIN_CONFIG.get("attn_implementation", "torch"),
        "max_protein_length": DATA_CONFIG.get("seq_len", 1024),
        "max_reaction_length": TRAIN_CONFIG.get("max_reaction_length", 512),
        "aux_weight": TRAIN_CONFIG.get("aux_weight", 1.0),
        "decoder_weight": TRAIN_CONFIG.get("decoder_weight", 1.0),
        "lambda_ec": TRAIN_CONFIG.get("lambda_ec", 0.1),
    }
    g = torch.Generator()
    g.manual_seed(seed)
    # Load model
    print("Loading model...")
    model = load_model(
        model_path=args.model_path,
        vocab_size=args.vocab_size,
        ec_vocab=ec_vocab,
        ec_vocab_size=len(ec_vocab),
        vocab=vocab,
        ec_pos_vocab=ec_pos_vocab,
        ec2mets=ec2mets,
        init_embeds_path=args.init_embeds,
        device=device,
        use_struct=args.use_struct,
        **model_config,
    )
    # Load sequences
    print("Loading sequences...")
    if args.input_path.endswith(".csv"):
        sequences_df = pd.read_csv(args.input_path)  # delimiter="\t")
        if len(sequences_df.columns) == 1:
            sequences_df = pd.read_csv(args.input_path, delimiter="\t")

    else:
        # Assume text file with one sequence per line
        with open(args.input_path) as f:
            sequences = [line.strip() for line in f if line.strip()]
        sequences_df = pd.DataFrame({"Sequence": sequences})
    sequences_df.dropna(subset=["Sequence"], inplace=True)
    sequences_df.drop_duplicates(subset=["Entry"], inplace=True)
    print(
        f"Loaded data with {len(sequences_df)} entries from {args.input_path} after removing duplicates"
    )
    # Create dataset
    print("Creating dataset...")
    dataset = ReactionDataset(
        sequences_df,
        vocab_path=DATA_CONFIG["vocab_path"],
        load_embeddings_path=args.embeddings_path,
        struct_embeddings_path=args.struct_embeddings_path,
        max_protein_length=DATA_CONFIG.get("seq_len", 1024),
        smiles_col=args.smiles_col,
        seq_col="Sequence",
        zero_shot=args.zeroshot,
        evals=args.evals,
        use_struct=args.use_struct
    )

    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=get_data_collator(),
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Run predictions
    print("Running predictions...")
    results = []
    from collections import Counter
 
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Generating reactions"):
            # print("seq: ", batch["seq_id"][0])
            # Move inputs to device

            protein_ids = batch["protein_ids"].to(device).float()
            protein_mask = batch["protein_mask"].to(device)
            reaction_ids = (
                batch["reaction_ids"].to(device)
                if batch["reaction_ids"] is not None
                else None
            )
            struct_emb = batch["struct_emb"].to(device).float() if args.use_struct else None
            is_precomputed = batch["is_precomputed"]


            predict_kwargs = dict(
                emb=protein_ids,
                emb_mask=protein_mask,
                struct_emb=struct_emb,
                beam_width=args.num_beams,
                max_length=args.max_length,
                length_normalization=args.length_normalization,
                use_sampling=args.use_sampling,
                temperature=args.temperature,
                top_k=args.top_k if args.use_sampling else None,
                num_samples=args.num_samples if args.use_sampling else 1,
                filter_tokens=args.filter_tokens,
            )

            if reaction_ids is not None and not args.zeroshot:
                predict_kwargs["decoder_input_ids"] = reaction_ids

            predicted_ids, _, scores, _, _ = model.predict(**predict_kwargs) #ec_preds
 
            # Convert token ids to reactions
            batch_size = len(batch["seq_id"])
            for i in range(batch_size):
                seq_id = batch["seq_id"][i]
                protein_seq = batch["protein_seq"][i]
                sequence_preds = predicted_ids[i]  # (num_beams/samples, seq_len)
                sequence_scores = scores[i]  # (num_beams/samples,)
                # Decode each prediction
                reactions = model.decode_reactions(sequence_preds)
                if reaction_ids is not None:
                    new_reactions = []
                    for true, pred in zip(batch["substrates"], reactions):
                        new_reactions.append(pred)
                    reactions = new_reactions

                # Add to results
                for pred_idx, (reaction, score) in enumerate(
                    zip(
                        reactions,
                        sequence_scores,
                    )
                ):

                    results.append(
                        {
                            "Entry": seq_id,
                            "Sequence": protein_seq,
                            "Predicted smiles": reaction,
                            "Beam rank": pred_idx + 1,
                            "Score": score.item(),
                            "Sorted truesmiles": batch["reactions"][i],
                            "True EC": batch["ec"][i],
                            "True Rhea": batch["rhea"][i],
                            "EC 3digit pred": None, #[ec_preds[i]],  #
                        }
                    )

    with open("../data/mappings/rhea2smiles.json", "r") as f:
        rhea2smiles = json.load(f)

    with open("../data/mappings/smiles2rhea.json", "r") as f:
        smiles2rhea = json.load(f)

    with open("../data/mappings/rhea2ec.json", "r") as f:
        rhea2ec = json.load(f)

    with open("../data/mappings/ec2rhea.json", "r") as f:
        ec2rhea = json.load(f)

    with open("../data/mappings/entry2ec.json", "r") as f:
        entry2ec = json.load(f)

    with open("../data/mappings/entry2rhea.json", "r") as f:
        entry2rhea = json.load(f)

    if args.dataset_name in ["hal", "new", "price"]:
        with open("../data/psb/mappings/entry2sortedsmiles_bench.json", "r") as f:
            entry2sortedsmiles_bench = json.load(f)
        with open("../data/psb/mappings/entry2ec_bench.json", "r") as f:
            entry2ec_bench = json.load(f)
        with open("../data/psb/mappings/entry2rhea_bench.json", "r") as f:
            entry2rhea_bench = json.load(f)

    # Convert to DataFrame and save
    results_df = pd.DataFrame(results)
    results_df["Sorted predsmiles"] = results_df["Predicted smiles"].apply(
        lambda x: split_order(x, canonicalize=False)
    )
    results_df["True EC"] = results_df["True EC"].apply(
        clean_swissprot_ec,
    )  # incomplete=True

    results_df["True Rhea"] = (
        results_df["True Rhea"].apply(str).apply(clean_swissprot_ec)
    )
    results_df["Sorted truesmiles"] = results_df["Sorted truesmiles"].apply(
        clean_smiles_string
    )
    # results_df["Sorted truesmiles"] = (
    #     results_df["Sorted truesmiles"].apply(str).apply(clean_swissprot_ec)
    # )

    if args.evals:
        results_df = combine_beam_preds(results_df, evals=True)
    else:
        results_df = combine_beam_preds(results_df)
    results_df["Predicted Rhea"] = results_df["Sorted predsmiles"].apply(
        lambda sms_list: [smiles2rhea.get(smiles, []) for smiles in sms_list]
    )
    results_df["Predicted Rhea"] = results_df["Predicted Rhea"].apply(
        lambda rhea_lists: list(
            set(
                [
                    str(item)
                    for x in rhea_lists
                    for item in (x if isinstance(x, list) else [x])
                ]
            )
        )
    )  # list of lists to list
    results_df["Predicted EC"] = results_df["Predicted Rhea"].apply(
        lambda rheas: (
            list(set([ec for rhea in rheas for ec in rhea2ec.get(str(rhea), [])]))
            if rheas
            else None
        )
    )

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    results_df.to_csv(args.output_path, index=False)
    print(f"Results saved to {args.output_path}")

    if args.evals and args.num_beams == 1 and not args.use_sampling:

        print("Evalution based on reaction similarity metrics...")
        # Reaction similarity evaluation
        results_df["Sorted predsmiles"] = results_df["Sorted predsmiles"].apply(
            lambda x: x[0] if isinstance(x, list) else x
        )
        figure_dir = os.path.join(args.figure_dir, args.model_name)
        if not os.path.exists(figure_dir):
            os.makedirs(figure_dir, exist_ok=True)
        avg_metrics1, thresholded1 = plot_rxnmetrics4data(
            results_df, figure_dir, args.dataset_name
        )

        avg_metrics2, thresholded2 = plot_rxnmetrics4data(
            results_df, figure_dir, args.dataset_name, function="multi"
        )

        # Bleu score
        bleu_results = bleu_score(
            results_df["Sorted truesmiles"].apply(lambda x: x if x else [""]).tolist(),
            results_df["Sorted predsmiles"].tolist(),
        )

        print(f"Bleu score: {bleu_results.score:.4f}")
        to_save = {
            "bleu": bleu_results.score,
            "precisions": bleu_results.precisions,
            "bp": bleu_results.bp,
            "sys_len": bleu_results.sys_len,
            "ref_len": bleu_results.ref_len,
        }
        with open(
            os.path.join(figure_dir, f"{args.dataset_name}_bleuscore.json"), "w"
        ) as file:
            json.dump(to_save, file, indent=4)

        # Balance
        results_df["Balance"] = results_df["Predicted smiles"].apply(
            lambda x: chemical_balance(x[0])
        )
        results_df["True Balance"] = results_df["Sorted truesmiles"].apply(
            lambda x: np.any([chemical_balance(i) for i in x])
        )
        balance_acc = np.mean(results_df["Balance"])
        true_balance_acc = np.mean(results_df["True Balance"])
        print(f"Chemical Balance Accuracy: {balance_acc:.4f}")
        print(f"True Chemical Balance Accuracy: {true_balance_acc:.4f}")

        with open(
            os.path.join(figure_dir, f"{args.dataset_name}_allscores.txt"), "w"
        ) as file:
            file.write(f"Bleu score: {bleu_results.score:.4f}\n")
            file.write(f"Predicted Chemical Balance Accuracy: {balance_acc:.4f}\n")
            file.write(f"True Chemical Balance Accuracy: {true_balance_acc:.4f}\n")
            file.write(f"Average Metrics (Mono): {avg_metrics1}\n")
            file.write(f"Average Metrics (Multi): {avg_metrics2}\n")
            file.write(
                f"Thresholded Metrics (Mono) (Levenshtein, Tanimoto, Rxnfp): {[list(list_) for list_ in thresholded1]}\n"
            )
            file.write(
                f"Thresholded Metrics (Multi) (Levenshtein, Tanimoto, Rxnfp): {[list(list_) for list_ in thresholded2]}\n"
            )

    if args.evals:
        if args.use_sampling:
            if args.output_path.split("_")[-1] in ["base.csv", "str.csv", "div.csv"]:
                suffix = args.output_path.split("_")[-1].split(".")[0]
            else:
                suffix = "sampled"
        elif args.num_beams > 1:
            suffix = f"beams{args.num_beams}"
        else:
            suffix = "greedy"

        print("Evaluation based on EC numbers and Rhea ID")
        figure_dir = os.path.join(args.figure_dir, args.model_name)

        # EC multi
        level1 = evaluate_all(
            results_df["True EC"], results_df["Predicted EC"], ec_level=1
        )
        level2 = evaluate_all(
            results_df["True EC"], results_df["Predicted EC"], ec_level=2
        )

        level3 = evaluate_all(
            results_df["True EC"], results_df["Predicted EC"], ec_level=3
        )

        level4 = evaluate_all(
            results_df["True EC"], results_df["Predicted EC"], ec_level=4
        )

        plot_ec_levels_from_dicts(
            [level1, level2, level3, level4],
            level_labels=["Level 1", "Level 2", "Level 3", "Level 4"],
            title="EC-level Metrics",
            savepath=os.path.join(
                figure_dir, f"{args.dataset_name}_multiEC_{suffix}.png"
            ),
        )

        # Monofunctinal only
        level1_mono = evaluate_mono_only(
            results_df["True EC"], results_df["Predicted EC"], ec_level=1
        )
        level2_mono = evaluate_mono_only(
            results_df["True EC"], results_df["Predicted EC"], ec_level=2
        )
        level3_mono = evaluate_mono_only(
            results_df["True EC"], results_df["Predicted EC"], ec_level=3
        )
        level4_mono = evaluate_mono_only(
            results_df["True EC"], results_df["Predicted EC"], ec_level=4
        )

        plot_ec_levels_from_dicts(
            [level1_mono, level2_mono, level3_mono, level4_mono],
            level_labels=["Level 1", "Level 2", "Level 3", "Level 4"],
            title="EC-level Metrics (Monofunctional)",
            savepath=os.path.join(
                figure_dir, f"{args.dataset_name}_monoEC_{suffix}.png"
            ),
        )

        # Rhea ID multi
        rhea = evaluate_all(
            results_df["True Rhea"], results_df["Predicted Rhea"], ec_level=None
        )

        plot_label_metrics(
            rhea,
            title="Rhea ID Metrics",
            savepath=os.path.join(
                figure_dir, f"{args.dataset_name}_multiRhea_{suffix}.png"
            ),
        )

        # Rhea ID mono
        rhea_mono = evaluate_mono_only(
            results_df["True Rhea"], results_df["Predicted Rhea"], ec_level=None
        )

        plot_label_metrics(
            rhea_mono,
            title="Rhea ID Metrics (Monofunctional)",
            savepath=os.path.join(
                figure_dir, f"{args.dataset_name}_monoRhea_{suffix}.png"
            ),
        )

        with open(
            os.path.join(figure_dir, f"{args.dataset_name}_allscores.txt"), "a"
        ) as file:

            file.write(f"EC Level 1 (Multi): {level1}\n")
            file.write(f"EC Level 2 (Multi): {level2}\n")
            file.write(f"EC Level 3 (Multi): {level3}\n")
            file.write(f"EC Level 4 (Multi): {level4}\n")
            file.write(f"EC Level 1 (Mono): {level1_mono}\n")
            file.write(f"EC Level 2 (Mono): {level2_mono}\n")
            file.write(f"EC Level 3 (Mono): {level3_mono}\n")
            file.write(f"EC Level 4 (Mono): {level4_mono}\n")
            file.write(f"Rhea ID (Multi): {rhea}\n")
            file.write(f"Rhea ID (Mono): {rhea_mono}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate reaction predictions for protein sequences"
    )

    # Required arguments
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to saved model checkpoint"
    )
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Path to input file (CSV with Sequence_variant column or txt with sequences)",
    )
    parser.add_argument(
        "--output_path", type=str, required=True, help="Path to save predictions CSV"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocab_path", default=DATA_CONFIG.get("vocab_path"))
    parser.add_argument("--ec_vocab_path", default=DATA_CONFIG.get("ec_vocab_path"))
    # Optional arguments
    parser.add_argument(
        "--embeddings_path", type=str, help="Path to pre-computed protein embeddings", default = "../embeddings/esm"
    )
    parser.add_argument(
        "--struct_embeddings_path",
        type=str,
        help="Path to pre-computed protein structure embeddings",default="../embeddings/esmif"
    )
    parser.add_argument(
        "--init_embeds",
        type=str,
        default=TRAIN_CONFIG["init_embeds"],
        help="Path to pretrained reaction embeddings",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Batch size for inference"
    )
    parser.add_argument(
        "--num_workers", type=int, default=4, help="Number of dataloader workers"
    )
    parser.add_argument(
        "--num_beams", type=int, default=1, help="Number of beams for beam search"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=TRAIN_CONFIG.get("max_reaction_length", 250),
        help="Maximum length of generated sequences",
    )

    parser.add_argument(
        "--use_sampling",
        action="store_true",
        help="Use sampling instead of beam search",
    )
    parser.add_argument(
        "--length_normalization",
        type=float,
        default=0.0,
        help="Length normalization factor for beam search",
    )
    parser.add_argument(
        "--temperature", type=float, default=1.0, help="Temperature for sampling"
    )
    parser.add_argument("--top_k", type=int, default=5, help="Top-k value for sampling")
    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of samples per sequence when using sampling",
    )
    parser.add_argument(
        "--cpu", action="store_true", help="Force CPU usage even if CUDA is available"
    )
    parser.add_argument(
        "--smiles_col",
        type=str,
        default='rxnsmiles_ordered',
        help="Column name for reaction SMILES in input CSV",
    )
    parser.add_argument(
        "--zeroshot",
        type=bool,
        default=True,
    )
    parser.add_argument(
        "--model_name", type=str, default="model", help="Model name for eval plots"
    )

    parser.add_argument(
        "--dataset_name",
        type=str,
        default="dataset",
        help="Dataset name for eval plots",
    )
    parser.add_argument("--vocab_size", type=int, default=DATA_CONFIG["vocab_size"])

    parser.add_argument(
        "--figure_dir", type=str, default="../figures/", help="Directory to save figures"
    )

    parser.add_argument("--evals", action="store_true", help="Run evaluation")
    parser.add_argument(
        "--filter_tokens",
        action="store_true",
        help="Filter decoder tokens by predicted EC",
    )
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID to use for inference")
    parser.add_argument("--use_struct", action=argparse.BooleanOptionalAction, default=True, help="Whether to use structural embeddings in the model, --no-use_struct to disable.")
    args = parser.parse_args()
    main(args)