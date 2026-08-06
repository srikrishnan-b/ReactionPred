import os
import sys
sys.path.append("../utils")
from pathlib import Path
from datetime import datetime
from metrics import *
from eval_utils import *
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import math
import json
import wandb
import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import WeightedRandomSampler, DataLoader
from transformers import Trainer, Seq2SeqTrainingArguments  # set_seed
from transformers.trainer_callback import (
    EarlyStoppingCallback,
    TrainerCallback,
    TrainerState,
    TrainerControl,
)
from config import DATA_CONFIG, TRAIN_CONFIG, SPECIAL_TOKENS
from data import ReactionDataset, set_seed, seed_worker
from model import RxnPred

EC_POS_VOCAB_PATH = "../data/mappings/ec_position_wise_labels.json"
EC2METS_PATH = "../data/mappings/ec3seqmets.json"

class BestCheckpointCallback(EarlyStoppingCallback):
    def __init__(self, model, save_path, metric_name="eval_loss"):
        super().__init__()
        self.model = model
        self.save_path = save_path
        self.metric_name = metric_name
        self.best_metric = np.inf
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

    def on_evaluate(
        self,
        args: Seq2SeqTrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict,
        **kwargs,
    ):
        if metrics is None:
            return
        current_metric = metrics.get(self.metric_name)
        if current_metric is None:
            return

        if current_metric < self.best_metric:
            self.best_metric = current_metric
            torch.save(self.model.state_dict(), self.save_path)
            print(f"New best model saved with {self.metric_name}: {self.best_metric}")


class EpochCheckpointCallback(TrainerCallback):
    def __init__(self, model, save_dir, name, every_n_epochs=1):
        self.model = model
        self.save_dir = save_dir
        self.name = name
        self.every_n_epochs = every_n_epochs
        os.makedirs(save_dir, exist_ok=True)

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch = int(math.floor(state.epoch))
        if epoch % self.every_n_epochs != 0:
            path = os.path.join(self.save_dir, f"{self.name}_epoch{epoch}.pth")
        else:
            path = os.path.join(self.save_dir, f"{self.name}.pth")


        torch.save(self.model.state_dict(), path)
        print(f"Saved checkpoint at epoch {epoch} -> {path}")


class RxnTrainer(Trainer):
    def __init__(
        self,
        *args,
        train_sampler=None,
        dataloader_generator=None,
        generation_eval_every=5,
        lr_emb_multiplier=0.1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.train_sampler = train_sampler
        self.dataloader_generator = dataloader_generator
        self.generation_eval_every = generation_eval_every
        self.lr_emb_multiplier = lr_emb_multiplier
    def get_train_dataloader(self):
        if self.train_sampler is not None:
            return DataLoader(
                self.train_dataset,
                batch_size=self.args.per_device_train_batch_size,
                sampler=self.train_sampler,
                collate_fn=self.data_collator,
                drop_last=self.args.dataloader_drop_last,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=self.args.dataloader_pin_memory,
                prefetch_factor=self.args.dataloader_prefetch_factor,
                persistent_workers=(self.args.dataloader_num_workers > 0),
                worker_init_fn=seed_worker,
            )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs.loss
        if (
            self.state.global_step > 0
            and self.state.global_step % self.args.logging_steps == 0
        ):


            self.log(
                {
                    "loss": outputs["loss"].detach(),
                }
            )
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            outputs = model(**inputs)
            loss = outputs.loss

            epoch = int(self.state.epoch)
            do_generation_eval = epoch > 0 and epoch % self.generation_eval_every == 0
            if prediction_loss_only or not do_generation_eval:
                return (loss, None, None)
            filter_tokens = TRAIN_CONFIG.get("filter_tokens", False)

            predicted_ids, attention_mask, scores, ec_preds, attn, cross_attn = (
                model.predict(
                    inputs["emb"],
                    inputs["emb_mask"],
                    max_length=TRAIN_CONFIG["max_generation_length"],
                    filter_tokens=filter_tokens,
                )
            )
        reaction = model.decode_reactions(predicted_ids[0])

        max_length = TRAIN_CONFIG["max_reaction_length"]
        predicted_ids = predicted_ids[:, 0, :]

        pad_id = SPECIAL_TOKENS["<PAD>"]
        cur_len = predicted_ids.size(1)

        if cur_len < max_length:
            pad = torch.full(
                (predicted_ids.size(0), max_length - cur_len),
                pad_id,
                dtype=predicted_ids.dtype,
                device=predicted_ids.device,
            )

        predicted_ids = torch.cat([predicted_ids, pad], dim=1)
        print(f"Example prediction: {reaction[0]} | EC pred: {ec_preds[0]}")
        return (loss, predicted_ids, inputs["labels"])
        # TODO improve it later

    def create_optimizer(self):
        if self.optimizer is not None:
            return

        model = self.model

        # Chemberta embeddings different lr
        emb_params = list(model.embedding.parameters())
        emb_param_ids = {id(p) for p in emb_params}
        base_params = [
            p
            for p in model.parameters()
            if p.requires_grad and id(p) not in emb_param_ids
        ]

        self.optimizer = AdamW(
            [
                {
                    "params": base_params,
                    "lr": self.args.learning_rate,
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": emb_params,
                    "lr": self.args.learning_rate * self.lr_emb_multiplier,
                    "weight_decay": 0.0,
                },
            ],
            betas=(0.9, 0.999),
            eps=1e-8,
        )
def find_misaligned_ids(dfs, protein_embeddings_path, struct_embeddings_path,
                        entry_col="Entry original", esm_layer=12, verbose=True):
    """Return ids whose ESM-2 and ESM-IF1 embeddings disagree in residue count."""
    seq_dir, struct_dir = Path(protein_embeddings_path), Path(struct_embeddings_path)

    ids = pd.unique(pd.concat([df[entry_col] for df in dfs], ignore_index=True))

    def _len(obj):
        # ESM dumps are sometimes {"representations": {layer: tensor}} or {layer: tensor}
        if isinstance(obj, dict):
            obj = obj.get("representations", obj)
            obj = obj[esm_layer] if esm_layer in obj else next(iter(obj.values()))
        t = torch.as_tensor(obj)
        return int(t[0].shape[0] if t.dim() == 3 else t.shape[0])

    bad = []
    for pid in ids:
        sp, tp = seq_dir / f"{pid}.pt", struct_dir / f"{pid}.pt"
        if not (sp.exists() and tp.exists()):
            bad.append(pid)
            if verbose: print(f"  {pid}: missing embedding file")
            continue
        try:
            ls = _len(torch.load(sp, map_location="cpu"))
            lt = _len(torch.load(tp, map_location="cpu"))
            if ls != lt:
                bad.append(pid)
                if verbose: print(f"  {pid}: seq={ls} struct={lt} delta={ls - lt}")
        except Exception as e:
            bad.append(pid)
            if verbose: print(f"  {pid}: unreadable — {type(e).__name__}: {e}")

    print(f"{len(bad)} misaligned/unreadable ids out of {len(ids)} unique entries")
    return set(bad)

def train(
    train_path: str,
    val_path: str,
    combine_train_val: bool,
    vocab_path: str,
    ec_vocab_path: str,
    protein_embeddings_path: str,
    struct_embeddings_path: str,
    output_dir: str,
    vocab_size: int,
    init_embeds_path: str = None,
    batch_size: int = 32,
    num_epochs: int = 10,
    learning_rate: float = 5e-5,
    warmup_ratio: float = 0.1,
    warmup_steps: int = 1000,
    eval_steps: int = 1000,
    save_steps: int = 1000,
    gradient_accumulation_steps: int = 4,
    max_grad_norm: float = 1.0,
    weight_decay: float = 0.01,
    label_smoothing: float = 0.1,
    unfreeze_embeddings_epoch: int = -1,
    num_workers: int = 0,
    prefetch_factor: int = 2,
    pin_memory: bool = True,
    seed: int = 42,
    run_name: str = "run",
    dropout: float = 0.1,
        freeze_metabolite_embeddings:bool=True,

    lr_emb_multiplier: float = 0.1,
    lambda_ec: float = 1.0,
    generation_eval_every: int = 5,
    cosine_cycles: int = 1,
    gpu_id: int = 0,
    use_struct: bool = False,
) -> None:
    
    
    # Set random seed for reproducibility
    set_seed(seed)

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
        "dropout": dropout, 
        "label_smoothing": label_smoothing, 
        "add_final_layer_norm": TRAIN_CONFIG["add_final_layer_norm"],
        "attn_implementation": TRAIN_CONFIG["attn_implementation"],
        "max_protein_length": DATA_CONFIG["seq_len"],
        "max_reaction_length": TRAIN_CONFIG["max_reaction_length"],
        "aux_weight": TRAIN_CONFIG.get("aux_weight", 1.0),
        "decoder_weight": TRAIN_CONFIG.get("decoder_weight", 1.0),
        "lambda_ec": lambda_ec, 
    }

    g = torch.Generator()
    g.manual_seed(seed)

    model = RxnPred(
        vocab_size=vocab_size,
        ec_vocab_size=len(ec_vocab),
        vocab=vocab,
        ec_vocab=ec_vocab,
        ec_pos_vocab=ec_pos_vocab,
        device="cuda",   
        ec2mets=ec2mets,
        init_embeds=init_embeds_path,
        freeze_metabolite_embeddings=freeze_metabolite_embeddings,
        use_struct=use_struct,
        **model_config,
    )
    available_struct_ids = {p.stem for p in Path(struct_embeddings_path).glob("*.pt")}
    entry_col = "Entry original"
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    print(f"Train and val data sizes: {train_df.shape} and {val_df.shape} respectively..")
    train_df = train_df[train_df[entry_col].isin(available_struct_ids)].reset_index(drop=True)
    val_df = val_df[val_df[entry_col].isin(available_struct_ids)].reset_index(drop=True)
    print(f"After filtering for available structure embeddings: {len(train_df)} train samples, {len(val_df)} val samples")
    # if use_struct:
    #         print("Checking seq/struct embedding alignment...")
    #         bad_ids = find_misaligned_ids(
    #             [train_df, val_df],
    #             protein_embeddings_path,
    #             struct_embeddings_path,
    #             entry_col=entry_col,
    #             esm_layer=TRAIN_CONFIG.get("esm_layer", 12),
    #         )
    #         train_df = train_df[~train_df[entry_col].isin(bad_ids)].reset_index(drop=True)
    #         val_df   = val_df[~val_df[entry_col].isin(bad_ids)].reset_index(drop=True)
    #         print(f"After alignment filter: {len(train_df)} train, {len(val_df)} val samples")

    if combine_train_val:
        print("Combining train and val datasets for training..")
        train_df = pd.concat([train_df, val_df]).reset_index(drop=True)
        print(f"Combined dataset size: {len(train_df)} samples")
    
    train_dataset = ReactionDataset(
        data=train_df,
        vocab=vocab,
        ec_vocab=ec_vocab,
        ec_pos_vocab=ec_pos_vocab,
        load_embeddings_path=protein_embeddings_path,
        struct_embeddings_path=struct_embeddings_path,
        max_reaction_length=TRAIN_CONFIG["max_reaction_length"],
        seq_col=DATA_CONFIG.get("seq_col", "Sequence_variant"),
        smiles_col=DATA_CONFIG.get("smiles_col", "rxnsmiles_ordered"),
        ec_col=DATA_CONFIG.get("ec_col", "EC 3digits"),
        esm_layer=TRAIN_CONFIG.get("esm_layer", 12),
        use_struct=use_struct
    )
    val_dataset = None
    if not combine_train_val:
        val_dataset = ReactionDataset(
            data=val_df,
            vocab=vocab,
            ec_vocab=ec_vocab,
            ec_pos_vocab=ec_pos_vocab,
            load_embeddings_path=protein_embeddings_path,
            struct_embeddings_path=struct_embeddings_path,
            max_reaction_length=TRAIN_CONFIG["max_reaction_length"],
            seq_col=DATA_CONFIG.get("seq_col", "Sequence_variant"),
            smiles_col=DATA_CONFIG.get("smiles_col", "rxnsmiles_ordered"),
            ec_col=DATA_CONFIG.get("ec_col", "EC 3digits"),
            esm_layer=TRAIN_CONFIG.get("esm_layer", 12),
            use_struct=use_struct
        )
    if use_struct:
        print("Using structural embeddings in the model.")
    else:
        print("Not using structural embeddings in the model.")
    # weighted sampler — upweight rare reactions
    train_smiles = [
        item[DATA_CONFIG.get("smiles_col", "rxnsmiles_ordered")]
        for item in train_dataset.data_records
    ]

    counts = pd.Series(train_smiles).value_counts()
    sample_weights = [1.0 / counts[s] for s in train_smiles]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
        generator=g,
    )

    eval_strategy = "no" if combine_train_val else "epoch"

    training_args = dict(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=int(batch_size/2),
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
        gradient_accumulation_steps=gradient_accumulation_steps,
        fp16=False, 
        bf16=True,
        label_smoothing_factor=label_smoothing, #0.0,
        warmup_ratio=warmup_ratio,
        warmup_steps=0, #warmup_steps,
        lr_scheduler_type="cosine_with_restarts",
        lr_scheduler_kwargs={"num_cycles": cosine_cycles},
        logging_dir=f"{output_dir}/logs",
        logging_steps=100,
        eval_strategy=eval_strategy,
        save_strategy="no",
        load_best_model_at_end=False,
        metric_for_best_model="eval_loss",
        report_to="wandb",
        dataloader_num_workers=num_workers,
        dataloader_pin_memory=pin_memory,
        remove_unused_columns=False,
        prediction_loss_only=False,
        no_cuda=False,
        local_rank=-1,
    )
    if num_workers > 0:
        training_args["dataloader_prefetch_factor"] = prefetch_factor

    training_args = Seq2SeqTrainingArguments(**training_args)

    # fully resolved experiment config
    full_config = {
        "timestamp": datetime.now().isoformat(),
        "run_name": run_name,
        # data config
        "DATA_CONFIG": DATA_CONFIG,
        # original train config
        "TRAIN_CONFIG": TRAIN_CONFIG,
        # resolved runtime args passed into train()
        "runtime": {
            "train_path": train_path,
            "val_path": val_path,
            "combine_train_val": combine_train_val,
            "vocab_path": vocab_path,
            "ec_vocab_path": ec_vocab_path,
            "protein_embeddings_path": protein_embeddings_path,
            "struct_embeddings_path": struct_embeddings_path,
            "output_dir": output_dir,
            "vocab_size": vocab_size,
            "init_embeds_path": init_embeds_path,
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "learning_rate": learning_rate,
            "warmup_ratio": warmup_ratio,
            "warmup_steps": warmup_steps,
            "eval_steps": eval_steps,
            "save_steps": save_steps,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "max_grad_norm": max_grad_norm,
            "weight_decay": weight_decay,
            "label_smoothing": label_smoothing,
            "unfreeze_embeddings_epoch": unfreeze_embeddings_epoch,
            "num_workers": num_workers,
            "prefetch_factor": prefetch_factor,
            "pin_memory": pin_memory,
            "seed": seed,
        },
        # actual model hyperparameters used
        "model_config": model_config,
        # resolved HF trainer args
        "training_args": training_args.to_dict(),
        # explicitly record special tokens
        "SPECIAL_TOKENS": SPECIAL_TOKENS,
        # additional implicit values used in code
        "derived": {
            "filter_tokens": TRAIN_CONFIG.get("filter_tokens", False),
            "generation_eval_every": TRAIN_CONFIG.get("generation_eval_every", 1),
            "sampler": "WeightedRandomSampler",
            "optimizer": "AdamW",
            "scheduler": "cosine_with_restarts",
            "fp16": True,
        },
    }

    wandb.init(
        project="rxn_pred",
        name=run_name,
        config={**model_config, "batch_size": batch_size, "lr": learning_rate},
        mode="online",
    )
    config_save_path = os.path.join(
        output_dir,
        "models",
        f"{run_name}_config.json",
    )

    os.makedirs(os.path.dirname(config_save_path), exist_ok=True)

    with open(config_save_path, "w") as f:
        json.dump(full_config, f, indent=2)

    print(f"Saved full config -> {config_save_path}")

    best_model_path = os.path.join(output_dir, "models", f"{run_name}.pth")

    if combine_train_val:
        callbacks = [
            EpochCheckpointCallback(
                model=model,
                save_dir=os.path.join(output_dir, "models"),
                name=run_name,
                every_n_epochs=5,
            ),
        ]
    else:
        callbacks = [
            BestCheckpointCallback(model=model, save_path=best_model_path),
            EarlyStoppingCallback(
                early_stopping_patience=5, early_stopping_threshold=1e-5
            ),
        ]

    def compute_metrics(eval_pred):
        predicted_ids, labels = eval_pred
        reactions = []
        true_reactions = []
        print(f"Predicted IDs: {predicted_ids[0][:20]} | True IDs: {labels[0][:20]}")

        for i in range(predicted_ids.shape[0]):
            reactions.append(model.decode_reactions([predicted_ids[i]])[0])
            true_reactions.append(model.decode_reactions([labels[i]])[0])

        reactions = list(split_order(r, canonicalize=False) for r in reactions)
        true_reactions = list(
            split_order(r, canonicalize=False) for r in true_reactions
        )
        print(f"Predicted: {reactions[0]} | True: {true_reactions[0]}")
        lacc, lavg, lcount, l_noerror = monofunctional_rxn_accuracy(
            reactions, true_reactions, metric="levenshtein", threshold=1.0
        ).values()
        tacc, tavg, tcount, t_noerror = monofunctional_rxn_accuracy(
            reactions, true_reactions, metric="tanimoto", threshold=1.0
        ).values()
        racc, ravg, rcount, r_noerror = monofunctional_rxn_accuracy(
            reactions, true_reactions, metric="rxnfp", threshold=1.0
        ).values()
        balances = [chemical_balance(s) for s in reactions]
        true_balances = [chemical_balance(s) for s in true_reactions]
        print(lacc, balances[0], lavg, tacc, tavg, racc, ravg)
        balance_frac = sum(balances) / len(balances)
        true_balance_frac = sum(true_balances) / len(true_balances)
        results = {
            "Levenshtein Accuracy": lacc,
            "Levenshtein Avg": lavg,
            "Levenshtein No Error %": l_noerror,
            "Tanimoto Accuracy": tacc,
            "Tanimoto Avg": tavg,
            "Tanimoto No Error %": t_noerror,
            "RxnFP Accuracy": racc,
            "RxnFP Avg": ravg,
            "RxnFP No Error %": r_noerror,
            "Balance %": balance_frac,
            "True Balance %": true_balance_frac,
        }
        return results

        # TODO implement actual metrics later

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=train_dataset.collate_fn,
        callbacks=callbacks,
        train_sampler=sampler,
        compute_metrics=compute_metrics,
        generation_eval_every=generation_eval_every,
        dataloader_generator=g,
        lr_emb_multiplier=lr_emb_multiplier,
    )
    if not combine_train_val:
        trainer_kwargs["eval_dataset"] = val_dataset

    trainer = RxnTrainer(**trainer_kwargs)
    trainer.train()

    print(f"Training complete. Best model → {best_model_path}")
    wandb.finish()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train RxnPred model")

    # Data
    parser.add_argument("--train_path", default=TRAIN_CONFIG.get("train_path"))
    parser.add_argument("--val_path", default=TRAIN_CONFIG.get("val_path"))
    parser.add_argument("--combine_train_val", action="store_true")
    parser.add_argument("--vocab_path", default=DATA_CONFIG.get("vocab_path"))
    parser.add_argument("--ec_vocab_path", default=DATA_CONFIG.get("ec_vocab_path"))
    parser.add_argument(
        "--protein_embeddings_path", default=DATA_CONFIG.get("protein_embed_path")
    )
    parser.add_argument("--struct_embeddings_path", default=DATA_CONFIG.get("structure_embed_path"))
    parser.add_argument("--output_dir", default=TRAIN_CONFIG.get("output_dir"))
    parser.add_argument("--vocab_size", type=int, default=DATA_CONFIG["vocab_size"])
    parser.add_argument("--init_embeds", default=TRAIN_CONFIG["init_embeds"])

    # Training
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--batch_size", type=int, default=TRAIN_CONFIG["batch_size"])
    parser.add_argument("--num_epochs", type=int, default=TRAIN_CONFIG["num_epochs"])
    parser.add_argument(
        "--learning_rate", type=float, default=TRAIN_CONFIG["learning_rate"]
    )
    parser.add_argument("--warmup_ratio", type=float, default=0.0)
    parser.add_argument(
        "--warmup_steps", type=int, default=TRAIN_CONFIG.get("warmup_steps", 0)
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=TRAIN_CONFIG["gradient_accumulation_steps"],
    )
    parser.add_argument("--freeze_metabolite_embeddings", type=bool, default=TRAIN_CONFIG.get("freeze_metabolite_embeddings", True))
    parser.add_argument("--cosine_cycles", type=int, default=TRAIN_CONFIG.get("cosine_cycles", 1))
    parser.add_argument("--dropout", type=float, default=TRAIN_CONFIG.get("dropout", 0.1))
    parser.add_argument("--lr_emb_multiplier", type=float, default=TRAIN_CONFIG.get("lr_emb_multiplier", 0.1))
    parser.add_argument("--lambda_ec", type=float, default=TRAIN_CONFIG.get("lambda_ec", 1))    
    parser.add_argument("--label_smoothing", type=float, default=TRAIN_CONFIG.get("label_smoothing", 0.1))
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--weight_decay", type=float, default=TRAIN_CONFIG.get("weight_decay", 0.01))

    # DataLoader
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=True, help="Whether to pin memory in the DataLoader, --no-pin_memory to disable.")
    parser.add_argument("--prefetch_factor", type=int, default=2)

    # Logging
    parser.add_argument("--run_name", default="run")
    parser.add_argument("--gpu_id", type=int, default=0)

    # Prediction
    parser.add_argument(
        "--generation_eval_every",
        type=int,
        default=TRAIN_CONFIG.get("generation_eval_every", 5),
    )
    parser.add_argument("--use_struct", action=argparse.BooleanOptionalAction, default=True, help="Whether to use structural embeddings in the model, --no-use_struct to disable.")
    args = parser.parse_args()

    train(
        train_path=args.train_path,
        val_path=args.val_path,
        combine_train_val=args.combine_train_val,
        vocab_path=args.vocab_path,
        ec_vocab_path=args.ec_vocab_path,
        protein_embeddings_path=args.protein_embeddings_path,
        struct_embeddings_path=args.struct_embeddings_path,
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
        init_embeds_path=args.init_embeds,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        warmup_steps=args.warmup_steps,
        label_smoothing=args.label_smoothing,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_grad_norm=args.max_grad_norm,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        run_name=args.run_name,
        dropout=args.dropout,
        lr_emb_multiplier=args.lr_emb_multiplier,
        freeze_metabolite_embeddings=args.freeze_metabolite_embeddings, 

        lambda_ec=args.lambda_ec,
        seed=args.seed,
        generation_eval_every=args.generation_eval_every,
        cosine_cycles=args.cosine_cycles,
        gpu_id=args.gpu_id,
        use_struct=args.use_struct

    )
