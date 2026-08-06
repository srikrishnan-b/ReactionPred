import argparse
import os
import torch
import pandas as pd
import esm
from pathlib import Path
from tqdm import tqdm
from esm.inverse_folding.util import CoordBatchConverter


def find_pdb(pdb_dir: str, uniprot_id: str) -> str | None:
    for f in Path(pdb_dir).glob(f"{uniprot_id}.pdb"):
        return str(f)
    return None

def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    model = model.eval()
    if args.device != "cpu":
        model = model.to(args.device)

    df = pd.read_csv(args.csv)
    uniprot_ids = df["Entry original"].dropna().unique().tolist()
    print(f"Total proteins: {len(uniprot_ids)}")

    missing, failed, done = [], [], 0

    for uid in tqdm(uniprot_ids, desc="Generating embeddings"):
        out_path = os.path.join(args.out_dir, f"{uid}.pt")
        if os.path.exists(out_path) and not args.overwrite:
            done += 1
            continue

        pdb_path = find_pdb(args.pdb_dir, uid)
        if pdb_path is None:
            missing.append(uid)
            continue

        device = args.device
        try:
            structure = esm.inverse_folding.util.load_structure(pdb_path, args.chain_id)
            coords, native_seq = esm.inverse_folding.util.extract_coords_from_structure(structure)

            batch_converter = CoordBatchConverter(alphabet)
            batch = [(coords, None, native_seq)]
            coords_t, confidence, _, _, padding_mask = batch_converter(batch, device=device)

            with torch.no_grad():
                encoder_out = model.encoder.forward(
                    coords_t, padding_mask, confidence, return_all_hiddens=False
                )
                rep = encoder_out["encoder_out"][0][1:-1, 0]
                rep_fp16 = rep.detach().cpu().half()

            torch.save({"embedding": rep_fp16, "sequence": native_seq}, out_path)
            done += 1



        except Exception as e:
            failed.append((uid, str(e)))
            continue

    print(f"\nDone: {done} | Missing PDB: {len(missing)} | Failed: {len(failed)}")
    if missing:
        print(f"Missing PDBs (first 10): {missing[:10]}")
    if failed:
        print(f"Failed (first 10):")
        for uid, err in failed[:10]:
            print(f"  {uid}: {err}")

    # Save logs
    if missing or failed:
        log = {"missing": missing, "failed": [{u: e} for u, e in failed]}
        torch.save(log, os.path.join(args.out_dir, "_errors.pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="CSV with 'entry' column of UniProt IDs")
    p.add_argument("--pdb_dir", required=True, help="Dir with *.pdb files")
    p.add_argument("--out_dir", default="esmif_embeddings")
    p.add_argument("--chain_id", default="A", help="Chain ID to extract (default A for AlphaFold)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    main(args)