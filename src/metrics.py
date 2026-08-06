from rdkit.Chem import rdFingerprintGenerator, DataStructs, rdChemReactions
from rdkit import Chem
import numpy as np
import Levenshtein
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import precision_recall_fscore_support
import sacrebleu


def level(ec, l):
    return ".".join(ec.split(".")[:l])


def truncate_labels(label_list, ec_level):
    return [level(l, ec_level) for l in label_list] if label_list else []


def get_canonical(smiles, mode="rdkit"):
    """Convert SMILES to canonical form using RDKit"""
    try:
        if mode == "rdkit":
            mol = Chem.MolFromSmiles(smiles)
            return Chem.MolToSmiles(mol, canonical=True)
    except:
        print(f"RDKit failed to canonicalize SMILES: {smiles}")
        return smiles  
    else:
        return smiles  


def split_reaction(smiles):
    reactants, products = smiles.split(">>")
    reactant_mets = reactants.split(".")
    product_mets = products.split(".")
    return reactant_mets, product_mets


canonical_cache = {}
def split_order(smiles, canonicalize=False):
    """Split reaction into reactants and products and sort then alphabetically"""
    global canonical_cache
    try:
        reactants, products = smiles.split(">>")
        reactant_mets = reactants.split(".")
        product_mets = products.split(".")
    except:
        print(f"Failed to split reaction SMILES: {smiles}")
        return smiles  
    if canonicalize:
        for i, reactant in enumerate(reactant_mets):
            if reactant not in canonical_cache:
                canonical_cache[reactant] = get_canonical(reactant)
            reactant_mets[i] = canonical_cache[reactant]
        for i, product in enumerate(product_mets):
            if product not in canonical_cache:
                canonical_cache[product] = get_canonical(product)
            product_mets[i] = canonical_cache[product]

    return ".".join(sorted(reactant_mets)) + ">>" + ".".join(sorted(product_mets))


def met_accuracy(smiles1, smiles2: str):
    """
    smiles2: groundtruth
    """
    try:
        reactants1, products1 = split_order(smiles1)
        reactants2, products2 = split_order(smiles2)
        reactants_sim = np.sum([r1 == r2 for r1, r2 in zip(reactants1, reactants2)])
        products_sim = np.sum([p1 == p2 for p1, p2 in zip(products1, products2)])
        total = reactants_sim + products_sim
        return total / len(reactants2 + products2)
    except:
        return False


def length_ratio(smiles1, smiles2):
    reactants1, products1 = split_order(smiles1)
    reactants2, products2 = split_order(smiles2)
    return {
        "reactants": len(reactants1) / len(reactants2),
        "products": len(products1) / len(products2),
        "reaction": len(reactants1 + products1) / len(reactants2 + products2),
    }


def validity(smiles):
    try:
        valid = []
        reactants, products = smiles.split(">>")[0].split("."), smiles.split(">>")[
            1
        ].split(".")
        total = len(reactants) + len(products)
        for reactant in reactants:
            molecule = Chem.MolFromSmiles(reactant)
            if molecule is not None:
                valid.append(molecule)
        for product in products:
            molecule = Chem.MolFromSmiles(product)
            if molecule is not None:
                valid.append(molecule)
        return len(valid) / total

    except:
        return False


fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
def tanimoto_similarity(smiles1, smiles2):
    try:
        mol1 = Chem.MolFromSmiles(smiles1)
        mol2 = Chem.MolFromSmiles(smiles2)
        fp1 = fpgen.GetFingerprint(mol1)
        fp2 = fpgen.GetFingerprint(mol2)
        return DataStructs.TanimotoSimilarity(fp1, fp2)
    except:
        return False


def reaction_similarity(smiles1, smiles2):
    try:
        reactants1, products1 = smiles1.split(">>")[0].split("."), smiles1.split(">>")[
            1
        ].split(".")
        reactants2, products2 = smiles2.split(">>")[0].split("."), smiles2.split(">>")[
            1
        ].split(".")
        reactants_sim = [
            tanimoto_similarity(r1, r2) for r1, r2 in zip(reactants1, reactants2)
        ]
        products_sim = [
            tanimoto_similarity(p1, p2) for p1, p2 in zip(products1, products2)
        ]
        total = reactants_sim + products_sim
        return np.mean(total)
    except:
        return False


def rxnpfp_similarity(smiles1, smiles2, structure=True):
    try:
        rxn1 = rdChemReactions.ReactionFromSmarts(smiles1, useSmiles=True)
        rxn2 = rdChemReactions.ReactionFromSmarts(smiles2, useSmiles=True)

        if structure:
            fp1 = rdChemReactions.CreateStructuralFingerprintForReaction(rxn1)
            fp2 = rdChemReactions.CreateStructuralFingerprintForReaction(rxn2)
            return DataStructs.cDataStructs.TanimotoSimilarity(fp1, fp2)

        else:
            fp1 = rdChemReactions.CreateDifferenceFingerprintForReaction(rxn1)
            fp2 = rdChemReactions.CreateDifferenceFingerprintForReaction(rxn2)
            return DataStructs.cDataStructs.TanimotoSimilarity(fp1, fp2)
    except:
        return False


def levenshtein_sim(p, t):
    try:
        return 1 - (Levenshtein.distance(p, t) / max(len(p), len(t)))
    except:
        return False


def chemical_balance(smiles1):
    def count_atoms(smiles_list):
        counts = {}
        charge = 0
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                raise ValueError(f"Invalid SMILES: {smi}")
            mol = Chem.AddHs(mol)
            for atom in mol.GetAtoms():
                symbol = atom.GetSymbol()
                counts[symbol] = counts.get(symbol, 0) + 1
                charge += atom.GetFormalCharge()
        return counts, charge

    try:
        reactants1, products1 = split_reaction(smiles1)
        rcounts, rcharge = count_atoms(reactants1)
        pcounts, pcharge = count_atoms(products1)

        all_keys = set(rcounts.keys()).union(set(pcounts.keys()))
        atom_balanced = all(
            rcounts.get(key, 0) == pcounts.get(key, 0) for key in all_keys
        )
        charge_balanced = rcharge == pcharge
        return atom_balanced and charge_balanced

    except:
        return False


def bleu_score(true, pred):
    # bleu = evaluate.load("bleu")
    # results = bleu.compute(predictions=pred, references=true)
    # return results
    refs_for_sacre = [list(x) for x in zip(*true)]
    bleu = sacrebleu.corpus_bleu(pred, refs_for_sacre)
    return bleu


def build_binary_matrices(true_col, pred_col, ec_level=4, row_mask=None):
    """
    Convert (true list-of-lists, pred list-of-lists) into binary matrices.
    row_mask: boolean array to keep/exclude rows.
    Returns: y_true, y_pred, label_list
    """
    if ec_level is not None:
        true_trunc = [truncate_labels(t, ec_level) for t in true_col]
        pred_trunc = [truncate_labels(p, ec_level) for p in pred_col]
    else:
        true_trunc = [t if t is not None else [] for t in true_col]
        pred_trunc = [p if p is not None else [] for p in pred_col]
    # Build EC vocabulary
    all_labels = sorted({lbl for sub in (true_trunc + pred_trunc) for lbl in sub})
    if len(all_labels) == 0:
        # Edge case: no labels
        n = sum(row_mask) if row_mask is not None else len(true_col)
        return np.zeros((n, 0), dtype=int), np.zeros((n, 0), dtype=int), []

    mlb = MultiLabelBinarizer(classes=all_labels)
    y_true_full = mlb.fit_transform(true_trunc)
    y_pred_full = mlb.transform(pred_trunc)

    if row_mask is None:
        return y_true_full, y_pred_full, mlb.classes_.tolist()
    else:
        mask = np.asarray(row_mask, dtype=bool)
        return y_true_full[mask], y_pred_full[mask], mlb.classes_.tolist()


def compute_metrics_matrix(y_true, y_pred, labels):
    """
    Return:
      per_label: dict[label → TP/FP/FN/TN/Precision/Recall/F1/Support]
      micro, macro, weighted averages
      subset_accuracy (exact-match multilabel accuracy)
    """
    if y_true.shape[0] == 0:
        per_label = {
            lbl: {
                "TP": 0,
                "FP": 0,
                "FN": 0,
                "TN": 0,
                "Precision": 0.0,
                "Recall": 0.0,
                "F1": 0.0,
                "Support": 0,
            }
            for lbl in labels
        }
        empty = {"Precision": 0.0, "Recall": 0.0, "F1": 0.0}
        return per_label, empty, empty, empty, 0.0

    # Confusions per label
    tp = np.logical_and(y_pred == 1, y_true == 1).sum(axis=0)
    fp = np.logical_and(y_pred == 1, y_true == 0).sum(axis=0)
    fn = np.logical_and(y_pred == 0, y_true == 1).sum(axis=0)
    tn = np.logical_and(y_pred == 0, y_true == 0).sum(axis=0)
    support = y_true.sum(axis=0)

    per_label = {}
    for i, lbl in enumerate(labels):
        p = tp[i] / (tp[i] + fp[i]) if (tp[i] + fp[i]) > 0 else 0.0
        r = tp[i] / (tp[i] + fn[i]) if (tp[i] + fn[i]) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        per_label[lbl] = {
            "TP": int(tp[i]),
            "FP": int(fp[i]),
            "FN": int(fn[i]),
            "TN": int(tn[i]),
            "Precision": p,
            "Recall": r,
            "F1": f1,
            "Support": int(support[i]),
        }

    # micro/macro/weighted
    p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_weight, r_weight, f1_weight, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    micro = {
        "Precision": float(p_micro),
        "Recall": float(r_micro),
        "F1": float(f1_micro),
    }
    macro = {
        "Precision": float(p_macro),
        "Recall": float(r_macro),
        "F1": float(f1_macro),
    }
    weighted = {
        "Precision": float(p_weight),
        "Recall": float(r_weight),
        "F1": float(f1_weight),
    }

    subset_acc = np.all(y_true == y_pred, axis=1).mean()

    return per_label, micro, macro, weighted, subset_acc


def is_nonempty(p):
    """True if p is a non-empty list/tuple/set/string. False for None or empty."""
    if p is None:
        return False
    try:
        return len(p) > 0
    except Exception:
        return False


def evaluate_all(true_col, pred_col, ec_level=4, filter_mask=None):
    n_total = len(true_col)

    if filter_mask is None:
        base_mask = np.ones(n_total, dtype=bool)
    else:
        base_mask = np.asarray(filter_mask, bool)

    has_true = np.array([t is not None and len(t) > 0 for t in true_col], bool)
    combined_mask = base_mask & has_true
    y_true, y_pred, labels = build_binary_matrices(
        true_col, pred_col, ec_level=ec_level, row_mask=combined_mask
    )

    per_label, micro, macro, weighted, subset_acc = compute_metrics_matrix(
        y_true, y_pred, labels
    )

    return {
        "per_label": per_label,
        "micro": micro,
        "macro": macro,
        "weighted": weighted,
        "subset_accuracy": subset_acc,
        "n_labels": len(labels),
        "n_samples_evaluated": int(y_true.shape[0]),
        "n_total": int(n_total),
        "n_after_filter": int(combined_mask.sum()),
        "row_mask": combined_mask,
    }


def evaluate_mono_only(true_col, pred_col, ec_level=4, filter_mask=None):
    n_total = len(true_col)

    if filter_mask is None:
        base_mask = np.ones(n_total, dtype=bool)
    else:
        base_mask = np.asarray(filter_mask, bool)

    mono_mask = np.array([t is not None and len(t) == 1 for t in true_col], bool)
    combined_mask = base_mask & mono_mask


    y_true, y_pred, labels = build_binary_matrices(
        true_col, pred_col, ec_level=ec_level, row_mask=combined_mask
    )

    per_label, micro, macro, weighted, subset_acc = compute_metrics_matrix(
        y_true, y_pred, labels
    )

    return {
        "per_label": per_label,
        "micro": micro,
        "macro": macro,
        "weighted": weighted,
        "subset_accuracy": subset_acc,
        "n_labels": len(labels),
        "n_samples_evaluated": int(y_true.shape[0]),
        "n_total": int(n_total),
        "n_after_filter": int(combined_mask.sum()),
        "row_mask": combined_mask,
    }
