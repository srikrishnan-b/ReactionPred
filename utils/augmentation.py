import random
import numpy as np
import math
import pandas as pd
from rdkit import Chem


def create_sequence_variant(sequence, seq_len):
    "Create a variant for the given sequence"
    if len(sequence) > seq_len:
        n_possible_starts = len(sequence) - (seq_len)
        start = random.randint(0, n_possible_starts)
        seq = sequence[start : start + seq_len]
    seq = sequence
    # Use CLEAN's strategy for creating variants (util.py in src)
    mu = 0.10
    sigma = 0.02
    mut_rate = np.random.normal(mu, sigma)
    n_masks = math.ceil(len(seq) * mut_rate)
    seq_list = list(seq)
    positions = random.sample(range(len(seq)), n_masks)
    for pos in positions:
        seq_list[pos] = "*"
    return "".join(seq_list)


def augment_low_frequency_reactions(df, min_frequency=10):
    """
    Augment dataset by duplicating sequences for reactions with frequency
    less than min_frequency until they reach min_frequency.
    """
    freq_series = df["Rhea ID"].value_counts()
    low_freq_rxns = freq_series[freq_series < min_frequency].index
    high_freq_rxns = freq_series[freq_series >= min_frequency].index
    print(f"Found {len(low_freq_rxns)} reactions with frequency < {min_frequency}")
    augmented_parts = []
    for rhea_id in low_freq_rxns:
        sub_df = df[df["Rhea ID"] == rhea_id]
        current_count = len(sub_df)
        needed = min_frequency - current_count

        if current_count == 1:
            extra_df = pd.concat([sub_df] * needed, ignore_index=True)
        else:
            extra_df = sub_df.sample(n=needed, replace=True, random_state=42)

        balanced_df = pd.concat([sub_df, extra_df], ignore_index=True)
        augmented_parts.append(balanced_df)

    high_freq_df = df[df["Rhea ID"].isin(high_freq_rxns)]
    if augmented_parts:
        low_freq_balanced_df = pd.concat(augmented_parts, ignore_index=True)
        augmented_df = pd.concat(
            [high_freq_df, low_freq_balanced_df], ignore_index=True
        )
    else:
        augmented_df = high_freq_df.copy()

    new_freq = augmented_df["Rhea ID"].value_counts()
    print(f"Augmentation complete. Total sequences: {len(augmented_df)}")
    print(f"Original min freq: {freq_series.min()}, max freq: {freq_series.max()}")
    print(f"New min freq: {new_freq.min()}, max freq: {new_freq.max()}")

    return augmented_df


def generate_sequence_variants(df, seq_len, logger):
    """
    Generate sequence variants for augmented entries as well as multifunctional enzymes.
    """
    logger.info("Generating sequence variants...")
    df = df.copy()
    df["Sequence_variant"] = df["Sequence"].apply(
        lambda x: create_sequence_variant(x, seq_len)
    )
    total_variants = len(df)
    unique_variants = df["Sequence_variant"].nunique()
    logger.info(f"Generated {total_variants} variants")
    logger.info(f"Unique variants: {unique_variants}")
    logger.info(f"Percentage unique: {100 * unique_variants / total_variants:.2f}%")

    if unique_variants < total_variants:
        duplicates = df[df.duplicated("Sequence_variant", keep=False)]
        logger.info(f"Number of entries with duplicates: {len(duplicates)}")
        if len(duplicates) > 0:
            short_seq_duplicates = duplicates[duplicates["Length"] <= 30]
            if len(short_seq_duplicates) > 0:
                logger.info(
                    "Note: Duplicates only occur in very short sequences (≤30 amino acids)"
                )

    # Adding s.no to duplicated entries
    df_grouped = df.groupby("Entry", as_index=False).cumcount()
    df.loc[df_grouped > 0, "Entry"] = (
        df.loc[df_grouped > 0, "Entry"]
        + "_"
        + (df_grouped[df_grouped > 0] + 1).astype(str)
    )

    logger.info(
        f"Number of unique Entry IDs after deduplication: {df['Entry'].nunique()}"
    )
    logger.info(f"Total number of entries: {len(df)}")

    return df


def split_data_using_clusters(data, mmseq2clusters):
    uni2cluster = dict(
        zip(mmseq2clusters["Cluster mem"], mmseq2clusters["Cluster rep"])
    )
    uni2id = dict(zip(mmseq2clusters["Cluster mem"], mmseq2clusters["Identity"]))
    uni2coverage = dict(zip(mmseq2clusters["Cluster mem"], mmseq2clusters["Coverage"]))

    data["Cluster"] = data["Entry"].map(uni2cluster)
    data["Identity"] = data["Entry"].map(uni2id)
    data["Coverage"] = data["Entry"].map(uni2coverage)

    cluster_sizes = data["Cluster"].value_counts()
    high = []
    high_c = []
    medium = []
    medium_c = []
    low = []
    low_c = []

    # Arbitrary thresholds for cluster sizes
    for key, val in cluster_sizes.items():
        if val < 2:
            low.append(key)
            low_c.append(val)
    for key, val in cluster_sizes.items():
        if val >= 12:
            high.append(key)
            high_c.append(val)
    for key, val in cluster_sizes.items():
        if val >= 2 and val < 12:
            medium.append(key)
            medium_c.append(val)

    high_df = data[data["Cluster"].isin(high)].copy()
    medium_df = data[data["Cluster"].isin(medium)].copy()
    low_df = data[data["Cluster"].isin(low)].copy()

    new_train_high = random.sample(high, int(0.8 * len(high)))
    new_valtest = set(high) - set(new_train_high)
    new_valid_high = random.sample(list(new_valtest), int(1 * len(new_valtest)))

    new_train_medium = random.sample(medium, int(0.8 * len(medium)))
    new_valtest = set(medium) - set(new_train_medium)
    new_valid_medium = random.sample(list(new_valtest), int(1 * len(new_valtest)))

    new_train_low = random.sample(low, int(0.8 * len(low)))
    new_valtest = set(low) - set(new_train_low)
    new_valid_low = random.sample(list(new_valtest), int(1 * len(new_valtest)))

    new_train = new_train_high + new_train_medium + new_train_low
    new_valid = new_valid_high + new_valid_medium + new_valid_low

    train_df = data[data["Cluster"].isin(new_train)].copy()
    valid_test_df = data[data["Cluster"].isin(new_valid)].copy()
    valid_df = valid_test_df.sample(
        frac=0.5, random_state=42
    )  # Split into validation and test
    test_df = valid_test_df.drop(valid_df.index)  # Remaining data for test set

    return train_df, valid_df, test_df


def save_dfs(train_df, valid_df, test_df, suffix):
    train_df.to_csv(f"../data/train{suffix}.csv", index=False)
    valid_df.to_csv(f"../data/val{suffix}.csv", index=False)
    test_df.to_csv(f"../data/test{suffix}.csv", index=False)


def get_canonical(smiles, mode="rdkit"):
    """Convert SMILES to canonical form using RDKit"""
    if mode == "rdkit":
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol, canonical=True)
    else:
        return smiles  # Return as is if RDKit fails or mode is different