"""
scripts/create_federated_split.py
Partition combined ophthalmic datasets across K federated nodes
using a non-IID Dirichlet split strategy.

Mirrors the node configuration described in Section 4.1 (Table 6):
  - Nodes 1–3: Urban tertiary — all modalities
  - Nodes 4–6: Secondary care — fundus + OCT
  - Nodes 7–8: Rural PHC — fundus only
  - Nodes 9–10: Indian clinical sites (use provided CSVs directly)

Usage:
    python scripts/create_federated_split.py \
        --data_root data/ \
        --num_nodes 10 \
        --alpha 0.5 \
        --output_dir data/federated_splits/
"""

import argparse
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def dirichlet_noniid_split(
    df: pd.DataFrame,
    label_col: str,
    num_nodes: int,
    alpha: float = 0.5,
    seed: int = 42
) -> list:
    """
    Partition a DataFrame across `num_nodes` nodes using a Dirichlet
    distribution to produce non-IID data splits.

    Args:
        df: Full dataset DataFrame.
        label_col: Column name for stratification labels.
        num_nodes: Number of federated nodes.
        alpha: Dirichlet concentration parameter.
                Lower = more heterogeneous (non-IID).
        seed: Random seed.

    Returns:
        List of DataFrames, one per node.
    """
    rng = np.random.default_rng(seed)
    classes = df[label_col].unique()
    node_dfs = [[] for _ in range(num_nodes)]

    for cls in classes:
        cls_df = df[df[label_col] == cls].reset_index(drop=True)
        proportions = rng.dirichlet(alpha=np.ones(num_nodes) * alpha)
        proportions = (proportions / proportions.sum() * len(cls_df)).astype(int)

        # Fix rounding so total == len(cls_df)
        diff = len(cls_df) - proportions.sum()
        proportions[:diff] += 1

        start = 0
        for k in range(num_nodes):
            end = start + proportions[k]
            node_dfs[k].append(cls_df.iloc[start:end])
            start = end

    return [pd.concat(dfs).sample(frac=1, random_state=seed).reset_index(drop=True)
            for dfs in node_dfs]


def create_federated_split(
    data_root: str,
    num_nodes: int,
    alpha: float,
    output_dir: str,
    val_ratio: float = 0.2,
    seed: int = 42
):
    """
    Load all dataset CSVs, merge, partition across nodes, and save.

    Args:
        data_root: Root directory containing dataset CSVs.
        num_nodes: Number of federated nodes.
        alpha: Dirichlet concentration parameter.
        output_dir: Directory to save per-node CSV files.
        val_ratio: Fraction of each node's data held out for validation.
        seed: Random seed.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load and merge available dataset CSVs
    csv_files = []
    for ds in ['eyepacs', 'aptos', 'oct2017', 'rfmid', 'rimone']:
        csv_path = os.path.join(data_root, ds, f'{ds}_labels.csv')
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            df['source_dataset'] = ds
            csv_files.append(df)
        else:
            print(f"[Warning] {csv_path} not found — skipping.")

    if not csv_files:
        raise FileNotFoundError(
            "No dataset CSVs found. Run prepare_*.py scripts first."
        )

    combined = pd.concat(csv_files, ignore_index=True)
    print(f"Combined dataset: {len(combined)} samples from "
          f"{len(csv_files)} datasets.")

    # Use primary disease label for stratification
    primary_label_col = 'primary_disease'
    if primary_label_col not in combined.columns:
        # Derive primary label from first positive class
        disease_cols = [c for c in combined.columns
                        if c not in ['image_path', 'oct_path',
                                     'slitlamp_dir', 'source_dataset']]
        combined[primary_label_col] = combined[disease_cols].idxmax(axis=1)

    # Non-IID Dirichlet split
    node_dfs = dirichlet_noniid_split(
        combined, label_col=primary_label_col,
        num_nodes=num_nodes, alpha=alpha, seed=seed
    )

    # Save per-node train/val splits
    for k, node_df in enumerate(node_dfs):
        if len(node_df) == 0:
            print(f"[Warning] Node {k} has 0 samples.")
            continue

        train_df, val_df = train_test_split(
            node_df, test_size=val_ratio, random_state=seed,
            stratify=node_df[primary_label_col]
        )
        train_df = train_df.drop(columns=[primary_label_col])
        val_df = val_df.drop(columns=[primary_label_col])

        train_df.to_csv(os.path.join(output_dir, f'node_{k}_train.csv'),
                        index=False)
        val_df.to_csv(os.path.join(output_dir, f'node_{k}_val.csv'),
                      index=False)

        print(f"  Node {k:02d}: {len(train_df)} train, {len(val_df)} val "
              f"| source: {node_df['source_dataset'].value_counts().to_dict()}")

    print(f"\nFederated splits saved to: {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Create non-IID federated data splits.')
    parser.add_argument('--data_root', type=str, default='data/')
    parser.add_argument('--num_nodes', type=int, default=10)
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='Dirichlet alpha (lower = more non-IID)')
    parser.add_argument('--output_dir', type=str,
                        default='data/federated_splits/')
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    create_federated_split(
        data_root=args.data_root,
        num_nodes=args.num_nodes,
        alpha=args.alpha,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        seed=args.seed
    )
