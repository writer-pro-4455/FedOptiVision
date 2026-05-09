"""
scripts/evaluate.py  (also importable as evaluate.py from repo root)
Evaluation pipeline for FedOptiVision.

Computes: Accuracy, Macro-F1, AUC (macro OvR), mAP.
Supports per-node evaluation and federated cross-validation.

Usage:
    python evaluate.py --checkpoint checkpoints/final_model.pt \
                       --config config/default_config.yaml \
                       --node_id 0        # optional: evaluate specific node
"""

import argparse
import os
import yaml
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, average_precision_score
)
from tqdm import tqdm
from typing import Dict, Optional

from models.fedoptivision import FedOptiVision
from data.datasets import MultimodalDataset, get_dataloader, DISEASE_CLASSES


def evaluate_node(
    model: FedOptiVision,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Evaluate FedOptiVision on a single node's validation set.

    Args:
        model: FedOptiVision model (already on device).
        dataloader: Validation DataLoader.
        device: Computation device.
        threshold (float): Classification threshold for binary predictions.

    Returns:
        dict with keys: accuracy, f1_macro, auc, map
    """
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating', leave=False):
            fundus = batch.get('fundus')
            oct = batch.get('oct')
            slitlamp = batch.get('slitlamp')
            labels = batch['labels']

            if fundus is not None: fundus = fundus.to(device)
            if oct is not None: oct = oct.to(device)
            if slitlamp is not None: slitlamp = slitlamp.to(device)

            output = model(fundus=fundus, oct=oct, slitlamp=slitlamp)
            probs = output['logits'].cpu().numpy()

            all_probs.append(probs)
            all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs, axis=0)    # (N, C)
    all_labels = np.concatenate(all_labels, axis=0)  # (N, C)

    # Binary predictions using threshold
    preds = (all_probs >= threshold).astype(int)

    # Per-sample accuracy (all classes must match)
    accuracy = accuracy_score(all_labels, preds)

    # Macro-F1 (average over classes)
    f1 = f1_score(all_labels, preds, average='macro', zero_division=0)

    # Macro AUC (one-vs-rest)
    try:
        auc = roc_auc_score(all_labels, all_probs, average='macro',
                            multi_class='ovr')
    except ValueError:
        auc = float('nan')

    # Mean Average Precision (mAP)
    try:
        map_score = average_precision_score(all_labels, all_probs,
                                            average='macro')
    except ValueError:
        map_score = float('nan')

    return {
        'accuracy': accuracy * 100,
        'f1_macro': f1 * 100,
        'auc': auc * 100,
        'map': map_score * 100
    }


def evaluate_all_nodes(
    model: FedOptiVision,
    cfg: dict,
    device: torch.device,
    node_id: Optional[int] = None
) -> Dict:
    """
    Evaluate on all nodes (or a single node if node_id is specified).

    Args:
        model: Global FedOptiVision model.
        cfg: Configuration dict.
        device: Computation device.
        node_id: If set, evaluate only this node.

    Returns:
        dict: Per-node and aggregate metrics.
    """
    split_dir = os.path.join(cfg['data']['data_root'], 'federated_splits')
    K = cfg['federated']['num_nodes']
    nodes = [node_id] if node_id is not None else list(range(K))

    results = {}
    agg_accuracy, agg_f1, agg_auc, agg_map = [], [], [], []

    for k in nodes:
        val_csv = os.path.join(split_dir, f'node_{k}_val.csv')
        if not os.path.exists(val_csv):
            print(f"[Warning] Node {k} val CSV not found, skipping.")
            continue

        val_ds = MultimodalDataset(
            data_root=cfg['data']['data_root'],
            csv_path=val_csv,
            disease_cols=DISEASE_CLASSES[:cfg['model']['num_classes']],
            train=False,
            image_size=cfg['data']['image_size'],
            seq_len=cfg['model']['slitlamp_sequence_length']
        )
        val_loader = get_dataloader(
            val_ds, cfg['training']['batch_size_fundus'], train=False,
            num_workers=cfg['data']['num_workers']
        )

        metrics = evaluate_node(model, val_loader, device)
        results[f'node_{k}'] = metrics

        agg_accuracy.append(metrics['accuracy'])
        agg_f1.append(metrics['f1_macro'])
        agg_auc.append(metrics['auc'])
        agg_map.append(metrics['map'])

        print(f"  Node {k:02d} | Acc={metrics['accuracy']:.2f}%  "
              f"F1={metrics['f1_macro']:.2f}%  "
              f"AUC={metrics['auc']:.2f}%  "
              f"mAP={metrics['map']:.2f}%")

    if len(agg_accuracy) > 0:
        results['aggregate'] = {
            'accuracy': np.mean(agg_accuracy),
            'f1_macro': np.mean(agg_f1),
            'auc': np.mean(agg_auc),
            'map': np.mean(agg_map)
        }
        agg = results['aggregate']
        print(f"\n  [Aggregate] Acc={agg['accuracy']:.2f}%  "
              f"F1={agg['f1_macro']:.2f}%  "
              f"AUC={agg['auc']:.2f}%  "
              f"mAP={agg['map']:.2f}%")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='FedOptiVision Evaluation')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (.pt file)')
    parser.add_argument('--config', type=str, default='config/default_config.yaml')
    parser.add_argument('--node_id', type=int, default=None,
                        help='Evaluate only this node (default: all nodes)')
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = FedOptiVision(
        num_classes=cfg['model']['num_classes'],
        fundus_dim=cfg['model']['fundus_embedding_dim'],
        oct_dim=cfg['model']['oct_embedding_dim'],
        slitlamp_dim=cfg['model']['slitlamp_embedding_dim'],
        fusion_dim=cfg['model']['fusion_dim']
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    print(f"Loaded checkpoint: {args.checkpoint}")

    print(f"\nEvaluating FedOptiVision on "
          f"{'all nodes' if args.node_id is None else f'node {args.node_id}'}:\n")

    results = evaluate_all_nodes(model, cfg, device, node_id=args.node_id)
