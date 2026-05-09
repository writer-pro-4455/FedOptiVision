"""
train_federated.py
Main federated training entry point for FedOptiVision.

Implements the full FedOptiVision federated continual learning protocol
(Table 5 in the paper), including:
  - FedAvg aggregation with differential privacy (DP-SGD)
  - EWC continual learning at each local node
  - Domain-Adaptive Normalization (local, not aggregated)
  - Modality-specific gradient clipping
  - Incremental disease class expansion rounds

Usage:
    python train_federated.py --config config/default_config.yaml

    # Override specific params:
    python train_federated.py --config config/default_config.yaml \
        --num_nodes 10 --rounds 100 --noise_multiplier 1.1
"""

import argparse
import copy
import os
import random
import yaml
import torch
import numpy as np
from torch.optim import AdamW
from torch.optim.lr_scheduler import CyclicLR
from tqdm import tqdm
from typing import Dict, List

from models.fedoptivision import FedOptiVision
from models.ewc import EWC
from models.losses import FocalLossWithLabelSmoothing
from federated.aggregator import FedAvgAggregator
from federated.dp_sgd import clip_and_noise_gradients
from data.datasets import MultimodalDataset, get_dataloader, DISEASE_CLASSES
from scripts.evaluate import evaluate_node


def set_seed(seed: int = 42):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def build_node_dataloaders(cfg: dict) -> List[Dict]:
    """
    Build train/val DataLoaders for each federated node.
    Expects per-node CSV files at data/federated_splits/node_{k}_{split}.csv
    """
    node_loaders = []
    split_dir = os.path.join(cfg['data']['data_root'], 'federated_splits')
    K = cfg['federated']['num_nodes']

    for k in range(K):
        train_csv = os.path.join(split_dir, f'node_{k}_train.csv')
        val_csv = os.path.join(split_dir, f'node_{k}_val.csv')

        if not os.path.exists(train_csv):
            raise FileNotFoundError(
                f"Node {k} train CSV not found: {train_csv}\n"
                f"Run: python scripts/create_federated_split.py first."
            )

        train_ds = MultimodalDataset(
            data_root=cfg['data']['data_root'],
            csv_path=train_csv,
            disease_cols=DISEASE_CLASSES[:cfg['model']['num_classes']],
            train=True,
            image_size=cfg['data']['image_size'],
            seq_len=cfg['model']['slitlamp_sequence_length']
        )
        val_ds = MultimodalDataset(
            data_root=cfg['data']['data_root'],
            csv_path=val_csv,
            disease_cols=DISEASE_CLASSES[:cfg['model']['num_classes']],
            train=False,
            image_size=cfg['data']['image_size'],
            seq_len=cfg['model']['slitlamp_sequence_length']
        )

        train_loader = get_dataloader(
            train_ds, cfg['training']['batch_size_fundus'], train=True,
            num_workers=cfg['data']['num_workers']
        )
        val_loader = get_dataloader(
            val_ds, cfg['training']['batch_size_fundus'], train=False,
            num_workers=cfg['data']['num_workers']
        )

        node_loaders.append({
            'node_id': k,
            'train': train_loader,
            'val': val_loader,
            'n_samples': len(train_ds)
        })

    return node_loaders


def local_train(
    model: FedOptiVision,
    dataloader,
    criterion: FocalLossWithLabelSmoothing,
    optimizer: AdamW,
    scheduler: CyclicLR,
    ewc: EWC,
    cfg: dict,
    device: torch.device,
    use_dp: bool = True
) -> float:
    """
    Run E local training epochs at a single federated node.

    Returns:
        float: Average training loss for this round.
    """
    model.train()
    total_loss = 0.0
    n_batches = 0

    for epoch in range(cfg['federated']['local_epochs']):
        for batch in dataloader:
            fundus = batch.get('fundus')
            oct = batch.get('oct')
            slitlamp = batch.get('slitlamp')
            labels = batch['labels'].to(device)

            if fundus is not None: fundus = fundus.to(device)
            if oct is not None: oct = oct.to(device)
            if slitlamp is not None: slitlamp = slitlamp.to(device)

            optimizer.zero_grad()

            # Forward pass
            output = model(fundus=fundus, oct=oct, slitlamp=slitlamp)
            logits = output['logits']

            # Focal loss + EWC regularization (eq. 17)
            task_loss = criterion(logits, labels)
            ewc_loss = ewc.ewc_loss(model)
            loss = task_loss + ewc_loss

            loss.backward()

            # Modality-specific DP gradient clipping and noise injection
            if use_dp:
                clip_and_noise_gradients(
                    model=model,
                    clipping_norms={
                        'fundus': cfg['privacy']['max_grad_norm_fundus'],
                        'oct': cfg['privacy']['max_grad_norm_oct'],
                        'slitlamp': cfg['privacy']['max_grad_norm_slitlamp'],
                        'default': 1.0
                    },
                    noise_multiplier=cfg['privacy']['noise_multiplier'],
                    device=str(device)
                )

            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def train_federated(cfg: dict):
    """
    Full federated training loop implementing Table 5 (FedOptiVision protocol).
    """
    set_seed(cfg['training']['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[FedOptiVision] Using device: {device}")

    os.makedirs(cfg['logging']['checkpoint_dir'], exist_ok=True)
    os.makedirs(cfg['logging']['results_dir'], exist_ok=True)

    # ── Step Init: Build global model ────────────────────────────────────────
    global_model = FedOptiVision(
        num_classes=cfg['model']['num_classes'],
        fundus_dim=cfg['model']['fundus_embedding_dim'],
        oct_dim=cfg['model']['oct_embedding_dim'],
        slitlamp_dim=cfg['model']['slitlamp_embedding_dim'],
        fusion_dim=cfg['model']['fusion_dim']
    ).to(device)

    aggregator = FedAvgAggregator(global_model.state_dict())
    node_loaders = build_node_dataloaders(cfg)
    criterion = FocalLossWithLabelSmoothing(
        gamma=cfg['training']['focal_gamma'],
        alpha=cfg['training']['focal_alpha'],
        smoothing=cfg['training']['label_smoothing']
    )

    # Per-node EWC instances and saved DAN parameters
    node_ewc = [EWC(global_model, lambda_=cfg['continual_learning']['ewc_lambda'],
                    device=str(device))
                for _ in range(cfg['federated']['num_nodes'])]
    node_dan_params = [None] * cfg['federated']['num_nodes']

    use_dp = cfg['privacy']['enable_dp']
    K = cfg['federated']['num_nodes']
    T = cfg['federated']['communication_rounds']

    print(f"[FedOptiVision] Starting federated training: "
          f"K={K} nodes, T={T} rounds, DP={'ON' if use_dp else 'OFF'}")

    # ── Steps 1–10: Federated Communication Rounds ───────────────────────────
    for round_t in range(1, T + 1):
        round_losses = []

        for k, node in enumerate(node_loaders):
            # Step 2: initialise local model from global
            local_model = copy.deepcopy(global_model)

            # Restore node-specific DAN parameters
            if node_dan_params[k] is not None:
                for name, module in local_model.named_modules():
                    if hasattr(module, 'load_local_params'):
                        dan_key = name
                        if dan_key in node_dan_params[k]:
                            module.load_local_params(node_dan_params[k][dan_key])

            local_model = local_model.to(device)

            optimizer = AdamW(
                local_model.parameters(),
                lr=cfg['training']['lr_max'],
                weight_decay=cfg['training']['weight_decay']
            )
            scheduler = CyclicLR(
                optimizer,
                base_lr=cfg['training']['lr_min'],
                max_lr=cfg['training']['lr_max'],
                mode=cfg['training']['lr_schedule'],
                cycle_momentum=False
            )

            # Step 4–5: local training with EWC + DP
            loss = local_train(
                model=local_model,
                dataloader=node['train'],
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                ewc=node_ewc[k],
                cfg=cfg,
                device=device,
                use_dp=use_dp
            )
            round_losses.append(loss)

            # Step 6: collect privacy-sanitized updates for aggregation
            fed_params = local_model.get_federated_params()
            aggregator.collect(node_id=k, params=fed_params,
                               n_samples=node['n_samples'])

            # Save node DAN params locally (not sent to server)
            current_dan = {}
            for name, module in local_model.named_modules():
                if hasattr(module, 'get_local_params'):
                    current_dan[name] = module.get_local_params()
            node_dan_params[k] = current_dan

        # Step 7–8: server aggregation + redistribute global model
        new_global_state = aggregator.aggregate()
        global_model.load_federated_params(new_global_state)

        # Steps 9–10: update EWC reference and Fisher for all nodes
        for k in range(K):
            node_ewc[k].update_reference(global_model)
            if round_t % 10 == 0:   # recompute Fisher every 10 rounds
                node_ewc[k].compute_fisher(
                    model=copy.deepcopy(global_model).to(device),
                    dataloader=node_loaders[k]['train'],
                    device=str(device),
                    sample_size=cfg['continual_learning']['fisher_sample_size']
                )

        avg_loss = np.mean(round_losses)
        if round_t % cfg['logging']['log_interval'] == 0:
            print(f"[Round {round_t:03d}/{T}] avg_loss={avg_loss:.4f}")

        # Save checkpoint
        if round_t % cfg['logging']['save_checkpoint_every'] == 0:
            ckpt_path = os.path.join(
                cfg['logging']['checkpoint_dir'], f'global_round_{round_t}.pt')
            torch.save({
                'round': round_t,
                'model_state': global_model.state_dict(),
                'config': cfg
            }, ckpt_path)
            print(f"[Round {round_t:03d}] Checkpoint saved: {ckpt_path}")

    print("[FedOptiVision] Training complete.")
    final_ckpt = os.path.join(cfg['logging']['checkpoint_dir'], 'final_model.pt')
    torch.save({'model_state': global_model.state_dict(), 'config': cfg},
               final_ckpt)
    print(f"Final model saved: {final_ckpt}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='FedOptiVision Federated Training')
    parser.add_argument('--config', type=str, default='config/default_config.yaml',
                        help='Path to configuration YAML file.')
    parser.add_argument('--num_nodes', type=int, default=None)
    parser.add_argument('--rounds', type=int, default=None)
    parser.add_argument('--noise_multiplier', type=float, default=None)
    parser.add_argument('--no_dp', action='store_true', help='Disable DP.')
    args = parser.parse_args()

    cfg = load_config(args.config)

    # CLI overrides
    if args.num_nodes: cfg['federated']['num_nodes'] = args.num_nodes
    if args.rounds: cfg['federated']['communication_rounds'] = args.rounds
    if args.noise_multiplier: cfg['privacy']['noise_multiplier'] = args.noise_multiplier
    if args.no_dp: cfg['privacy']['enable_dp'] = False

    train_federated(cfg)
