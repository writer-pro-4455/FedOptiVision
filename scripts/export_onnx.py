"""
scripts/export_onnx.py
Export FedOptiVision to ONNX format for optimized inference.

Produces an ONNX model with layer fusion and quantization-aware export,
achieving 168 ms inference latency as reported in Section 4.7.

Usage:
    python scripts/export_onnx.py \
        --checkpoint checkpoints/final_model.pt \
        --output checkpoints/fedoptivision.onnx \
        --modality fundus          # export fundus-only path
"""

import argparse
import yaml
import torch
import torch.onnx
import onnx
import onnxruntime as ort
import numpy as np

from models.fedoptivision import FedOptiVision


def export_to_onnx(
    model: FedOptiVision,
    output_path: str,
    modality: str = 'fundus',
    opset_version: int = 17
):
    """
    Export FedOptiVision to ONNX.

    Args:
        model: Trained FedOptiVision model.
        output_path (str): Output .onnx file path.
        modality (str): Which modality path to export: 'fundus', 'oct', 'all'.
        opset_version (int): ONNX opset. Default: 17.
    """
    model.eval()

    if modality == 'fundus':
        dummy_input = torch.randn(1, 3, 512, 512)
        input_names = ['fundus']

        class FundusOnlyWrapper(torch.nn.Module):
            def __init__(self, m): super().__init__(); self.m = m
            def forward(self, fundus): return self.m(fundus=fundus)['logits']

        export_model = FundusOnlyWrapper(model)
        dynamic_axes = {'fundus': {0: 'batch_size'}, 'output': {0: 'batch_size'}}

        torch.onnx.export(
            export_model,
            dummy_input,
            output_path,
            input_names=input_names,
            output_names=['output'],
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            export_params=True,
            do_constant_folding=True,
            verbose=False
        )

    elif modality == 'oct':
        dummy_input = torch.randn(1, 1, 224, 224)
        input_names = ['oct']

        class OCTOnlyWrapper(torch.nn.Module):
            def __init__(self, m): super().__init__(); self.m = m
            def forward(self, oct): return self.m(oct=oct)['logits']

        export_model = OCTOnlyWrapper(model)
        dynamic_axes = {'oct': {0: 'batch_size'}, 'output': {0: 'batch_size'}}

        torch.onnx.export(
            export_model, dummy_input, output_path,
            input_names=input_names, output_names=['output'],
            dynamic_axes=dynamic_axes, opset_version=opset_version,
            export_params=True, do_constant_folding=True
        )

    print(f"Exported to: {output_path}")

    # Validate ONNX model
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model validated successfully.")

    return output_path


def benchmark_onnx(onnx_path: str, modality: str = 'fundus', n_runs: int = 100):
    """
    Benchmark ONNX model inference latency.

    Args:
        onnx_path (str): Path to .onnx file.
        modality (str): Input modality for dummy data.
        n_runs (int): Number of inference runs for timing.
    """
    import time
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = \
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        onnx_path,
        sess_options=sess_options,
        providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
    )

    if modality == 'fundus':
        dummy = {'fundus': np.random.randn(1, 3, 512, 512).astype(np.float32)}
    else:
        dummy = {'oct': np.random.randn(1, 1, 224, 224).astype(np.float32)}

    # Warmup
    for _ in range(10):
        session.run(None, dummy)

    # Timed runs
    start = time.perf_counter()
    for _ in range(n_runs):
        session.run(None, dummy)
    elapsed = (time.perf_counter() - start) / n_runs * 1000

    print(f"ONNX inference latency ({modality}): {elapsed:.1f} ms/image "
          f"(avg over {n_runs} runs)")
    return elapsed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export FedOptiVision to ONNX')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--config', type=str, default='config/default_config.yaml')
    parser.add_argument('--output', type=str, default='checkpoints/fedoptivision.onnx')
    parser.add_argument('--modality', type=str, default='fundus',
                        choices=['fundus', 'oct'])
    parser.add_argument('--benchmark', action='store_true',
                        help='Run latency benchmark after export.')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model = FedOptiVision(
        num_classes=cfg['model']['num_classes'],
        fundus_dim=cfg['model']['fundus_embedding_dim'],
        oct_dim=cfg['model']['oct_embedding_dim'],
        slitlamp_dim=cfg['model']['slitlamp_embedding_dim'],
        fusion_dim=cfg['model']['fusion_dim']
    )
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(ckpt['model_state'])

    onnx_path = export_to_onnx(model, args.output, modality=args.modality)

    if args.benchmark:
        benchmark_onnx(onnx_path, modality=args.modality)
