import torch
from matplotlib import pyplot as plt
import numpy as np
import json
import os

import argparse

def select_topk_channels(vec, topk):
    if isinstance(vec, torch.Tensor):
        vals = vec.detach().cpu().numpy()
    else:
        vals = np.array(vec)
    vals = np.clip(vals, a_min=0, a_max=None)
    total = vals.sum()
    if total == 0:
        return []
    # argsort descending
    order = np.argsort(vals)[::-1]
    if topk < 1: # process for fixed cumulate ratio
        sorted_vals = vals[order]
        cumsum = np.cumsum(sorted_vals)
        target = topk * total
        idx = int(np.searchsorted(cumsum, target, side='left'))
        topk = idx + 1 if idx < len(cumsum) else len(cumsum)
        topk = (topk + 7) // 8 * 8 # compensate to multiple of 8
    top_indices = order[:topk].tolist()
    return sorted(top_indices)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=str, required=True, choices=["openPangu-Embedded-1B-V1.1","Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct"])
    parser.add_argument('--dataset', type=str, required=True, help="Single dataset name to run (e.g. 'qasper')")
    parser.add_argument('--rank', type=int, default=128, help="Intermediate dimension to retain (e.g. 128)")
    parser.add_argument('--dir', type=str, default='./data', help="Directory where activation saliency data is stored")

    args = parser.parse_args()

    dataset = args.dataset
    model = args.model
    retain_dim = args.rank
    dir_path = args.dir

    with open(f'./{dir_path}/{model}/{dataset}_layer_ActMultUp_sum.pt', 'rb') as f:
        data = torch.load(f)
    
    # Compute and save top-k indices for 50% threshold per layer
    layer_channel_dict = {}
    for i, layer_vec in enumerate(data):
        top_channels = select_topk_channels(layer_vec, topk=retain_dim)
        layer_channel_dict[str(i)] = top_channels
        print(f"layer {i}, low-rank channel num: {len(top_channels)}")

    # ensure output dir exists
    out_dir = f'./{dir_path}/{model}'
    os.makedirs(out_dir, exist_ok=True)

    out_json = os.path.join(out_dir, f'reduced_interdim_{retain_dim}.json')
    with open(out_json, 'w') as fo:
        json.dump(layer_channel_dict, fo)
    print(f"Saved per-layer top-{retain_dim} channel indices to {out_json}")
