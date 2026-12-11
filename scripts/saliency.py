"""Occlusion saliency for the pixel policy.

For each saved observation, grey out a 7x7 patch (in all stacked frames) and measure how much the joystick
output changes. Bright areas = the policy's decision depends on what is there.

  python scripts/saliency.py --model models/pix_bc_s1.onnx --frames-npz runs/eval/probe_pixbc_s1.npz --out runs/figures/saliency.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import OnnxPolicy  # noqa: E402


def saliency(policy, obs, vec, patch=7, stride=4):
    """vec = the compass vector the policy also receives (kept fixed while the image is occluded)."""
    # observations are channel-first: (stacked RGB channels, height, width)
    _, h, w = obs.shape
    base, _ = policy([obs[None], vec[None]])
    heat = np.zeros((h, w))
    count = np.zeros((h, w))
    batch, coords = [], []
    for y in range(0, h - patch + 1, stride):
        for x in range(0, w - patch + 1, stride):
            o = obs.copy()
            o[:, y:y + patch, x:x + patch] = 0.5
            batch.append(o)
            coords.append((y, x))
    acts, _ = policy([np.stack(batch), np.repeat(vec[None], len(batch), axis=0)])
    diff = np.linalg.norm(acts - base, axis=1)
    for (y, x), d in zip(coords, diff):
        heat[y:y + patch, x:x + patch] += d
        count[y:y + patch, x:x + patch] += 1
    return heat / np.maximum(count, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--frames-npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4)
    args = ap.parse_args()
    policy = OnnxPolicy(args.model)
    data = np.load(args.frames_npz)
    frames = data["frames"]
    vecs = data["frame_vectors"]
    labels = data["labels"][: len(frames)]
    # prefer frames where a robot is in view
    order = [i for i in range(len(frames)) if labels[i, 1] > 0] + [i for i in range(len(frames)) if labels[i, 1] <= 0]
    picks = order[:: max(1, len(order) // (args.n * 3))][: args.n]
    fig, axes = plt.subplots(2, args.n, figsize=(3 * args.n, 6.2))
    for k, i in enumerate(picks):
        obs = frames[i]
        newest = np.transpose(obs[-3:], (1, 2, 0))  # last stacked frame as HxWx3
        heat = saliency(policy, obs, vecs[i])
        axes[0, k].imshow(newest, origin="upper")
        axes[0, k].set_title("agent's view (newest frame)", fontsize=8)
        axes[1, k].imshow(newest, origin="upper")
        axes[1, k].imshow(heat, cmap="magma", alpha=0.6, origin="upper")
        axes[1, k].set_title("occlusion saliency", fontsize=8)
        for a in axes[:, k]:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(args.out, dpi=160)
    print("saved", args.out)


if __name__ == "__main__":
    main()
