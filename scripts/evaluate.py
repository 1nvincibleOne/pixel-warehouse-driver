"""Evaluate a controller in the Unity warehouse on held-out layouts.

Controllers: a trained ML-Agents ONNX policy (--model), or the built-in teacher / random policy.
Per-episode metrics are written by Unity to the CSV given by --out (success, collision, SPL, ...).
With --probe-out, also saves policy features + ground-truth robot labels for the linear-probe analysis.

Example:
  python scripts/evaluate.py --model runs/results/pix_bc_s1/WarehouseNav.onnx --obs pixels --frames 4 \
      --robots 4 --episodes 100 --tag pix_bc_s1 --out runs/eval/main.csv
"""
import argparse
import os

import numpy as np
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, os.environ.get("WAREHOUSE_BUILD", "Build3"), "WarehouseNav.exe")


class OnnxPolicy:
    """Runs an exported ML-Agents policy; optionally also returns an internal feature layer."""

    def __init__(self, path, feature_tensor=None):
        import onnx
        import onnxruntime as ort

        model = onnx.load(path)
        self.feature_name = None
        if feature_tensor:
            model.graph.output.append(onnx.helper.make_tensor_value_info(feature_tensor, onnx.TensorProto.FLOAT, None))
            self.feature_name = feature_tensor
        self.sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        self.inputs = [(i.name, i.shape) for i in self.sess.get_inputs()]
        outs = [o.name for o in self.sess.get_outputs()]
        self.action_out = "deterministic_continuous_actions" if "deterministic_continuous_actions" in outs else "continuous_actions"

    def __call__(self, obs_list):
        feed = {}
        remaining = list(obs_list)
        for name, shape in self.inputs:
            size = int(np.prod([d for d in shape[1:]]))
            match = next((o for o in remaining if int(np.prod(o.shape[1:])) == size), None)
            if match is None:
                raise ValueError(f"no observation matches model input {name} {shape}")
            remaining = [o for o in remaining if o is not match]
            x = match.astype(np.float32)
            # ML-Agents exports images as NCHW; the Python API returns NHWC
            if x.ndim == 4 and len(shape) == 4 and shape[1] == x.shape[3] and shape[3] != x.shape[3]:
                x = np.transpose(x, (0, 3, 1, 2))
            feed[name] = x
        names = [self.action_out] + ([self.feature_name] if self.feature_name else [])
        res = self.sess.run(names, feed)
        return res[0], (res[1] if self.feature_name else None)


def trim_log(path, tag, per_area):
    """Keep the first `per_area` episodes of each arena for this tag (episodes still running at the end are dropped)."""
    import csv
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    keep, count = [], {}
    for r in body:
        if r[0] != tag:
            keep.append(r)
            continue
        a = r[1]
        count[a] = count.get(a, 0) + 1
        if count[a] <= per_area:
            keep.append(r)
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([header] + keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--controller", default="policy", choices=["policy", "teacher", "random"])
    ap.add_argument("--obs", default="pixels", choices=["pixels", "rays"])
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--robots", type=int, default=4)
    ap.add_argument("--color", type=int, default=0)
    ap.add_argument("--size", type=float, default=20.0)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--areas", type=int, default=8)
    ap.add_argument("--seed", type=int, default=5000, help="layout seed; training used 1..3")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--probe-out", default="", help=".npz path for features + labels")
    ap.add_argument("--feature-tensor", default="/network_body/_body_endoder/seq_layers/seq_layers.3/Mul_output_0",
                    help="ONNX tensor used as policy features for the probe (last hidden layer)")
    ap.add_argument("--save-frames", type=int, default=0, help="also store this many raw observations")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if os.path.exists(args.out):
        os.remove(args.out)  # Unity appends; start each evaluation from an empty log
    unity_args = ["--obs", args.obs, "--frames", str(args.frames), "--areas", str(args.areas),
                  "--controller", args.controller, "--robots", str(args.robots), "--color", str(args.color),
                  "--size", str(args.size), "--seed", str(args.seed), "--log", os.path.abspath(args.out),
                  "--tag", args.tag, "--labels"]
    engine = EngineConfigurationChannel()
    env = UnityEnvironment(file_name=EXE, worker_id=args.worker, base_port=5300, seed=args.seed,
                           no_graphics=(args.obs == "rays"), additional_args=unity_args,
                           side_channels=[engine], timeout_wait=120)
    engine.set_configuration_parameters(time_scale=20.0)
    env.reset()
    behavior = list(env.behavior_specs)[0]
    spec = env.behavior_specs[behavior]
    label_idx = [i for i, o in enumerate(spec.observation_specs) if o.name == "Labels"][0]
    policy_idx = [i for i in range(len(spec.observation_specs)) if i != label_idx]

    policy = OnnxPolicy(args.model, args.feature_tensor if args.probe_out else None) if args.model else None
    # A fixed number of episodes per arena (not "the first N to finish"), so long episodes are not under-counted.
    per_area = int(np.ceil(args.episodes / args.areas))
    finished = {}  # agent id -> completed episodes
    feats, labels, groups, frames_img, frames_vec = [], [], [], [], []
    while True:
        decision, terminal = env.get_steps(behavior)
        for aid in terminal.agent_id:
            finished[aid] = finished.get(aid, 0) + 1
        if len(finished) >= args.areas and min(finished.values()) >= per_area:
            break
        n = len(decision)
        if n == 0:
            env.step()
            continue
        if policy is not None and args.controller == "policy":
            obs = [decision.obs[i] for i in policy_idx]
            act, f = policy(obs)
            if args.probe_out and f is not None:
                feats.append(f.reshape(n, -1))
                labels.append(decision.obs[label_idx].copy())
                # episode id per sample, so the probe can be cross-validated by episode (no leakage)
                groups.append(np.array([aid * 10000 + finished.get(aid, 0) for aid in decision.agent_id]))
                if len(frames_img) < args.save_frames:
                    img = next(o for o in obs if o.ndim == 4)
                    vec = next((o for o in obs if o.ndim == 2), np.zeros((n, 0)))
                    k = max(0, args.save_frames - len(frames_img))
                    frames_img.extend(list(img[:k])); frames_vec.extend(list(vec[:k]))
        else:
            act = np.zeros((n, 2), dtype=np.float32)
        env.set_actions(behavior, ActionTuple(continuous=np.clip(act, -1, 1).astype(np.float32)))
        env.step()
    env.close()
    trim_log(args.out, args.tag, per_area)
    done = per_area * args.areas
    if args.probe_out:
        np.savez_compressed(args.probe_out, features=np.concatenate(feats), labels=np.concatenate(labels),
                            groups=np.concatenate(groups),
                            frames=np.array(frames_img, dtype=np.float32) if frames_img else np.zeros(0),
                            frame_vectors=np.array(frames_vec, dtype=np.float32) if frames_vec else np.zeros(0))
    print(f"{args.tag}: {done} episodes -> {args.out}")


if __name__ == "__main__":
    main()
