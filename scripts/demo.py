"""Live demo for the defense: opens the Unity window and lets a controller drive.

The window shows the whole arena from above; the inset (bottom right) is exactly the 84x84 view the policy gets.

  python scripts/demo.py --model models/pix_bc.onnx            # trained pixel agent
  python scripts/demo.py --controller teacher                  # A* + ORCA baseline
  python scripts/demo.py --model models/pix_bc.onnx --color 1 --robots 6
Close the window or press Ctrl+C to stop.
"""
import argparse
import os
import sys

import numpy as np
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import EXE, OnnxPolicy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--controller", default="policy", choices=["policy", "teacher", "random"])
    ap.add_argument("--obs", default="pixels", choices=["pixels", "rays"])
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--robots", type=int, default=4)
    ap.add_argument("--color", type=int, default=0)
    ap.add_argument("--speed", type=float, default=0.4, help="simulation speed (1 = 5x real time)")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--extra", default="", help="extra options for the Unity build, one string: --extra=\"--opt value\"")
    ap.add_argument("--steps", type=int, default=0, help="stop after this many steps (0 = run until closed)")
    args = ap.parse_args()
    if args.controller == "policy" and not args.model:
        ap.error("--model is required for the policy controller")

    engine = EngineConfigurationChannel()
    env = UnityEnvironment(file_name=EXE, worker_id=40, base_port=5300, no_graphics=False, seed=args.seed,
                           additional_args=["--demo", "--obs", args.obs, "--frames", str(args.frames),
                                            "--controller", args.controller, "--robots", str(args.robots),
                                            "--color", str(args.color), "--seed", str(args.seed)] + args.extra.split(),
                           side_channels=[engine])
    engine.set_configuration_parameters(width=1280, height=720, time_scale=args.speed, target_frame_rate=60,
                                        quality_level=1)
    env.reset()
    behavior = list(env.behavior_specs)[0]
    policy = OnnxPolicy(args.model) if args.model and args.controller == "policy" else None
    episodes, goals, crashes = 0, 0, 0
    steps = 0
    try:
        while not args.steps or steps < args.steps:
            steps += 1
            decision, terminal = env.get_steps(behavior)
            for i in range(len(terminal)):
                episodes += 1
                r = terminal.reward[i]
                goals += r > 0.5
                crashes += r < -0.5
                print(f"episode {episodes}: {'GOAL' if r > 0.5 else 'COLLISION' if r < -0.5 else 'timeout'}"
                      f"   (goals {goals}, collisions {crashes})")
            if len(decision) > 0:
                if policy is not None:
                    act, _ = policy(list(decision.obs))
                else:
                    act = np.zeros((len(decision), 2), dtype=np.float32)
                env.set_actions(behavior, ActionTuple(continuous=np.clip(act, -1, 1).astype(np.float32)))
            env.step()
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
