"""Display the default or a custom pose for a mjlab task robot.

Launches the native MuJoCo viewer with a zero-action policy so the robot
holds whatever pose the reset events put it in. Optionally override
individual joint angles.

Usage:
    # Default pose from config:
    python utils/pose_viewer.py Mjlab-Velocity-Flat-Booster-T1

    # Override specific joints (radians by default):
    python utils/pose_viewer.py Mjlab-Velocity-Flat-Booster-T1 \
        --joint-angles "Left_Shoulder_Roll=-1.4,Right_Shoulder_Roll=1.4"

    # Override in degrees:
    python utils/pose_viewer.py Mjlab-Velocity-Flat-Booster-T1 \
        --joint-angles "Left_Shoulder_Roll=-80,Right_Shoulder_Roll=80" \
        --degrees
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Optional

import torch

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import NativeMujocoViewer


def parse_joint_angles(raw: str, degrees: bool) -> dict[str, float]:
    """Parse 'JointA=-1.4,JointB=1.4' into {name: radians}."""
    result = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise argparse.ArgumentTypeError(
                f"Joint override '{entry}' must be in Name=value format."
            )
        name, _, raw_val = entry.partition("=")
        val = float(raw_val)
        result[name.strip()] = math.radians(val) if degrees else val
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Display the default or a custom pose for a mjlab task robot."
    )
    parser.add_argument(
        "task_id",
        help="Registered mjlab task ID, e.g. Mjlab-Velocity-Flat-Booster-T1",
    )
    parser.add_argument(
        "--joint-angles",
        default="",
        help=(
            "Comma-separated joint overrides in Name=value format. "
            "Example: 'Left_Shoulder_Roll=-1.4,Right_Shoulder_Roll=1.4'"
        ),
    )
    parser.add_argument(
        "--degrees",
        action="store_true",
        help="Treat --joint-angles values as degrees instead of radians.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device (default: cuda:0 if available, else cpu).",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=1,
        help="Number of parallel environments (default: 1).",
    )
    args = parser.parse_args()

    all_tasks = list_tasks()
    if args.task_id not in all_tasks:
        print(f"Unknown task '{args.task_id}'. Available tasks:")
        for t in all_tasks:
            print(f"  {t}")
        sys.exit(1)

    overrides: dict[str, float] = {}
    if args.joint_angles:
        overrides = parse_joint_angles(args.joint_angles, args.degrees)

    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env_cfg = load_env_cfg(args.task_id, play=True)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.terminations = {}

    if overrides:
        robot_entity_cfg = env_cfg.scene.entities.get("robot")
        if robot_entity_cfg is None:
            print("[WARN] No 'robot' entity found in scene — joint overrides ignored.")
        else:
            existing: dict[str, float] = dict(
                robot_entity_cfg.init_state.joint_pos or {}
            )
            existing.update(overrides)
            robot_entity_cfg.init_state.joint_pos = existing

            print("\n[INFO] Joint angle overrides:")
            for name, val in overrides.items():
                print(f"  {name:<35} {val:+.4f} rad  ({math.degrees(val):+.2f}°)")
            print()

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
    env = RslRlVecEnvWrapper(env)

    action_dim = env.unwrapped.action_manager.total_action_dim
    num_envs = args.num_envs

    class PolicyZero:
        def __call__(self, obs: torch.Tensor) -> torch.Tensor:
            return torch.zeros(num_envs, action_dim, device=device)

    print(f"[INFO] Displaying pose for '{args.task_id}'. Close viewer to exit.\n")
    NativeMujocoViewer(env, PolicyZero()).run()
    env.close()


if __name__ == "__main__":
    main()
