"""Print the default joint positions for a mjlab task environment.

Useful for diagnosing pose issues (e.g. arms in T-pose) by inspecting
what joint values the robot starts at before any policy actions are applied.

Usage:
    python tests/print_joint_pos.py <task_id>

Example:
    python tests/print_joint_pos.py booster_t1_velocity
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

# Ensure the mjlab src package is importable when run directly as a script
# rather than through an installed entry point.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch
import tyro

import mjlab
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.utils.torch import configure_torch_backends


def print_joint_positions(
    task_id: tyro.conf.Positional[str],
    device: str | None = None,
) -> None:
    """Print the default joint positions for the given task.

    Args:
        task_id: Registered mjlab task ID (e.g. booster_t1_velocity).
        device:  Torch device to use. Defaults to cuda:0 if available, else cpu.
    """
    all_tasks = list_tasks()
    if task_id not in all_tasks:
        print(f"Unknown task '{task_id}'. Available tasks:")
        for t in all_tasks:
            print(f"  {t}")
        return

    configure_torch_backends()
    resolved_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env_cfg = load_env_cfg(task_id, play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.terminations = {}  # disable terminations so the env stays alive

    env = ManagerBasedRlEnv(cfg=env_cfg, device=resolved_device, render_mode=None)

    try:
        robot = env.unwrapped.scene["robot"]
        joint_names: tuple[str, ...] = robot.joint_names
        joint_pos: list[float] = robot.data.joint_pos[0].tolist()
        default_pos: list[float] = robot.data.default_joint_pos[0].tolist()

        col_w = max(len(n) for n in joint_names) + 2
        header = (
            f"{'Joint':<{col_w}}"
            f"  {'Current (rad)':>13}  {'Current (deg)':>13}"
            f"  {'Default (rad)':>13}  {'Default (deg)':>13}"
        )
        print(f"\n{header}")
        print("-" * len(header))
        for name, val, dval in zip(joint_names, joint_pos, default_pos):
            print(
                f"{name:<{col_w}}"
                f"  {val:>+13.4f}  {math.degrees(val):>+12.2f}°"
                f"  {dval:>+13.4f}  {math.degrees(dval):>+12.2f}°"
            )
        print()
    finally:
        env.close()


def main():
    tyro.cli(print_joint_positions, config=mjlab.TYRO_FLAGS)


if __name__ == "__main__":
    main()
