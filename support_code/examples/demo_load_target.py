from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGET_DIR = ROOT / "team_data" / "team01"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cr3bp_tools import closure_error, jacobi_constant, propagate
from io_tools import load_target


def main() -> None:
    target_path = Path(sys.argv[1]) if len(sys.argv) == 2 else DEFAULT_TARGET_DIR
    target = load_target(target_path)
    mu = target["mu"]
    state0 = target["state0"]
    period = target["period"]

    sol = propagate(state0, period, mu, n_eval=1000)
    print(f"team_id: {target['team_id']}")
    print(f"family: {target['family']}")
    print(f"loaded from: {target_path}")
    print(f"closure error: {closure_error(state0, period, mu):.3e}")
    print(f"Jacobi constant: {jacobi_constant(state0, mu):.12f}")
    print(f"final x,y,z: {sol.y[0, -1]:.12f}, {sol.y[1, -1]:.12f}, {sol.y[2, -1]:.12f}")


if __name__ == "__main__":
    main()
