# HW3 support code

This folder contains the minimal student-facing utilities promised in the HW3
statement.

Included:

1. `io_tools.py`
   Load the provided target-orbit files and ephemerides.
2. `cr3bp_tools.py`
   Core CR3BP propagation, Jacobi, libration-point, STM, correction, and
   manifold utilities that students may reuse or adapt.
3. `examples/demo_load_target.py`
   Minimal example showing how to load one of the provided target packages and
   propagate it for one period.

Example command from the HW3 root:

```bash
python support_code/examples/demo_load_target.py
```

All states are nondimensional and expressed in the rotating CR3BP frame.

The notebooks used in class are the intended worked examples for refinement,
stability, manifold construction, and mission-style optimization. The support
folder is intentionally kept lighter than the notebooks.

The demo script is hardcoded to load `team_data/team01` by default so students
can run it immediately. If needed, they can still pass a different team folder
as a command-line argument.
