# Fluid Particle Simulation Demo

A Python + OpenCV recreation of the “playing with fluid particle stimulation” experiment. It opens your webcam, tracks one hand with MediaPipe, and injects energy into a 2D stable‑fluid solver so it feels like you are stirring a cube filled with glowing fluid. A mouse‑only mode is available for devices without a camera.

## Features
- Real‑time fluid solver (Jos Stam “Stable Fluids”) implemented in NumPy and JIT‑accelerated with Numba.
- MediaPipe hand tracking; pinch strength controls density injection, fingertip velocity pushes the fluid.
- Stylized overlay with cube projection, HUD text, and live FPS.
- Mouse fallback: inject and stir fluid using the mouse when no webcam is present.

## Requirements
- Python 3.10+
- Webcam accessible from the host OS (optional; mouse mode supported)

Install dependencies (Windows PowerShell):
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
macOS/Linux:
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Demo
Default (webcam):
```
python main.py
```

Choose a specific camera:
```
python main.py --camera <index>
```

No webcam / mouse mode:
```
python main.py --mouse
```
If a camera isn’t available or can’t be opened, the app automatically falls back to mouse mode.

## Controls
Webcam mode:
- Hold a hand in view. The index finger tip drives the injection point.
- Pinch your thumb and index finger to increase the amount of glowing fluid emitted.
- Move quickly to fling the particles; velocity comes from finger motion.
- Press `q` or `Esc` to exit.

Mouse mode:
- Move the mouse to set the injection point.
- Hold left mouse button (LMB) to emit fluid.
- Move while holding LMB to stir; motion adds velocity.
- `]` increases emission strength, `[` decreases it.
- Press `q` or `Esc` to exit.

## Performance Tips
- Tune grid size and solver parameters in `main.py`:
  - `N` (default 128): lower for higher FPS, higher for smoother flow.
  - `dt`, `iters`, `diff`, `visc`: adjust for quality vs. speed.
- First run may take a moment as Numba compiles hot paths.

## File Overview
- `fluid_sim.py` – grid‑based stable fluid solver.
- `hand_tracking.py` – MediaPipe wrapper returning pinch info and fingertip coordinates.
- `main.py` – orchestrates capture, draws UI, couples input to the solver.

## Author & Credits
Author and credits: **Kabilan**

