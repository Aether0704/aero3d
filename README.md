# Aero 3D

A GPU wind tunnel for Windows. Drop in a part (STL, DXF or a SolidWorks file) and watch the air flow around it in 2D or 3D, with live drag, lift and pressure.

![Aero 3D: 3D wing with smoke dots](docs/screenshot-3d.png)

## Download

Get the latest `Aero3D-Setup-x.y.z.exe` from the [Releases](../../releases) page and run it.
Windows may show "Windows protected your PC" because the installer is not code-signed: click **More info → Run anyway**.

## What it does

- **2D tunnel** (WebGL2) and **3D tunnel** (WebGPU), both lattice-Boltzmann solvers with LES turbulence and curved walls.
- **Parts:** STL, DXF, SolidWorks `.sldprt` / `.sldasm` (needs SolidWorks installed), plus built-in samples: NACA 2412 wing, generic sedan, Ahmed body.
- **Results:** Cd, Cl, Cm ¼, centre of pressure, Strouhal number, forces in N, live graphs, Cp along the surface, CSV and PNG export.
- **Polar sweep** (Cl, Cd vs angle) and **grid check** (Cd vs grid size).
- **Ground:** Floor / Mid / Roof position, rolling road, spinning wheels.
- **Views:** speed, vorticity, pressure, streamlines, smoke and particle dots; 3D slices from the side, top and front.
- **Checks with known answers:** cylinder (Re 100, Cd 1.33), sphere (Re 100, Cd 1.09), Ahmed body (Cd 0.285).

## Accuracy

The grid is coarse compared with real CFD, so treat the numbers as trends, not final values.
Example: NACA 2412 at 4°, 2D: Cl 0.59 (measured 0.66); Cd is still several times too high because the thin boundary layer is not resolved.
For airfoils, use 2D. The 3D wing has too few cells across its chord.

## Build from source

Needs Node.js 20+ and a GPU with WebGPU (any recent NVIDIA, AMD or Intel).

```
npm install
npm start          # run the app
npm run dist       # build dist\Aero3D-Setup-<version>.exe
```

## Files

| File | What it is |
|---|---|
| `index.html` | the whole UI and the 2D solver |
| `sim3d.js` | the 3D solver (WebGPU compute shaders) |
| `main.js`, `preload.js` | Electron window, resource monitor, SolidWorks bridge |
| `Convert SolidWorks to STL.vbs` | exports SolidWorks parts to STL through the installed SolidWorks |
| `docs/wind-tunnel-explainer/index.html` | standalone 3D page explaining how a wind tunnel works (open in a browser) |

## License

Copyright © 2026 Aether0704. All rights reserved. See [LICENSE](LICENSE).
