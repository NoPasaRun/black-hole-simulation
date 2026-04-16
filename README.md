# Black Hole Simulation

## Overview

Black Hole Simulation is a real-time graphical application that renders a simulated black hole environment using advanced ray tracing techniques. The project leverages GPU acceleration via Taichi for high-performance physics computations and supports both GPU and CPU rendering modes. It demonstrates gravitational lensing, accretion disk dynamics with Doppler effects, and interactive camera controls for immersive exploration.

## Features

- **Real-time Rendering**: Smooth, high-frame-rate visualization of black hole physics.
- **GPU Acceleration**: Utilizes Taichi framework for Vulkan-based GPU computations, enabling complex simulations.
- **CPU Fallback**: Includes Numba-optimized CPU rendering for compatibility.
- **Gravitational Effects**: Accurate simulation of light bending around the event horizon.
- **Accretion Disk**: Dynamic disk rendering with Doppler shift effects for realistic color shifts.
- **Background Stars**: Procedurally generated starfield for spatial context.
- **Interactive Controls**: First-person camera movement with mouse look and keyboard navigation.
- **Configurable Settings**: Adjustable parameters for resolution, FPS, and rendering options via settings file.

## Requirements

- Python 3.8+
- Compatible GPU with Vulkan support (for GPU mode)
- Dependencies listed in `requirements.txt`

## Installation

1. Clone the repository or download the project files.
2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

## Configuration

Modify the settings in `settings.py` to customize the simulation:

- `FPS`: Target frames per second (default: 140)
- `SCREEN`: Display resolution as a tuple (width, height) (default: (1920, 1080))
- `GPU`: Enable GPU rendering (True) or use CPU mode (False) (default: True)
- `MODE`: Pygame display mode (e.g., `pg.FULLSCREEN`)
- `CAMERA`: Camera settings including position, speed, sensitivity, and field of view

## Usage

Run the simulation with the following command:
```
python main.py
```

The application will launch in fullscreen mode with mouse capture enabled for camera control.

## Controls

- **Movement**:
  - W: Move forward
  - A: Move left
  - S: Move backward
  - D: Move right
  - Space: Move up
  - Right Shift: Move down

All movement is relative to the camera's current orientation.

- **Camera**:
  - Mouse: Look around (pitch and yaw)

- **Exit**: Close the window or use system shortcuts to terminate the application.

## Screenshots

View sample outputs in the `screenshots/` directory.
