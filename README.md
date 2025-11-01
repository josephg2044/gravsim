This project uses [Glitter](https://github.com/Polytonic/Glitter) becuase I am too lazy to write boiletplate.

# gravsim - n-body gravity simulator

This is an n-body gravity simulator that implements the Barnes-Hut algorithm and GPU acceleration.

## Requirements
- linux
- GPU capable of running OpenGL 4.0 or higher
- C++
- cmake
- OpenGL

## Features
- Real-time 3D particle simulation with free-fly camera and smooth point-sprite rendering.
- OpenGL >4.3 compute shader path for GPU-accelerated force evaluation
- ImGui control panel for Barnes_Hut paramters, particle counts, spawn modes, culling, visual overlays, and simulation diagnostics.
- particle barrier for culling or reflection with damping
- multithreading

## Usage
```bash
git clone https://github.com/josephg2044/gravsim.git
cd chaoseq
cmake -S . -B build
cmake --build build
./build/gravsim/gravsim
```
You may need to clone glfw, glm, and imgui from their respective repos.


## Controls
| Action | Binding |
| ------ | ------- |
| move | `WASDQE` + mouse look (hold RMB) |
| space | pause |
| Exit | `Esc` |

## Screenshots
![](screenshots/1.png)
![](screenshots/2.png)
![](screenshots/3.png)
![](screenshots/4.png)
