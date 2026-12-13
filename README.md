PACS PROJECT
============

Requirements
------------
- C++17 compiler (tested with GCC 13.2)
- CMake >= 3.13.4
- deal.II 9.7.0-pre (development build from git, commit 25495718f4)
- nlohmann/json

Optional, for postprocessing:
- Python with `pandas`, `numpy`, `matplotlib`, `seaborn`
- ParaView

How to build
------------

1 - set the environment variable `DEAL_II_DIR`

`export DEAL_II_DIR=/path/to/deal.ii`

2 - configure with cmake 

`cmake .`

3 - (compile, link for the first time and) run the code with 

`make run`

### CMake options

Options are passed at configure time, e.g. `cmake -DOUTPUTS_EXTRA=ON .`

| Option          | Default | Description                                              |
|-----------------|---------|----------------------------------------------------------|
| `ENABLE_LOG`    | `ON`    | enable debug logging                                     |
| `OUTPUTS_EXTRA` | `OFF`   | write extra CSV diagnostics (collisions, energy, velocities) |

### Make targets

| Command              | Description                                                  |
|----------------------|--------------------------------------------------------------|
| `make`               | compile and link `main`                                      |
| `make run`           | compile, link and run with the default input file            |
| `make debug`         | switch to a Debug build                                      |
| `make release`       | switch to a Release (optimized) build                        |
| `make clean_outputs` | delete `.vtk`, `.vtu` and `.csv` files in `outputs/`         |
| `make postprocess`   | run `post/postprocessing.py all` (needs `OUTPUTS_EXTRA=ON`)  |
| `make clean`         | remove compiled files                                        |
| `make distclean`     | remove all CMake-generated files                             |

How to run
----------

`make run` uses the default input file `data/input.json`.
To use a different one, pass it as an argument:

`./main data/input3d.json`

Results are written to `outputs/`.
