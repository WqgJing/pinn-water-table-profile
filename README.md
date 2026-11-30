# pinn-water-table-profile

Estimates the depth of a shallow water table from soil moisture sensors at several depths, when the surface flux and the initial soil profile are unknown. Soil hydraulic properties are taken as known.

There are two inversions of the same problem:

- PINN (`scripts/train_profile.py`, `src/wpinn/model.py`). A physics-informed neural network represents the pressure head between the top sensor and the water table, with h = 0 at the water table. The water table path is a daily cubic spline trained together with the network, and all sensors are used as data.
- Finite-element inversion (`scripts/classical_invert.py`, `src/wpinn/fem_top.py`). A Richards equation solver runs from the top sensor down to the water table, with the top sensor as a fixed-moisture boundary, and the same spline is fitted to the deeper sensors by Levenberg-Marquardt.

Both can start from a water table far from the answer. For the PINN use the settings in `configs/wt4_d35_55.yaml`; for the finite-element fit use `--max_step 1.0 --damp_floor 1e-3`.

Synthetic records are made with the finite-element solver (`scripts/make_synthetic.py`). Sensor errors such as offset, drift, noise and gaps can be added in the data builder.

## Layout

    src/wpinn/   model, physics, solver wrappers
    scripts/     entry points and plots
    configs/     run and synthetic configurations
    tests/       unit tests
    hpc/         SLURM scripts

Data, outputs and trained networks are not included. The synthetic configs load the Richards solver from a separate checkout; set its path in the config.
