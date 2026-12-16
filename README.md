# SCME / ASE water workflow

## Run

From the repository root, activate your environment with built `pyscme`
(including molecular virials) and Packmol supporting periodic `pbc`:

```bash
pip install -r requirements.txt
snakemake --cores 4 --dry-run
snakemake --cores 4 --rerun-incomplete
```

This runs packing → preparation → equilibration → thread benchmark → production
→ analysis.
Add the target `prepare` to stop before MD.

## Configure

- **`config.yml`**: global defaults, timestep/durations (`*_fs`, `*_ps`), coupling,
  output intervals [steps], `block_size` [samples], and `threads` per simulation.
  `--cores` is the total local CPU budget.
- **`samples.json`**: one entry per run, with `input_xyz` and optional overrides
  for `model`, `ensemble`, `temperature_K`, `pressure_bar`, `seed`, `box_lengths`,
  `box_scale`, `scme_parameters_file`, and section-wise `scme_parameters` overrides.
  Omitted values inherit defaults. Duplicate entries with different temperatures
  or seeds for sweeps.

Choose `rigid` or `flexible`; use `NPT` for density, `NVT` for pressure at fixed
volume, or `NVE` for energy checks. `pressure_bar` is a target only in NPT.

## Sample format

`samples.json` is a JSON object. Each top-level key is a sample name and becomes
part of the output path, such as `results/production/<sample>/`. JSON does not
support comments, so explanations and defaults live in `config.yml` and this
section. A minimal entry only needs an OHH-ordered input structure:

```json
{
  "flexible_300_NVT": {
    "input_xyz": "results/waterboxes/water216/water.xyz"
  }
}
```

The following complete example shows the available sample-level controls:

```json
{
  "flexible_300_NVT": {
    "input_xyz": "results/waterboxes/water216/water.xyz",
    "model": "flexible",
    "ensemble": "NVT",
    "temperature_K": 300.0,
    "seed": 12345,
    "scme_parameters": {
      "electrostatic": {
        "backend": "particle_mesh",
        "pme_grid": [32, 32, 32],
        "ewald_reciprocal_cutoff": 2.5
      }
    }
  },
  "rigid_300_NPT": {
    "input_xyz": "results/waterboxes/water555/water.xyz",
    "model": "rigid",
    "ensemble": "NPT",
    "temperature_K": 300.0,
    "pressure_bar": 1.0,
    "box_scale": 0.98,
    "scme_parameters_file": "scme_parameters.toml"
  }
}
```

`input_xyz` points to an existing OHH-ordered structure. A generated waterbox
already contains a periodic cell; a plain XYZ file must supply `box_lengths` in
angstrom. The optional fields have these meanings:

- `model`: `flexible` or `rigid`; defaults to the global `model`.
- `ensemble`: `NVE`, `NVT`, or `NPT`; defaults to the global `ensemble`.
- `temperature_K` and `pressure_bar`: thermodynamic targets, overriding the
  corresponding global values. Pressure is used only by NPT.
- `seed`: random seed for velocities and stochastic dynamics.
- `box_lengths`: `[x, y, z]` in angstrom for inputs without a cell, or an explicit
  cell to use before `box_scale` is applied.
- `box_scale`: positive one-time scale factor for the cell and molecular centers
  of mass. It does not stretch water bonds and defaults to the global value.
- `scme_parameters_file`: alternate TOML parameter file.
- `scme_parameters`: section-wise TOML overrides. Use `[potential]`,
  `[dispersion]`, `[repulsion]`, or `[electrostatic]` names and the same binding
  names as the TOML. These force-field values use SCME atomic units, even when
  they appear inside JSON.

For every omitted field, the workflow uses the corresponding value from
`config.yml`. SCME parameters are merged in this order: the selected TOML file,
global `scme_parameters`, then sample `scme_parameters`. The resolved settings,
parameter text, and parameter hash are saved with each prepared, equilibrated,
and production stage so an output can be reproduced without guessing which
defaults were active.

## Create boxes / sweep NVT volumes

Define boxes under `water_boxes` in **`config.yml`** (lengths/tolerance in Å):

```yaml
water_boxes:
  L18p5:
    monomer_xyz: resources/water.xyz
    n_molecules: 216
    box_lengths: [18.5, 18.5, 18.5]
    tolerance_A: 2.0
    seed: 12345
  L19:
    monomer_xyz: resources/water.xyz
    n_molecules: 216
    box_lengths: [19.0, 19.0, 19.0]
    tolerance_A: 2.0
    seed: 12345
```

Reference them in **`samples.json`**:

```json
{
  "NVT_L18p5": {
    "input_xyz": "results/waterboxes/L18p5/water.xyz",
    "model": "rigid", "ensemble": "NVT", "temperature_K": 298.15
  },
  "NVT_L19": {
    "input_xyz": "results/waterboxes/L19/water.xyz",
    "model": "rigid", "ensemble": "NVT", "temperature_K": 298.15
  }
}
```

A normal run creates required boxes automatically; shared paths reuse one box.
To create **only the boxes**:

```bash
snakemake --cores 1 results/waterboxes/{L18p5,L19}/water.xyz
```

Generated files include their cells: omit sample-level `box_lengths`. For an
existing OHH-ordered structure, use its path instead. Plain XYZ requires
`box_lengths`; this sets the cell **without rescaling positions**. If changing
`results_folder`, update sample paths too. Packing is periodic, not minimization
or equilibration: check stability before long runs.

For a volume sweep from **one existing box**, use sample-level `box_scale` instead
of packing separate boxes:

```json
{
  "NVT_small": {
    "input_xyz": "results/waterboxes/L19/water.xyz",
    "ensemble": "NVT", "box_scale": 0.98
  },
  "NVT_large": {
    "input_xyz": "results/waterboxes/L19/water.xyz",
    "ensemble": "NVT", "box_scale": 1.02
  }
}
```

The factor scales cell lengths and molecular COM positions once, before velocity
initialization; bond lengths/angles stay fixed for both models. Volume changes
by `box_scale**3`. The default is `1.0`. If supplied, `box_lengths` defines the
initial cell before scaling. Equilibration and production do not apply it again.

## SLURM

```bash
export SBATCH_ACCOUNT=your_account
export SBATCH_PARTITION=your_partition
snakemake --profile profiles/slurm --dry-run
snakemake --profile profiles/slurm
```

Omit exports to use site defaults. Set `mem_mb`, `runtime` [minutes], and `jobs`
in **`profiles/slurm/config.yaml`**. MD uses one task with `threads` CPUs;
preparation/analysis stay local. Keep the controller running on a shared
filesystem/environment. Killed jobs may leave it waiting: check `sacct`, stop
and rerun. Interrupted stages restart, not resume.

### LUMI

Use **`profiles/lumi/config.yaml`** for CPU jobs on LUMI-C. LUMI requires a
project account, so set it before starting Snakemake:

```bash
export SBATCH_ACCOUNT=project_<id>
export SBATCH_PARTITION=small  # optional; this is the profile default
snakemake --profile profiles/lumi --configfile config.density_555.yml --dry-run
snakemake --profile profiles/lumi --configfile config.density_555.yml
```

The profile defaults to the `small` partition, which allows the one-node,
thread-parallel jobs used here to request only `threads` CPUs. Its defaults are
4 GB and 1440 minutes per job; change them with `--default-resources`, for
example:

```bash
snakemake --profile profiles/lumi \
  --default-resources mem_mb=16000 runtime=2880
```

The `standard` partition reserves a complete 128-core LUMI-C node even when a
job uses fewer threads, so select it only when that allocation is intentional
by exporting `SBATCH_PARTITION=standard`:

```bash
export SBATCH_PARTITION=standard
snakemake --profile profiles/lumi \
  --default-resources mem_mb=64000 runtime=2880
```

The profile exports `OMP_NUM_THREADS` to match Snakemake's `threads` value and
keeps preparation and analysis as local rules. Run the controller from the
shared project filesystem with the same micromamba environment available to
the submitted jobs.

## Results and caveats

Read `results/summary.csv` for production means/errors and
`results/analysis/<sample>/diagnostics.png` for traces. Stage directories contain
trajectories and `properties.csv`: density, total pressure, temperature, and
whole-box energies [eV], including SCME contributions.

Check equilibration and block-size dependence. NPT uses Berendsen, not exact NPT
sampling; NVT uses Langevin. The rigid model disables DMS/QMS with packaged fixed
moments/polarizabilities; it is not a separately validated original rigid-SCME
parameter set.

## Check the workflow

With the dependencies above, `pyscme`, Packmol, and pytest installed:

```bash
python -m pytest -q tests
```

This runs packing through analysis in a temporary directory for all six
rigid/flexible × NVE/NVT/NPT combinations. Each stage takes four MD steps.
The checks cover finite logged properties, cell/momentum handoff, rigid bond
lengths, one-time box scaling, summary statistics, and plot creation. These
short runs verify the workflow; they do not establish equilibration.

The workflow pins the current `ase_extras` revision, where `PropertyWriter.log()`
streams directly to the output file. The older API is unsupported. Existing
production data is untouched by the tests. Use `--rerun-incomplete` to restart an
interrupted workflow stage.

## SCME force-field configuration

`config.yml` selects a TOML file relative to the workflow working directory:

```yaml
model: flexible  # SCME/f; use rigid for constrained water
scme_parameters_file: scme_parameters.toml
```

The TOML uses SCME atomic units (Bohr, Hartree, and derived units). It has
`[dispersion]`, `[repulsion]`, `[electrostatic]`, and optional `[potential]`
sections. All exposed SCME parameters can be set: cutoff radii and switching
widths, rank-pair cutoffs, damping, SCF controls, and PME settings. For example,
edit the existing electrostatic section to select:

```toml
[electrostatic]
backend = "particle_mesh" # "cutoff" uses direct cutoff electrostatics
rc = 7.558904503347713   # 4 angstrom, expressed in Bohr
scf_policy = "strict"
pme_higher_multipoles = true
pme_grid = [24, 24, 24]
pme_interpolation_order = 8
ewald_alpha = 0.3
ewald_reciprocal_cutoff = 1.5
external_permittivity = inf
```

Keep the other damping and SCF entries in the supplied file. Higher-multipole
PME and interpolation-order selection require a current `pyscme` build. Invalid
or unsupported parameters raise an error. For higher-multipole PME, keep all
rank-pair real-space cutoffs equal, as required by SCME.

`model: flexible` enables DMS/QMS and atomic virials; `model: rigid` constrains
water geometry and selects fixed moments and molecular virials. Packaged H2O
reference moments/polarizabilities initialize both models. `[potential]` may
override `dms`, `qms`, `verlet_skin_depth`, reference tensors, atomic masses, or
prescribed external fields using their Python binding names. Tensor values are
nested TOML arrays. Explicit potential overrides are applied after model defaults;
changing virial formulation should remain consistent with the chosen pressure estimator.

Individual samples may select a different `scme_parameters_file` or provide
section-wise overrides, for example:

```json
"scme_parameters": {"electrostatic": {"backend": "cutoff", "rc": 18.0}}
```

Precedence is TOML → global YAML overrides → sample overrides. Snakemake tracks
the TOML as an input. Editing it invalidates preparation and downstream runs.

## PME accuracy checks

The optional `pme_accuracy` rule compares the PME settings currently in the
configured SCME parameter file with a tighter PME reference on one packed
waterbox. It enables the PME backend for this comparison while preserving the
other current electrostatic controls, so it is also useful before switching a
production run from cutoff electrostatics. The rule uses the same geometry and reports
the total energy error in `meV/water`. Force errors are reported as the RMS,
mean, and maximum norm of each water molecule's nine Cartesian force
components, in `meV/A/water`.

Run it for a particular configured box with:

```bash
snakemake --cores 1 results/pme_accuracy/water555/accuracy.csv
```

The reference and scan settings are in the `pme_scan` section of `config.yml`.
The reference is deliberately tighter than the current defaults. The separate
`pme_scan` rule evaluates the listed PME parameter combinations and real-space
cutoffs against that same reference:

```bash
snakemake --cores 1 results/pme_scan/water555/convergence.csv
```

Cutoffs in this section use SCME atomic units (Bohr and inverse Bohr). Both
rules write a CSV table and a JSON file containing the resolved parameters,
reference settings, water count, and thread count.

## Post-equilibration settings recommendation

The optional `recommend_equilibration_settings` rule benchmarks cheaper
electrostatic settings on the final state produced by equilibration. It compares
each candidate with the exact settings used for that simulation, measures the
median force-evaluation walltime, and accepts a candidate only when both its
energy and molecular force errors are below the configured tolerances. The
fastest acceptable candidate is written as a recommendation; production is
never changed automatically.

Configure the candidate cutoffs, optional reciprocal-space overrides, error
tolerances, and timing repeats in the `calibration` section of `config.yml`.
The default configuration enables this pass with four PME reciprocal settings;
each is combined with every listed real-space cutoff. Disable it for a faster
normal run if calibration is not needed:

```yaml
calibration:
  enabled: false
```

Or request one sample explicitly without changing `enabled`:

```bash
snakemake --cores 1 \
  results/equilibration/flexible_298_NVT_seed12345/settings_recommendation.json
```

The rule writes `settings_calibration.csv` beside the equilibration outputs and
`settings_recommendation.json`. The JSON contains `status` (`found`,
`no_faster_candidate`, or `no_acceptable_candidate`), the measured baseline,
the selected candidate, exact electrostatic overrides that can be copied into a
sample entry, tolerances, and thread count. The comparison is a single-state
diagnostic rather than a replacement for a convergence study; inspect the
recommended settings on additional equilibrated frames before using them for a
production campaign.

Each prepared state saves the resolved inputs and exact TOML text/hash in
`settings.json`. Each equilibration/production directory also contains:

- `settings.json`: resolved simulation settings, effective SCME parameter
  defaults and reference tensors, integrator controls, actual thread count,
  initial cell/masses/constraints, and software/build identity.
- `initial_state.traj`: the cell, positions and momenta at stage entry.
- `metadata.json`: the same provenance plus elapsed time and final properties.
- `state.traj`, `trajectory.traj`, `properties.csv`, and `md.log`.

JSON represents nonfinite parameter values such as tin-foil permittivity as
strings (`"inf"`), rather than nonstandard JSON numbers. Compiled model surfaces
are identified by the SCME build and extension hash. Equilibration/production
reuse the parameter snapshot from preparation, not a reread of the TOML.

## Very short SCME/f density preview

```bash
snakemake --cores 1 --configfile config.density_smoke.yml --rerun-incomplete
```

Runs flexible SCME/f NPT at 200, 250, 300, 350, and 400 K using 32 waters.
Each stage has 20 steps at 0.5 fs, with every step recorded. Outputs are isolated
under `results/density_smoke/`: inspect `summary.csv`, per-temperature
`production/*/properties.csv`, and `analysis/*/diagnostics.png`. These are output
format previews, not equilibrated density estimates.
