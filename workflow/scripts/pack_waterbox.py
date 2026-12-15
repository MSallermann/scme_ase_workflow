"""Pack an OHH water box with periodic boundaries and retain its cell."""

from pathlib import Path
import subprocess

from ase.io import read, write


def main(monomer, output_xyz, input_file, log_file, settings):
    monomer = Path(monomer).resolve()
    output_xyz = Path(output_xyz).resolve()
    output_xyz.parent.mkdir(parents=True, exist_ok=True)
    lengths = settings["box_lengths"]
    box = " ".join(str(length) for length in lengths)
    # Keep the actual input and log for reproducibility, including the packing seed.
    # Packmol builds that are commonly installed on LUMI do not consistently
    # strip quotes from absolute filenames.  The workflow paths are required to
    # contain no whitespace, so leave these filenames unquoted for portability.
    text = (
        f"tolerance {settings['tolerance_A']}\n"
        "filetype xyz\n"
        f"seed {settings['seed']}\n"
        f"output {output_xyz}\n"
        f"pbc {box}\n"
        f"structure {monomer}\n"
        f"  number {settings['n_molecules']}\n"
        f"  inside box 0.0 0.0 0.0 {box}\n"
        "end structure\n"
    )
    Path(input_file).write_text(text)
    with open(input_file) as stdin, open(log_file, "w") as stdout:
        subprocess.run(
            ["packmol"],
            stdin=stdin,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            check=True,
        )
    # Packmol's plain XYZ lacks a cell; extended XYZ carries it into preparation.
    atoms = read(output_xyz)
    atoms.set_cell(lengths)
    atoms.set_pbc(True)
    write(output_xyz, atoms, format="extxyz")


if __name__ == "__main__":
    main(
        snakemake.input.monomer,
        snakemake.output.xyz,
        snakemake.output.packmol_input,
        snakemake.log[0],
        dict(snakemake.params.settings),
    )
