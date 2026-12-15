# Here will be the whole workflow (no room for your mum)
from datasets import load_dataset  # imported here so --help works without it
from modules.export_ase import extract_ase_atoms
from dscribe.descriptors import SOAP
from pathlib import Path
import pandas as pd
from modules.extract_image_features import main as extract_img_features_main
from modules.flow_matching import main as flow_matching_main

if __name__ == "__main__":
    cache_dir = "data/"
    subdata_path = Path("data/subsets/subset_00.parquet")
    soap_params = dict(
        r_cut=10.0,
        n_max=4,
        l_max=4,
        sigma=0.5,
        periodic=True,
        average="outer",
    )

    # Get subdata generated with Yotam's script
    subdata = pd.read_parquet(subdata_path)

    atoms_list = extract_ase_atoms(subdata)

    species_list: list[str] = []
    for a in atoms_list:
        species_list.extend(a.get_chemical_symbols())

    species_list = list(set(species_list))
    soap_params["species"] = species_list  # type: ignore
    print(f"Using {len(species_list)} species.")

    soap_obj = SOAP(**soap_params)  # type: ignore

    print("Hacking the main data frame....")
    data = {
        "id": [a.info["sample_id"] for a in atoms_list],
        "atoms": atoms_list,
        "soap_descriptor": soap_obj.create(atoms_list),
        "image_features": extract_img_features_main(subdata)["image_features"].tolist(),
    }
