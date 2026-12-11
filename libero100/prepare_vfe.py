"""Create versioned HDF5 labels and references for the historical LIBERO VFE."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vfe.data_splits import load_preset_preprocess_config
from vfe.libero_preprocess import preprocess_libero100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-split-config", required=True)
    args = parser.parse_args()
    name = "libero100_seed123_70_30_query40_ctx10_new"
    config = load_preset_preprocess_config(name, args.data_split_config)
    config.pop("dataset_format")
    preprocess_libero100(data_split_preset=name, **config)


if __name__ == "__main__":
    main()
