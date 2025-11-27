import pandas as pd
import sys
import yaml
import os

## load parameters from yaml

params = yaml.safe_load(open("params.yaml"))["preprocess"]


def preprocess(input_path, output_path):
    data = pd.read_csv(input_path)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    data.to_parquet(output_path, index=False)
    print(f"preprocess data is saves to {output_path}")


if __name__ == "__main__":
    preprocess(params["input"], params["output"])
