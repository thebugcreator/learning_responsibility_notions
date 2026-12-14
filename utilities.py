import polars as pl
import numpy as np
import random
import torch
import yaml

def cartesian_product(a:list, b:list) -> list:
    results = list()
    for ap in a:
        for bp in b:
            results.append([ap,bp])
    return results

def refine_directory_path(path:str) -> str:
    if path[-1] != "/":
        path    =  f"{path}/"
    return path

def check_path(path:str):
    from pathlib import Path
    path    = refine_directory_path(path)
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def clean_dir(path:str):
    from pathlib import Path
    Path(path).mkdir(parents=True, exist_ok=True)
    for file in Path(path).glob("*"):
        if file.is_file():
            file.unlink()


def get_files_from_directory(path:str, extension:str) -> list:
    import glob
    path    = refine_directory_path(path)
    all_files   = glob.glob(path + extension)
    return all_files

def balance_df(input_df:pl.DataFrame, on:str, seed=14, oversample=False):
    base    = 0 if oversample else -1
    counts  = input_df.select(pl.col(on).value_counts(sort=True)).to_series()
    return pl.concat([input_df.filter(pl.col(on)==item[on]).sample(counts[base]["count"], seed=seed, with_replacement=oversample) for item in counts], how="vertical")



def sample_df_by_class(input_df:pl.DataFrame, on:str, n:int, seed=14):
    classes = input_df.select(on).unique().to_series()
    results = []
    for _class in classes:
        candidates  = input_df.filter(pl.col(on)==_class)
        if candidates.shape[0] > n:
            candidates  = candidates.sample(n, seed=seed)
        results.append(candidates)
    return pl.concat(results, how="vertical")


def set_random_seeds(seed: int = 14):
    random.seed(seed)
    np.random.seed(seed)
    pl.set_random_seed(14)
    return

def get_torch_device():
    device  = "cpu"
    if torch.cuda.is_available():
        device  = "cuda"
    elif torch.backends.mps.is_available():
        device  = "mps"
    return torch.device(device)

def load_yaml(filepath:str):
    with open(filepath) as stream:
        try:
            return yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            return exc
    return

def partition_data(df_in: pl.DataFrame, random_state=14) -> tuple :
    df          = df_in.select(df_in.columns[2:]) # Ignore the descriptive variables
    df          = df.sample(fraction=1, shuffle=True, seed=random_state)
    portions    = np.linspace(0, df.height, 11, dtype=int)
    df_train    = balance_df(df[portions[0]:portions[8]], on="label", oversample=True)
    df_train    = df_train.sample(fraction=1, shuffle=True, seed=random_state)
    df_dev      = df[portions[8]:portions[9]]
    df_dev      = df_dev.sample(fraction=1, shuffle=True, seed=random_state)
    df_test     = df[portions[9]:portions[-1]]
    return df_train, df_dev, df_test
