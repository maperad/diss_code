import re
import random
import torch
import os
import numpy as np
import yaml
import pickle


def flatten_dict(
        d: dict, parent_key: str = '', sep: str = '_',
        flatten_lists: bool = False
) -> dict:
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(
                v, new_key, sep=sep, flatten_lists=flatten_lists
            ).items())
        elif isinstance(v, list):
            if flatten_lists:
                for i, item in enumerate(v):
                    items.append((f"{new_key}_{i}", item))
            else:
                items.append((new_key, v))
        else:
            items.append((new_key, v))
    return dict(items)


def flatten_list(ls: list) -> list:
    return [item for sublist in ls for item in sublist]


def extract_letters(input_string: str) -> str:
    # Define the regex pattern for letters only
    pattern = r"[a-zA-Z]"

    # Find all matches in the input string
    matches = re.findall(pattern, input_string)

    # Join the matches into a single string
    result = ''.join(matches)

    return result


def ensure_reproduciblity(seed: int = 42) -> None:
    '''
    Sets the seed for various random number generators
    and only use determinisic CUDA algorithms.
    '''
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    # Set a fixed value for the hash seed
    os.environ['PYTHONHASHSEED'] = str(seed)

    # When running on the CuDNN backend, further options must be set
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def yaml_dump(data, file_path: str) -> None:
    with open(file_path, 'w') as file:
        yaml.dump(data, file)


def load_pickled_file(file_path):
    """
    Load a pickled file from the given file path.

    Parameters:
        file_path (str): The path to the pickled file.

    Returns:
        object: The Python object stored in the pickled file.

    Raises:
        FileNotFoundError: If the file does not exist.
        pickle.UnpicklingError: If the file cannot be unpickled.
    """
    try:
        with open(file_path, 'rb') as file:
            data = pickle.load(file)
        return data
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}.")
        raise
    except pickle.UnpicklingError:
        print((
            "Error: The file could not be unpickled. "
            "Ensure it is a valid pickle file."
        ))
        raise
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        raise


def save_pickled_file(data, file_path):
    """
    Save a Python object to a pickled file at the given file path.

    Parameters:
        data (object): The Python object to be pickled.
        file_path (str): The path where the pickled file will be saved.

    Raises:
        IOError: If there is an error writing to the file.
    """
    try:
        with open(file_path, 'wb') as file:
            pickle.dump(data, file)
    except IOError:
        print(f"Error: Could not write to file at {file_path}.")
        raise
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        raise


def key_value_switch(mapping):
    '''
    Switch key and value in dictionary.
    '''
    return {v: k for k, v in mapping.items()}


def dict_arrays_to_tensors(data_dict):
    '''
    Convert dictionary with arrays to dictionary with tensors.
    '''
    return {
        k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v
        for k, v in data_dict.items()
    }