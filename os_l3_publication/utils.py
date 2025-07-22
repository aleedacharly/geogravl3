

"""Utils module."""

from .global_constants import constants

def print_constant(name: str):
    if hasattr(constants, name):
        value = getattr(constants, name)
        print(f"{name} = {value}")
    else:
        print(f"constant '{name}' not found.")
