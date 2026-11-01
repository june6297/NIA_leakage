"""Reuse the sealed training function with a private model-builder binding.

Only its global dictionary is copied. The function bytecode and every other
dependency remain the reviewed engine, and the original module is not mutated.
"""
from __future__ import annotations

from types import FunctionType

from leakage_72.src import training as engine
from .core import require_model
from .models import build_model


def bound_training(model_name: str):
    require_model(model_name)

    def selected_builder(input_mode, metadata_dim=None, pretrained=True):
        return build_model(model_name, input_mode=input_mode,
                           metadata_dim=metadata_dim, pretrained=pretrained)

    namespace = dict(engine.run_training.__globals__)
    namespace["build_model"] = selected_builder
    bound = FunctionType(engine.run_training.__code__, namespace,
                         engine.run_training.__name__, engine.run_training.__defaults__,
                         engine.run_training.__closure__)
    bound.__kwdefaults__ = engine.run_training.__kwdefaults__
    return bound


def run_training(**kwargs):
    identity = kwargs["identity"]
    if kwargs["common"].model["name"] != identity.model_name:
        raise ValueError("identity/model recipe mismatch")
    return bound_training(identity.model_name)(**kwargs)
