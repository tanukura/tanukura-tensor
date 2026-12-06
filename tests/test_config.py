"""The shipped tensor.example.toml must be internally consistent.

Config drift is silent: a typo in `executor_model`, or a model whose licence is not on the
allow-list, only shows up when a swap is attempted on real hardware. These checks are cheap.
"""

from pathlib import Path

import pytest

from tanukura_tensor.catalog import ALLOWED_LICENSES
from tanukura_tensor.config import load_settings

EXAMPLE = Path(__file__).resolve().parents[1] / "tensor.example.toml"


@pytest.fixture(scope="module")
def example():
    return load_settings(EXAMPLE)


def test_executor_is_a_declared_model(example):
    """`local.executor_model` must be the served_name of a [models.*] entry."""
    served = {m.served_name for m in example.models.values()}
    assert example.local.executor_model in served, (
        f"executor_model {example.local.executor_model!r} matches no served_name in {sorted(served)}")


def test_compiler_model_is_a_declared_model(example):
    served = {m.served_name for m in example.models.values()}
    assert example.compiler.model in served


def test_local_models_are_permissively_licensed(example):
    """A GGUF the local host can load must carry a licence the allow-list accepts."""
    bad = [k for k, m in example.models.items() if "lmstudio" in m.runtimes and m.license not in ALLOWED_LICENSES]
    assert not bad, f"{bad}: LM Studio-loadable models with a non-permissive licence"


def test_example_paths_are_relative_to_the_models_dir(example):
    """GGUF paths are handed to `lms load`, so they are repo-relative, never absolute."""
    for k, m in example.models.items():
        if "lmstudio" in m.runtimes:
            assert not Path(m.path).is_absolute(), f"{k}: {m.path} must be relative to LM Studio's models dir"
            assert m.path.endswith(".gguf"), f"{k}: {m.path} is not a GGUF"
