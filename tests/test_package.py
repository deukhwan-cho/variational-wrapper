"""Packaging: the public API exists and importing the package pulls in no optional dependency."""
import subprocess
import sys

import variational_wrapper as vw


def test_public_api():
    for name in vw.__all__:
        assert hasattr(vw, name)
    assert vw.__version__ == "0.1.0"


def test_import_does_not_load_optional_frameworks():
    code = ("import sys, variational_wrapper; "
            "bad = [m for m in ('torch', 'tabpfn', 'typesafe_sdk', 'sklearn', 'pandas', 'matplotlib', 'jax') "
            "if m in sys.modules]; print(bad); assert not bad")
    subprocess.run([sys.executable, "-c", code], check=True)
