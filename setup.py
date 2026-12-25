"""The default install stays pure Python. Request the optional C++ CPU kernels at build time."""

import os
import sys

from setuptools import Extension, setup

extensions = []
if os.environ.get("RA3D_BUILD_NATIVE") == "1":
    flags = ["/O2", "/fp:precise"] if sys.platform == "win32" else ["-O3", "-std=c++14", "-ffp-contract=off"]
    extensions.append(
        Extension("ra3d._native", ["src/ra3d/_native.cpp"], language="c++", extra_compile_args=flags)
    )
setup(ext_modules=extensions)
