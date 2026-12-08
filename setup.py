import os
import re

from setuptools import find_packages, setup


# Recommendations from https://packaging.python.org/
here = os.path.abspath(os.path.dirname(__file__))
with open(os.path.join(here, "README.md"), encoding="utf-8") as f:
    long_description = f.read()


def read(*parts):
    with open(os.path.join(here, *parts), "r") as fp:
        return fp.read()


def find_version(*file_paths):
    version_file = read(*file_paths)
    version_match = re.search(r"^__version__ = ['\"]([^'\"]*)['\"]", version_file, re.M)
    if version_match:
        return version_match.group(1)
    raise RuntimeError("Unable to find version string.")


setup(
    name="te3nn",
    version=find_version("te3nn", "__init__.py"),
    description="T-e3nn: An Accelerated Equivariant Tensor-Product Library with Unified Magnetic Symmetry for Materials.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Hongyu-yu/T-e3nn",
    packages=find_packages(include=["te3nn", "te3nn.*"]),
    install_requires=[
        "sympy>=1.12",
        "scipy>=1.11",
        "torch>=2.0.0",
        "opt_einsum_fx>=0.1.4",
    ],
    extras_require={
        "dev": [
            "pytest",
            "pre-commit",
        ],
    },
    include_package_data=True,
    classifiers=[
        "Programming Language :: Python",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: MIT License",
        "Operating System :: POSIX",
        "Operating System :: MacOS",
    ],
    python_requires=">=3.10",
    license="MIT",
    license_files=["LICENSE"],
)
