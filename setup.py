import os
import re

from setuptools import find_packages, setup

install_requires = []

with open("requirements.txt") as fp:
    install_requires += [
        line for line in fp.readlines() if not re.search("^[-=#].*", line)
    ]

with open("requirements-dev.txt") as fp:
    dev_requires = fp.read().splitlines()

with open("README.md") as f:
    readme = f.read()

here = os.path.abspath(os.path.dirname(__file__))
# Get __version__ variable
exec(open(os.path.join(here, "rjt_rl", "_version.py")).read())

package_data = {
    "rjt_rl": [
        "rl/rewards/pre_model/*.pth",
        "rl/rewards/TADFVAE/trained_model/*.pt",
    ],
}

setup(
    name="RL-uncertainty",
    version=__version__,  # NOQA
    description="RL-uncertainty",
    long_description=readme,
    author="Xinxin Niu",
    author_email="coming soon",
    url="coming soon",
    packages=(
        find_packages(include=["rjt_rl", "rjt_rl.*"])
        + find_packages("chemprop-uncertainty")
    ),
    package_dir={"chemprop": "chemprop-uncertainty/chemprop"},
    python_requires=">=3.12,<3.13",
    install_requires=install_requires,
    extras_require={"dev": dev_requires},
    include_package_data=True,
    package_data=package_data,
)
