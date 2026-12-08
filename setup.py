from pathlib import Path

from setuptools import find_packages, setup

BASE_DIR = Path(__file__).parent
README = (BASE_DIR / "README.md").read_text(encoding="utf-8")

setup(
    name="lpc",
    version="1.0.0",
    description="Training framework to reproduce latent point collapse experiments in deep classifiers",
    long_description=README,
    long_description_content_type="text/markdown",
    author="Luigi Sbailò",
    url="https://github.com/luigisbailo/lpc",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.5",
        "torchvision>=0.20",
        "numpy>=1.26",
        "scikit-learn>=1.6",
        "scipy>=1.15",
        # Entropy estimate of representations wider than 512 dimensions
        "faiss-gpu>=1.7; sys_platform == 'linux' and platform_machine == 'x86_64'",
        "PyYAML>=6.0",
    ],
    extras_require={
        # AutoAttack evaluation (scripts/eval_autoattack.py)
        "attacks": [
            "autoattack @ git+https://github.com/fra31/auto-attack@a39220048b3c9f2cca9a4d3a54604793c68eca7e"
        ],
        # Demo notebook (notebooks/lpc_demo.ipynb)
        "notebook": ["matplotlib>=3.7", "seaborn>=0.13", "jupyter>=1.0"],
    },
    include_package_data=True,
    license="Apache-2.0",
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    keywords="latent point collapse, neural collapse, deep learning, distributed training",
)
