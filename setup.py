from setuptools import setup, find_packages

with open("README.MD", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="gaims",
    version="0.1.0",
    author="SimLeek",
    author_email="simulator.leek@example.com",
    description="Game-based AI Measurement System",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/simleek/gaims",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "matplotlib>=3.3.0",
    ],
    extras_require={
        "retro": [
            "stable-retro>=0.9.0",
            "pygame>=2.0.0",
            "Pillow>=8.0.0",
        ],
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "import-gaims=gaims.rom_importer:main",
            "play-gaims=gaims.console:main",
        ],
    },
)