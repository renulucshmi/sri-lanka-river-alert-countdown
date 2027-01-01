"""Writes the exact package versions of this computer to package_versions.txt.
Run:  python src/save_versions.py
"""
import platform
from importlib.metadata import PackageNotFoundError, version

PACKAGES = ["pandas", "numpy", "scipy", "scikit-learn", "scikit-survival", "interpret-core", "catboost", "lightgbm",
            "shap", "matplotlib", "joblib", "requests", "streamlit", "altair", "notebook", "nbconvert", "ipykernel"]

with open("package_versions.txt", "w") as f:
    f.write(f"# Python {platform.python_version()}\n")
    for name in PACKAGES:
        try:
            f.write(f"{name}=={version(name)}\n")
        except PackageNotFoundError:
            print("not installed:", name)
print(open("package_versions.txt").read())
