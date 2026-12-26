#!/usr/bin/env python
# Created by "Thieu" at 13:24, 27/02/2022 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

import setuptools
import os
import re
import sys


def get_version():
    init_path = os.path.join(os.path.dirname(__file__), 'permetrics', '__init__.py')
    with open(init_path, 'r', encoding='utf-8') as f:
        init_content = f.read()
    version_match = re.search(r"^__version__ = ['\"]([^'\"]+)['\"]", init_content, re.M)
    if version_match:
        return version_match.group(1)
    raise RuntimeError("Unable to find version string.")


def readme(version):
    """Resolve repository links in the package description displayed by PyPI."""
    with open('README.md', encoding='utf-8') as f:
        markdown = f.read()

    def repository_link(match):
        path = match.group(1).lstrip("/")
        kind = "tree" if path.endswith("/") else "blob"
        return f"](https://github.com/thieu1995/permetrics/{kind}/v{version}/{path})"

    return re.sub(r"\]\((?![a-zA-Z]+:|#)([^)\s]+)\)", repository_link, markdown)


version = get_version()


setuptools.setup(
    name="permetrics",
    version=version,
    author="Thieu",
    author_email="nguyenthieu2102@gmail.com",
    description="PerMetrics: A Framework of Performance Metrics for Machine Learning Models",
    long_description=readme(version),
    long_description_content_type="text/markdown",
    keywords=["regression", "classification", "multi-label classification", "clustering", "ranking", "information retrieval", "metrics", "performance metrics",
              "forecasting", "time series", "probabilistic forecasts", "mase", "rmsse", "crps",
              "anomaly detection", "outlier detection", "range precision", "range recall", "vus-pr",
              "dimensionality reduction", "association rules", "segmentation", "distributions", "feature selection",
              "recommendation", "object detection", "survival analysis", "fairness", "calibration", "image quality", "text generation",
              "signal processing", "signal reconstruction", "reinforcement learning", "off-policy evaluation",
              "rmse", "mae", "mape", "nse", "nash-sutcliffe-efficiency", "willmott-index",
              "precision", "accuracy", "recall", "f1 score", "pearson correlation coefficient",
              "r2", "Kling-Gupta Efficiency", "Gini Coefficient", "Matthews Correlation Coefficient",
              "Cohen's Kappa score", "Jaccard score", "ROC-AUC", "mutual information", "rand score",
              "Davies Bouldin score", "completeness score", "Silhouette Coefficient score",
              "V-measure score", "Folkes Mallows score", "Czekanowski-Dice score", "Huber Gamma score",
              "Kulczynski score", "McNemar score", "Phi score", "Rogers-Tanimoto score", "Russel-Rao score",
              "Sokal-Sneath score", "confusion matrix", "pearson correlation coefficient (PCC)",
              "spearman correlation coefficient (SCC)", "Performance analysis"],
    url="https://github.com/thieu1995/permetrics",
    project_urls={
        'Documentation': 'https://permetrics.readthedocs.io/',
        'Source Code': 'https://github.com/thieu1995/permetrics',
        'Bug Tracker': 'https://github.com/thieu1995/permetrics/issues',
        'Change Log': 'https://github.com/thieu1995/permetrics/blob/master/ChangeLog.md',
        'Forum': 'https://t.me/+fRVCJGuGJg1mNDg1',
    },
    packages=setuptools.find_packages(exclude=['tests*', 'examples*']),
    include_package_data=True,
    # Python 3.8's last setuptools predates the PEP 639 license_expression keyword.
    **({"license": "GPL-3.0-only"} if sys.version_info < (3, 9) else {"license_expression": "GPL-3.0-only"}),
    license_files=["LICENSE"],
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Intended Audience :: Information Technology",
        "Intended Audience :: Science/Research",
        "Natural Language :: English",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Topic :: System :: Benchmark",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "Topic :: Scientific/Engineering :: Visualization",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Software Development :: Build Tools",
        "Topic :: Software Development :: Libraries",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Utilities",
    ],
    install_requires=["numpy>=1.24.4", "scipy>=1.10.1"],
    extras_require={
        "dev": ["pytest>=8.3.5", "pytest-cov>=5.0", "flake8>=6.0.0", "scikit-learn>=1.3.2"],
    },
    python_requires='>=3.8',
)
