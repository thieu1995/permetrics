# Contributing to Permetrics

We appreciate your interest in contributing to Permetrics! This guide details how to contribute in a way that is efficient for everyone.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [How Can I Contribute?](#how-can-i-contribute)
- [Pull Requests](#pull-requests)
- [Issue Tracking](#issue-tracking)

## Code of Conduct

All contributors are expected to adhere to the project's [Code of Conduct](CODE_OF_CONDUCT.md). Please read the document before contributing. 

## Getting Started

1. Fork the project repository and clone your fork. If your fork contains only
   the default branch, fetch the development branch from the upstream repository.

    ```
    git clone https://github.com/YOUR-USERNAME/permetrics.git
    cd permetrics
    git remote add upstream https://github.com/thieu1995/permetrics.git
    git fetch upstream dev/2.2.0
    ```

2. Start from the target branch. For the 2.2.0 development cycle, use `dev/2.2.0`.

    ```
    git switch -c name-of-your-branch upstream/dev/2.2.0
    ```

3. Make your changes and commit them:

    ```
    git commit -m "Detailed commit message"
    ```

4. Push your changes to your fork:

    ```
    git push origin name-of-your-branch
    ```

5. Create a pull request from your branch to the same target branch in `thieu1995/permetrics`.

## How Can I Contribute?

Here are some ways to contribute:

- Improve documentation
- Fix bugs or add new features
- Write tutorials or blog posts
- Review code submissions
- Test the application and report issues

Use Python 3.8 or newer in a virtual environment. From the repository root,
install the development dependencies and run the same checks as CI.

```bash
python -m pip install -e ".[dev]"
python -m pytest -W error --doctest-modules tests/
python -m flake8 permetrics tests setup.py
python -W error .github/scripts/check_examples.py
```

Build the documentation in a separate Python 3.11 or newer environment for Sphinx.
Run the following commands from the repository root.

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -W -b html docs/source docs/build/html
```

## Pull Requests

[Pull requests](https://github.com/thieu1995/permetrics/pulls) are the best way to propose changes to the codebase. We actively welcome your pull requests:

1. Fork the repo and create your branch from the target branch.
2. If you've added code that should be tested, add tests.
3. If you've changed APIs, update the documentation.
4. Ensure the test suite passes.
5. Issue that pull request!

## Issue Tracking

We use [GitHub issues](https://github.com/thieu1995/permetrics/issues) to track public bugs and requests. Please ensure your description is clear and has 
sufficient 
instructions to be able to reproduce the issue.

## Any questions?

Don't hesitate to contact us if you have any questions. Contact [@thieu1995](mailto:nguyenthieu2102@gmail.com)
or ask your question on issues.

Thank you for your contributions!
