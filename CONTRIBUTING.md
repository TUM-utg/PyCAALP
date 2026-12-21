# Contributing to PyCAALP

Contributions are welcome: bug reports, fixes, new examples and extensions. [`EXTENDING.md`](EXTENDING.md) explains how the code is organized and where common extensions fit.

Parts of PyCAALP were developed with AI coding assistants; all changes are reviewed and tested by the maintainers.

## How to contribute

1. Fork the repository and create a branch for your change.
2. Install it with `pip install -e ".[dev]"` (add `stl` for the DoF matrices and CAD figures: `pip install -e ".[dev,stl]"`).
3. Run `pytest` before and after your change. The full suite takes about 5 minutes.
4. Open a pull request against `main`. Describe what the change does and why, and how you checked it.

The documentation site is built with MkDocs from `docs/` and the docstrings: `pip install -e ".[docs]"`, then `mkdocs serve` shows it at http://127.0.0.1:8000 while you edit. The build in CI uses `mkdocs build --strict`, so a broken link or a docstring that does not match its function fails it.

Keep a pull request to one topic. If it changes results (edge counts, plans, objective values), say so in the description, and update the outputs in `examples/README.md`.

## Rules for every contribution

These hold whether you write the code yourself or with an AI assistant.

- **You are responsible for every line you submit.** Read and understand it, and be ready to explain it in the review.
- **Tests must pass, and new behavior needs a test.**
- **Do not change a test only to make it pass.** If a test is wrong, explain in the pull request why, and what the correct expectation is.
- **Disclose AI use** in the pull request: which parts were written or changed with an AI assistant.
- **Only report results that were actually run.** Numbers, tables and figures in the code, the documentation and the pull request must come from a run of the code in the pull request, not be estimated or generated.
- **Only add data you may publish.** CAD files, part numbers and other industrial data need the owner's permission before they go into the repository.
