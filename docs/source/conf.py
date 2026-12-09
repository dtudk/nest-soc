# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import ast
import shutil
from pathlib import Path

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "nest"
copyright = "2026, Danmark Tekniske Universitet"
author = "Rafael Nogueira Nakashima, Javid Beyrami, Oliver Lebtien Mohr"
release = "0.4.0"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "autoapi.extension",
    "sphinx.ext.napoleon",
    "myst_nb",  # Markdown and notebooks (includes myst_parser)
    "sphinx_copybutton",
]

# Copy button on code blocks: leave out console/REPL prompts and output lines
copybutton_exclude = ".linenos, .gp, .go"

# Notebooks are shown with their stored outputs, not run during the build
nb_execution_mode = "off"

# Math in Markdown and notebooks as in Jupyter: $inline$, $$display$$, and
# LaTeX environments such as \begin{align}
myst_enable_extensions = ["dollarmath", "amsmath"]

templates_path = ["_templates"]
exclude_patterns = ["**/.ipynb_checkpoints"]


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"

# -- Auto-api setup ----------------------------------------------------------

autoapi_dirs = ["../../nest"]
# nest.grad._marching_cell (old channel-marching gradients) is kept for porting only
autoapi_ignore = ["*/grad/_marching_cell.py"]
autoapi_template_dir = "_templates/autoapi"  # index.rst lists subpackages next to nest
autoapi_options = [
    "members",
    "undoc-members",
    "private-members",
    "show-inheritance",
    "show-module-summary",
    "special-members",
]  # default minus 'imported-members'


def _skip_private(app, what, name, obj, skip, options):
    # "private-members" is needed for the nested _<method>_grad_<v> gradients,
    # but other private members and modules (e.g. nest.grad._utils) are hidden.
    short_name = name.rsplit(".", 1)[-1]
    private = short_name.startswith("_") and not short_name.startswith("__")
    if private and (what != "method" or "_grad_" not in short_name):
        return True
    return skip


def setup(app):
    app.connect("autoapi-skip-member", _skip_private)


# -- Examples ----------------------------------------------------------------
# The examples live in <repo>/examples, outside the Sphinx source folder. They are
# copied (notebooks and the data they link to) or included (scripts) into
# docs/source/examples on every build; that folder is generated and not tracked.

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
_GENERATED = Path(__file__).resolve().parent / "examples"


def _script_page(script: Path) -> str:
    """
    Page of an example script: its docstring, then its source.

    Returns
    -------
    str
        The page in reStructuredText.
    """
    doc = ast.get_docstring(ast.parse(script.read_text(encoding="utf-8"))) or ""
    title = script.name
    return "\n".join(
        [
            title,
            "=" * len(title),
            "",
            doc.strip(),
            "",
            f"Run it from the repository root with ``python -m examples.{script.stem}``.",
            "",
            f".. literalinclude:: ../../../../examples/{script.name}",
            "   :language: python",
            "",
        ]
    )


def _generate_examples() -> None:
    shutil.rmtree(_GENERATED, ignore_errors=True)
    shutil.copytree(
        _EXAMPLES / "tutorials",
        _GENERATED / "tutorials",
        # notebooks and their figures/, not checkpoints, results or local scripts
        ignore=shutil.ignore_patterns(".ipynb_checkpoints", "tutorial_results", "*.py"),
    )
    shutil.copytree(_EXAMPLES / "data", _GENERATED / "data")
    scripts = _GENERATED / "scripts"
    scripts.mkdir()
    for script in sorted(_EXAMPLES.glob("*.py")):
        if script.name != "__init__.py":
            (scripts / f"{script.stem}.rst").write_text(
                _script_page(script), encoding="utf-8"
            )


_generate_examples()
