Development
===============

This page describes how to set up a development environment, how changes
move from a branch to a release, and which checks must pass on the way.

Setup
-----

The project uses `uv <https://docs.astral.sh/uv/>`_ for environment and
dependency management. Clone and install all development tools with:

.. code-block:: console

   git clone https://github.com/dtudk/nest-soc.git
   cd nest-soc
   uv sync --group dev

This creates a virtual environment with every tool version pinned in
``uv.lock``. Run commands inside it with ``uv run``, e.g. ``uv run python``.

Branches and pull requests
--------------------------

In short: **work on a feature branch, open a pull request into** ``dev``,
**and** ``dev`` **is released into** ``main``. Nobody pushes directly to
``dev`` or ``main``; every change arrives through a reviewed pull request.

.. code-block:: text

   feature/my-change ──PR, 1 approval──▶ dev ──release PR, 2 approvals──▶ main
                                                                           ▲
   bug-fix/my-fix ───────────────────PR, 2 approvals───────────────────────┘
                     (then merge main back into dev)

The branches
^^^^^^^^^^^^

``main``
   The released code: what users install. It only changes through a release
   from ``dev`` or an urgent bug fix.

``dev``
   The integration branch, where finished features are collected and tested
   together before a release. New work starts from here.

``feature/<short-name>``
   One branch per change (a new model, a solver option, a docs update...),
   branched off ``dev``, e.g. ``feature/cell-class``. Keep it focused on one
   topic, so it is easy to review.

``bug-fix/<short-name>``
   A fix for a bug in a release that cannot wait for the next one, branched
   off ``main``.

Everyday work: feature → dev
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. Update ``dev`` and branch off it:

   .. code-block:: console

      git switch dev
      git pull
      git switch -c feature/my-change

2. Commit your work and push the branch to GitHub. Run the checks below
   before you push; CI runs them again on the pull request.
3. Open a pull request **into** ``dev``. The default template asks for a
   summary, the changes, and how they were tested; fill it in, and explain any
   results that change on purpose.
4. Someone **other than the author** approves it. One approval is enough.
5. Answer the review: every comment thread must be resolved before merging.
   If you push new commits after an approval, the approval is dismissed and
   the reviewer approves the latest version again.
6. Merge when CI is green. Any merge method is allowed into ``dev`` (merge,
   squash or rebase); squash keeps the history of ``dev`` short for branches
   with many small commits.

If ``dev`` moved on while you worked, merge ``dev`` into your branch (or
rebase on it) and fix any conflicts on your branch, not in ``dev``.

Releases: dev → main
^^^^^^^^^^^^^^^^^^^^

When ``dev`` holds a set of changes worth releasing:

1. Update the version number in ``pyproject.toml`` (and ``release`` in
   ``docs/source/conf.py``) on ``dev``, through a normal feature pull request.
2. Open a pull request from ``dev`` **into** ``main`` with the release
   template: add ``?template=main.md`` to the GitHub "compare" URL. List the
   main changes since the last release.
3. It needs **two approvals**, and the collaborators are expected to approve
   every release. As for ``dev``, all threads must be resolved, and new pushes
   dismiss earlier approvals.
4. Merge it with a **merge commit**; squash and rebase are not allowed into
   ``main``, so the release keeps the history of ``dev``.

Urgent fixes: bug-fix → main
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A bug in the released code that cannot wait for the next release:

1. Branch ``bug-fix/<short-name>`` off ``main`` and fix it there.
2. Open a pull request into ``main`` with the ``main.md`` template; it needs two
   approvals, like a release.
3. After merging, bring the fix into ``dev`` too: merge ``main`` into ``dev``
   (through a pull request), so the next release does not undo it.

What GitHub enforces
^^^^^^^^^^^^^^^^^^^^

The rules above are not only conventions. The branch rulesets (kept in
``.github/rulesets``) and the workflows in ``.github/workflows`` enforce them:

- ``dev`` and ``main`` cannot be deleted or force-pushed, and only take
  changes through pull requests.
- Pull requests need approvals (1 into ``dev``, 2 into ``main``), resolved
  review threads, and an approval of the latest push.
- A pull request into ``main`` must come from ``dev`` or a ``bug-fix/*``
  branch of this repository; the "Source branch" check fails for anything
  else, e.g. a feature branch. Open it into ``dev`` instead.
- Only merge commits are allowed into ``main``.

Issues
^^^^^^

Report bugs and ask for features with the issue templates on GitHub ("Bug
report", "Feature request"). Link the issue from the pull request that resolves
it with ``Closes #<number>``, so it is closed when the pull request is merged.

Checks
------

Run these before pushing. CI (``.github/workflows/ci.yml``) runs the lint,
type, dependency and test checks, and builds the package, on every pull
request and on every push to ``dev`` and ``main``. The format check and the
docs build are not part of CI, so run them yourself.

Linting and formatting
^^^^^^^^^^^^^^^^^^^^^^

Ruff is used for linting and formatting:

.. code-block:: console

   uv run ruff check .
   uv run ruff format --check .

``uv run ruff format .`` formats the code in place.

Type checking
^^^^^^^^^^^^^^

.. code-block:: console

   uv run ty check

Dependencies
^^^^^^^^^^^^

`deptry <https://deptry.com/>`_ checks that all declared dependencies
are used and all imports are declared:

.. code-block:: console

   uv run deptry .

Tests
^^^^^

.. code-block:: console

   uv run pytest

Documentation
-------------

The documentation is built with Sphinx and published to Read the Docs, which
also builds a preview for every pull request. Build it locally with the same
strictness Read the Docs uses (warnings are errors):

.. code-block:: console

   uv run sphinx-build -W -b html docs/source docs/build/html

New public functions and classes are documented automatically from their
docstrings via sphinx-autoapi — no manual pages needed. Use Google- or
NumPy-style docstrings; napoleon renders both.

The tutorials and additional examples are taken from the ``examples`` folder
on every build: notebooks are shown with their saved outputs (they are not run
during the build), so run a notebook and save it before committing a change to
it.
