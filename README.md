# investments-project
Code for the project in FIN-405

## Setup

This project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies. You only need to do this once.

**1. Install uv** (if you don't have it):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Then restart your terminal so the `uv` command is available.

**2. Clone the repo and enter the project folder:**
```bash
git clone https://github.com/philippweder/investments-project
cd investments-project
```

**3. Create the virtual environment and install dependencies:**
```bash
uv sync
```
This automatically uses Python 3.12 and installs everything listed in `pyproject.toml`.

## Running the code

```bash
uv run main.py
```

`uv run` activates the environment for you — no need to manually activate it. Run this command from the project root whenever you want to execute the script.

## Adding a new dependency

If you need to install a package (e.g. `pandas`):
```bash
uv add pandas
```
Then commit the updated `pyproject.toml` and `uv.lock` files so everyone stays in sync.
