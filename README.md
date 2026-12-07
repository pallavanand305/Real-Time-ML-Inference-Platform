# Real-Time ML Inference Platform

A Python-based ML inference platform codebase with FastAPI/serving, caching/streaming integrations, and MLOps tooling configured in the repository.

## What it does

- Contains source code under `src/` for a real-time inference platform (API/service components, supporting modules).
- Includes configuration and infrastructure assets for local/containerized workflows (`docker/`, `docker-compose.yaml`, `k8s/`, `terraform/`, `config/`).
- Includes tests (`tests/`), scripts (`scripts/`), and project tooling (`Makefile`, `pyproject.toml`, `pytest.ini`, pre-commit config).

## Tech stack

- Python 3.11+ (per project config)
- FastAPI / Uvicorn
- Redis, Kafka, MLflow, PostgreSQL/SQLAlchemy (dependencies)
- Prometheus/observability tooling (dependencies/config)
- Docker / Kubernetes / Terraform
- Pytest, Ruff/Black/Mypy (tooling)

## Project layout

- `src/` – application/source code
- `tests/` – tests
- `config/` – configuration files
- `docker/`, `docker-compose.yaml` – container/dev setup
- `k8s/`, `terraform/` – deployment/infrastructure assets
- `scripts/` – helper scripts
- `Makefile` – common commands

## Setup

### Prerequisites

- Python 3.11+
- Docker (optional, for compose/k8s workflows)

### Install

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Or use Poetry (project includes `pyproject.toml`):

```bash
poetry install
```

### Configure

```bash
copy .env.example .env
```

## Run

Use the `Makefile` targets and/or project scripts for the intended local workflow. For containerized services:

```bash
docker compose -f docker-compose.yaml up -d
```

## Usage example

After starting the API service configured by this project, call the exposed inference/health endpoints (see `src/` routes and config for exact paths/ports).

## Tests

```bash
pytest
```
