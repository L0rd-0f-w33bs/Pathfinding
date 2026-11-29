# Makefile - thin wrapper around tasks.py (only needed when `make` exists).
# Without make, run: python3 tasks.py <target>

PY ?= python3
ALGO ?= astar
SCEN ?= Data/8room_000.map.scen
LIMIT ?= 0
ALGOS ?= astar
RUNS ?= 1
OUT ?= results/benchmark.csv

.DEFAULT_GOAL := help
.PHONY: help check-python test verify reproduce run bench install package clean

help: ## Show available targets
	@$(PY) tasks.py help

check-python: ## Check Python >= 3.10
	@$(PY) -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" \
		|| { echo "Python >= 3.10 required, found $$($(PY) -V)"; exit 1; }

test: check-python ## Run the full unit test suite
	@$(PY) tasks.py test

verify: check-python ## Check Data/ integrity
	@$(PY) tasks.py verify

reproduce: check-python ## verify + test
	@$(PY) tasks.py reproduce

run: check-python ## make run ALGO=astar SCEN=... LIMIT=3
	@ALGO=$(ALGO) SCEN=$(SCEN) LIMIT=$(LIMIT) $(PY) tasks.py run

bench: check-python ## make bench ALGOS="astar thetastar" RUNS=1
	@ALGOS="$(ALGOS)" RUNS=$(RUNS) OUT=$(OUT) $(PY) tasks.py bench

install: ## pip install -e .
	@$(PY) tasks.py install

package: ## Build wheel + sdist
	@$(PY) tasks.py package

clean: ## Remove caches and build artifacts
	@$(PY) tasks.py clean
