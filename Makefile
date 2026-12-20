PYTHON ?= python3

.PHONY: test lint train benchmark sample clean

test:
	$(PYTHON) -m pytest -v

train:
	MPLBACKEND=Agg PYTHONPATH=src $(PYTHON) -m charlm.cli train --model wavenet --steps 2000

benchmark:
	MPLBACKEND=Agg PYTHONPATH=src $(PYTHON) -m charlm.benchmark --steps 1000

sample:
	PYTHONPATH=src $(PYTHON) -m charlm.cli sample --model wavenet --num-names 10

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ src/**/__pycache__ tests/__pycache__
