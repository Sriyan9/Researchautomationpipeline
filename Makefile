.PHONY: install demo test lint clean-demo

install:
	python -m pip install -e ".[dev]"

demo:
	python run_pipeline.py demo --output work/demo-run --force

test:
	python -m pytest

lint:
	python -m ruff check src run_pipeline.py tests

clean-demo:
	@echo "Remove work/demo-run manually after reviewing its contents."
