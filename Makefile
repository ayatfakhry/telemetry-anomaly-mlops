.PHONY: help install data train test lint serve report docker
help:
	@echo "install data train test lint serve report docker"
install:
	pip install -e ".[dev]"
data:
	telwatch fetch-data
train:
	telwatch pipeline
test:
	python -m pytest
lint:
	ruff check src tests scripts
serve:
	telwatch serve
report:
	python scripts/sensitivity.py && python scripts/make_report.py
docker:
	docker build -t telwatch .
