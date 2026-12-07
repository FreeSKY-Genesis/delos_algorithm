.PHONY: install install-dev test docker clean

install:
	pip install -e ".[train]"

install-dev:
	pip install -e ".[train,dev]"

test:
	pytest -q

docker:
	docker build -t delos-algorithm .

clean:
	rm -rf build dist *.egg-info .pytest_cache
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
