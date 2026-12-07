PREFIX ?= /usr/local

.PHONY: install install-dev test lint check docker assets install-completions install-man clean

install:
	pip install -e ".[train]"

install-dev:
	pip install -e ".[train,dev]"

test:
	pytest -q

lint:
	ruff check .

check:
	./scripts/check.sh

assets:
	python scripts/make_network_figure.py

docker:
	docker build -t delos-algorithm .

install-completions:
	install -d $(DESTDIR)$(PREFIX)/share/bash-completion/completions
	install -m 0644 completions/delos-train.bash $(DESTDIR)$(PREFIX)/share/bash-completion/completions/delos-train
	install -d $(DESTDIR)$(PREFIX)/share/zsh/site-functions
	install -m 0644 completions/_delos-train $(DESTDIR)$(PREFIX)/share/zsh/site-functions/_delos-train
	install -d $(DESTDIR)$(PREFIX)/share/fish/vendor_completions.d
	install -m 0644 completions/delos-train.fish $(DESTDIR)$(PREFIX)/share/fish/vendor_completions.d/delos-train.fish

install-man:
	install -d $(DESTDIR)$(PREFIX)/share/man/man1
	install -m 0644 man/delos-train.1 $(DESTDIR)$(PREFIX)/share/man/man1/delos-train.1

clean:
	rm -rf build dist *.egg-info .pytest_cache
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
