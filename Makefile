.PHONY: help install eda baseline reproduce-v59 assets check clean
PY ?= py -3 -X utf8
export PYTHONPATH := src

help:
	@echo "make install        install requirements"
	@echo "make eda            dataset report"
	@echo "make baseline       5-fold LightGBM baseline"
	@echo "make reproduce-v59  stack and gate against reference"
	@echo "make assets         rewrite the SHA256 asset manifest"
	@echo "make check          same as reproduce-v59 (CI entry)"

install:
	$(PY) -m pip install -r requirements.txt

eda:
	$(PY) -m fraud.run eda

baseline:
	$(PY) -m fraud.run baseline

reproduce-v59:
	$(PY) -m fraud.run reproduce-v59 --check

check: reproduce-v59

assets:
	$(PY) -m fraud.assets write

clean:
	rm -rf outputs/__pycache__ src/fraud/__pycache__
