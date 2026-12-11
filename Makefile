.PHONY: help install verify verify-quick verify-refresh test run app data learn evaluate notebook report clean all

help:
	@echo "verify     ONE COMMAND to check the whole submission (cached: ~7s)"
	@echo "verify-quick   structural checks only, ~6s"
	@echo "verify-refresh re-run the evaluation sweep, then verify"
	@echo "install    install runtime + dev dependencies"
	@echo "test       run the test suite (incl. one test per hand-off)"
	@echo "run        one-command end-to-end pipeline run"
	@echo "app        launch the Streamlit front-desk terminal"
	@echo "data       generate the synthetic POS history"
	@echo "learn      re-estimate demand CPTs from that history"
	@echo "evaluate   paired ablation sweep across three load regimes"
	@echo "notebook   rebuild and execute Counterpoint_Complete.ipynb"
	@echo "report     render the technical report and design doc to PDF"
	@echo "all        verify + test + run"

install:
	pip install -r requirements-dev.txt

verify:
	python verify.py

verify-quick:
	python verify.py --quick

verify-refresh:
	python verify.py --refresh

test:
	pytest -q

run:
	python run_pipeline.py

app:
	streamlit run app.py

data:
	python run_pipeline.py --generate-data --days 540

learn: data
	python run_pipeline.py --learn

evaluate:
	python run_pipeline.py --evaluate --days 200

notebook:
	python tools/build_notebooks.py --execute

report:
	python tools/build_report_pdf.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache
	find . -type d -name .ipynb_checkpoints -exec rm -rf {} + 2>/dev/null || true

all: verify test run
