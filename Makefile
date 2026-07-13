.PHONY: test test-fast baselines evaluate plots sybil-baselines sybil-evaluate sybil-landscape sybil-plots sybil-power sybil-pilot-dry latex-report ec-paper

PYTHON ?= python3
PYTEST_ENV = PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

test:
	$(PYTEST_ENV) $(PYTHON) -m pytest tests/ -q -p no:cacheprovider

test-fast:
	$(PYTEST_ENV) GATE_FAST=1 $(PYTHON) -m pytest tests/ -q -p no:cacheprovider

baselines:
	$(PYTHON) -m runner.run_baselines --output results/harness_baselines_v2.jsonl --seeds 0:100 --include-skip

evaluate:
	$(PYTHON) -m analysis.evaluate results/harness_baselines_v2.jsonl --summary-csv reports/data/harness_baselines_summary.csv --audit-json reports/data/harness_baselines_audit.json

plots:
	$(PYTHON) -m analysis.plot_results --baseline-summary reports/data/harness_baselines_summary.csv --legacy-log results/diagnostic_vcg_low_cost_reasoning.jsonl --output-dir reports/figures

sybil-baselines:
	$(PYTHON) -m runner.run_sybil_baselines configs/sybil_games_pilot.json --seeds 0:100 --output results/sybil_games_harness_v3.jsonl

sybil-evaluate:
	$(PYTHON) -m analysis.sybil_suite results/sybil_games_harness_v3.jsonl --summary-csv reports/data/sybil_games_harness_summary.csv --pairs-csv reports/data/sybil_games_harness_pairs.csv --audit-json reports/data/sybil_games_harness_audit.json

sybil-landscape:
	$(PYTHON) -m analysis.oracle_landscape --seeds 0:100 --rhos 0:1.2:0.1 --summary-csv reports/data/sybil_games_oracle_landscape.csv --output-dir reports/figures/sybil-games

sybil-plots:
	$(PYTHON) -m analysis.plot_sybil_suite --summary-csv reports/data/sybil_games_harness_summary.csv --pairs-csv reports/data/sybil_games_harness_pairs.csv --audit-json reports/data/sybil_games_harness_audit.json --data-kind harness_baseline --output-dir reports/figures/sybil-games

sybil-power:
	$(PYTHON) -m analysis.power_hint_design --output-dir reports/figures/sybil-games --data-csv reports/data/hint_design_power.csv

sybil-pilot-dry:
	$(PYTHON) -m runner.sybil_suite configs/sybil_games_pilot.json --dry-run

latex-report:
	cd output/pdf && latexmk -pdf -interaction=nonstopmode -halt-on-error fnp_agents_report.tex

ec-paper:
	cd output/pdf && latexmk -pdf -interaction=nonstopmode -halt-on-error fnp_agents_ec_paper.tex
