.PHONY: install lint format typecheck test eval-retrieval eval-agent app api check docker

install:
	pip install -e ".[api,dense,ui,dev]"

lint:
	ruff check src tests app

format:
	ruff format src tests app

typecheck:
	mypy

test:
	pytest --cov --cov-report=term-missing --cov-fail-under=85

check: lint typecheck test

eval-retrieval:
	rp eval retrieval --rerank --min-hit 0.95 --min-recall 0.90 --min-mrr 0.85

eval-agent:
	rp eval agent

app:
	streamlit run app/streamlit_app.py

api:
	rp serve --port 8000

docker:
	docker build -t research-pilot .
