.PHONY: install lint format typecheck test eval-retrieval eval-agent app check docker

install:
	pip install -e ".[dense,ui,dev]"

lint:
	ruff check src tests app

format:
	ruff format src tests app

typecheck:
	mypy

test:
	pytest --cov --cov-report=term-missing

check: lint typecheck test

eval-retrieval:
	rp eval retrieval

eval-agent:
	rp eval agent

app:
	streamlit run app/streamlit_app.py

docker:
	docker build -t research-pilot .
