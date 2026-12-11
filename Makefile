PY ?= python
VENV := .venv
ifeq ($(OS),Windows_NT)
	BIN := $(VENV)/Scripts
else
	BIN := $(VENV)/bin
endif
RUN := $(BIN)/python

.PHONY: setup data ingest serve ui eval eval-retrieval test lint clean

setup:            ## create the virtual env and install pinned dependencies
	$(PY) -m venv $(VENV)
	$(RUN) -m pip install --upgrade pip
	$(RUN) -m pip install -r requirements-dev.txt

data:             ## download the public documents listed in config/sources.yaml
	$(RUN) -m rag.download

ingest:           ## parse documents, chunk them and build vector + BM25 indexes
	$(RUN) -m rag.parse
	$(RUN) -m rag.index

serve:            ## start the FastAPI app on :8000
	$(RUN) -m uvicorn rag.api:app --host 127.0.0.1 --port 8000

ui:               ## start the Streamlit chat UI on :8501 (needs `make serve`)
	$(RUN) -m streamlit run ui/app.py

eval-retrieval:   ## retrieval metrics for every chunk size x mode x re-ranker
	$(RUN) -m eval.run_eval retrieval

eval:             ## full evaluation: retrieval grid + generation metrics + results.md
	$(RUN) -m rag.index --all-sizes
	$(RUN) -m eval.run_eval retrieval
	$(RUN) -m eval.run_eval generate --chunk-size 512 --mode hybrid --rerank on
	$(RUN) -m eval.run_eval generate --chunk-size 512 --mode vector --rerank off
	$(RUN) -m eval.run_eval generate --chunk-size 256 --mode hybrid --rerank on
	$(RUN) -m eval.run_eval generate --chunk-size 1024 --mode hybrid --rerank on
	$(RUN) -m eval.report

test:             ## unit + API tests (mock LLM, no models needed)
	$(RUN) -m pytest -q

lint:
	$(RUN) -m ruff check .
	$(RUN) -m ruff format --check .

clean:
	rm -rf data eval/runs
