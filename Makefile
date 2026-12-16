.PHONY: install help run run-all status-all stop-all test lint doctor \
	qwen-runtime qwen-status qwen-start qwen-unload qwen-stop \
	kitten-runtime kitten-status kitten-start kitten-stop kitten-install \
	pronunciation-corpus-validate pronunciation-corpus-stats pronunciation-corpus-test

STREAMLIT_PORT ?= 8510

install:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -e '.[dev]'

run: kitten-start
	.venv/bin/python -m dialogue_studio.local_stack streamlit --port '$(STREAMLIT_PORT)'

run-all:
	.venv/bin/python -m dialogue_studio.local_stack run-all --port '$(STREAMLIT_PORT)'

status-all:
	.venv/bin/python -m dialogue_studio.local_stack status-all --port '$(STREAMLIT_PORT)'

stop-all:
	.venv/bin/python -m dialogue_studio.local_stack stop-all --port '$(STREAMLIT_PORT)'

help:
	@printf '%s\n' \
		'make run             Inicia KittenTTS CPU y Dialogue Studio' \
		'make run-all         Comprueba el catálogo Speech Note e inicia Qwen, KittenTTS y Streamlit' \
		'make status-all      Consulta catálogo y estado de los servicios locales' \
		'make stop-all        Detiene Streamlit, KittenTTS y Qwen gestionados' \
		'make kitten-runtime  Verifica Python, ONNX y el modelo local' \
		'make kitten-status   Estado del servicio KittenTTS' \
		'make kitten-start    Inicia KittenTTS si hace falta' \
		'make kitten-stop     Detiene la instancia gestionada por Dialogue Studio' \
		'make kitten-install  Instala el runtime de KittenTTS por primera vez' \
		'make qwen-start      Inicia Qwen manualmente' \
		'make test            Ejecuta las pruebas' \
		'make doctor          Diagnostica el entorno local'

kitten-runtime:
	.venv/bin/python -m dialogue_studio.kitten_client runtime

kitten-status:
	.venv/bin/python -m dialogue_studio.kitten_client status

kitten-start:
	.venv/bin/python -m dialogue_studio.kitten_client start

kitten-stop:
	.venv/bin/python -m dialogue_studio.kitten_client stop

kitten-install:
	bash scripts/install_kittentts_onnx.sh

test:
	.venv/bin/python -m pytest -q

lint:
	.venv/bin/ruff check .

pronunciation-corpus-validate:
	.venv/bin/python scripts/pronunciation_corpus.py validate

pronunciation-corpus-stats:
	.venv/bin/python scripts/pronunciation_corpus.py stats

pronunciation-corpus-test:
	.venv/bin/python -m pytest -q tests/test_pronunciation_corpus_*.py

doctor:
	.venv/bin/python -m dialogue_studio.doctor

qwen-runtime:
	.venv/bin/python -m dialogue_studio.qwen_client runtime

qwen-status:
	.venv/bin/python -m dialogue_studio.qwen_client status

qwen-start:
	.venv/bin/python -m dialogue_studio.qwen_client start

qwen-unload:
	.venv/bin/python -m dialogue_studio.qwen_client unload

qwen-stop:
	.venv/bin/python -m dialogue_studio.qwen_client stop

.PHONY: voice-lab-install voice-lab-research
voice-lab-install:
	.venv/bin/python -m pip install -e '.[voice-lab]'

voice-lab-research:
	.venv/bin/python -m pip install -e '.[voice-lab,research]'

.PHONY: voice-lab-benchmark
voice-lab-benchmark:
	PATH="$(CURDIR)/.runtime/voice-lab/usr/bin:$$PATH" .venv/bin/python scripts/voice_lab_benchmark.py
