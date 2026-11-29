# Сервис памяти как инфраструктура

Тема 15 курса «Инженерия LLM-систем». Материалы КТ1–КТ3.

## Материалы

- [КТ1: краткий контракт и бюджеты](docs/kt1.md) — клиент, обещания сервиса, численные цели и альтернатива.
- [Design doc](design_doc.md) — контракт, бюджеты, схема системы, харнесс, память, метрики, baseline, наблюдаемость, риски.
- [КТ2: методика оценки](docs/kt2.md) — состав набора, эталоны, правила сравнения и план усложнений.
- [КТ3: харнесс, сценарии, измеренный baseline](docs/kt3.md) — что сделано и как воспроизвести; [таблицы результатов](docs/kt3_results.md).
- [ADR-001: политики поверх mem0](docs/adr/001-policy-layer-over-mem0.md) — главное архитектурное решение темы.
- [Набор и формат данных](eval/README.md) — 120 видимых историй, 20 разработческих примеров, поднабор из 20 историй КТ1 и дополнение 1.1.0 из 20 историй по рецензии на КТ2 с [генератором](eval/generate_supplement.py).
- [Проверка 40 заданий](eval/annotations/reference_check/README.md) — результаты и обоснования.

Полный оцениваемый набор содержит 200 историй. Отложенные 80 историй хранятся отдельно, не используются для настройки и открываются только при итоговом оценивании. Версия набора и контрольные суммы находятся в [manifest](eval/manifest.json), условия оценки — в [протоколе](eval/protocol.json), фиксация — в [release](eval/release.json).

## Структура кода (КТ3)

| Каталог | Что внутри |
|---|---|
| `memsvc/` | Сервис памяти: общий интерфейс и три варианта (`backends/b0_log.py`, `b1_mem0.py`, `b2_policy.py`), состояние (`state.py`), проверка входа, LLM-клиент с контрактом, внедрение сбоев, HTTP API (`api.py`), промпты (`prompts/`) |
| `harness/` | Единый прогон (`run.py`), оценка M1–M10 (`scoring.py`), отвечающий агент (`agent.py`), многошаговые сценарии (`scenarios.py`, `scenarios.json`), сводка (`report.py`) |
| `serving/` | Запуск vLLM (`serve_vllm.sh`), нагрузочный тест (`bench.py`), перенос модели на другой GPU (`REMOTE_GPU_SETUP.md`) |
| `configs/` | Зафиксированная конфигурация прогона и инструкции отвечающего агента |
| `results/` | Прогоны (`runs/`), сценарии (`scenarios/`), нагрузочный тест (`bench/`), сводка (`summary.json`) |

## Проверки без модели

Проверкам КТ1–КТ2 хватает Python 3.10+ со стандартной библиотекой. Тесты КТ3 импортируют код сервиса, поэтому их запускают в окружении из раздела «Прогоны КТ3»; LLM-сервер для них не нужен.

```sh
python3 -m eval.validate
python3 -m eval.budget
python -m unittest discover -s tests -v   # в окружении сервиса
```

## Прогоны КТ3

Нужны: GPU с ≥ 8 ГБ, окружение с `vllm==0.34.0`, `mem0ai==2.2.1`, `qdrant-client`, `sentence-transformers`, `tiktoken`, `fastapi`.

```sh
./serving/serve_vllm.sh &                      # LLM-сервер, ~1,5 мин на старт
./run_kt3.sh                                   # все прогоны, сценарии, нагрузочный тест, сводка (~60 мин)
python -m harness.run --system B2 --split visible   # один прогон (--split supplement — дополнение 1.1.0)
python -m harness.scenarios --system B2             # многошаговые сценарии
python -m harness.report                            # results/summary.json и docs/kt3_results.md
MEMSVC_DATA=.cache/memsvc uvicorn memsvc.api:app --port 8080   # сервис как HTTP API
```

Числа качества и задержки в разделах 1–3 design doc — цели; измерения КТ3 — в разделе 8 и [docs/kt3_results.md](docs/kt3_results.md).
