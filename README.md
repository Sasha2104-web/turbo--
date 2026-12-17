# Binance Full History · лабораторные работы 1–4

Программа проверяет минутные записи 94 рынков USDT, рассчитывает часовые свечи, исследует их размах и по завершённому часу оценивает размах следующего. 100 базисных пунктов равны 1%. Прогноз описывает размер движения, направление цены он не определяет.

![Окно с прогнозом](docs/app.png)

## Отчёты

[ЛР1 · Пошаговая очистка](notebooks/01_overview.ipynb) · [Артефакты и журнал проверок](docs/lab1)

| Работа | Word | PDF |
|---|---|---|
| ЛР1 · Обработка и очистка | [Скачать](https://github.com/Sasha2104-web/turbo--/raw/refs/heads/work/docs/reports/LR1.docx) | [Открыть](docs/reports/LR1.pdf) |
| ЛР2 · Разведочный анализ | [Скачать](https://github.com/Sasha2104-web/turbo--/raw/refs/heads/work/docs/reports/LR2.docx) | [Открыть](docs/reports/LR2.pdf) |
| ЛР3 · Статистика, ряды и модели | [Скачать](https://github.com/Sasha2104-web/turbo--/raw/refs/heads/work/docs/reports/LR3.docx) | [Открыть](docs/reports/LR3.pdf) |
| ЛР4 · REST API и приложение | [Скачать](https://github.com/Sasha2104-web/turbo--/raw/refs/heads/work/docs/reports/LR4.docx) | [Открыть](docs/reports/LR4.pdf) |

## Установка

Нужны Git, Python 3.12.14 с Tk, Poetry 2 и около 10 ГБ свободного места для проекта с базами. Проверено на Linux. На Debian и Ubuntu для системного Python установите Tk командой `sudo apt install python3-tk`. Версия Tk должна подходить к вашему интерпретатору.

```bash
git clone https://github.com/Sasha2104-web/turbo--.git
cd turbo--
python3.12 --version
poetry env use python3.12
poetry install
poetry run python -m tkinter
```

Закройте тестовое окно. Дальнейшие команды выполняются из корня проекта. На Windows замените python3.12 на путь к python.exe версии 3.12.14.

## Данные и обучение

[Источник Kaggle](https://www.kaggle.com/datasets/jorijnsmit/binance-full-history) · [Паспорт](DATASET.md) · [Признаки](FEATURES.md). API скачивает только перечисленные в [манифесте](docs/manifest.json) файлы. Ожидается 4 993 716 592 байта. При прерывании повторите первую команду. Если Kaggle требует авторизации, задайте KAGGLE_API_TOKEN в окружении. Не публикуйте его.

```bash
poetry run python -m src.download
poetry run python -m src.pipeline
poetry run python -m src.features
poetry run python -m src.models
```

Результаты по порядку — data/raw, data/interim и data/processed/clean.parquet, data/processed/features.parquet, models/{regressor.joblib,classifier.joblib,importance.json}. Исходные данные после загрузки только читаются. Для отладки используйте `poetry run python -m src.pipeline --mode debug --output data/debug.parquet`, затем запустите полный конвейер заново для восстановления журнала. Не обучайте финальную модель на отладочном срезе.

## Запуск сервера

```bash
poetry run python -m uvicorn src.api.main:app --port 8765
```

Откройте [Swagger UI](http://127.0.0.1:8765/docs) или [состояние](http://127.0.0.1:8765/health). model_loaded должно быть true. [Снимок документации](docs/api.png).

## Запуск окна

Во втором терминале из того же каталога выполните

```bash
poetry run python -m src.desktop.app
```

Нажмите «Прогноз» с исходными значениями. Ожидается около 151,48 б.п. Для статистики введите Пн, Вт, Ср, Чт, Пт, Сб или Вс. Час задаётся по UTC, день недели числом от 0 до 6. Объём измеряется в базовой валюте. Число сделок целое. Нажмите «Состояние» для проверки подключения.

## Проверка и анализ

```bash
poetry run pytest -q
poetry run python -m src.benchmark
poetry run python -m src.eda
poetry run python -m src.stats
poetry run python -m src.series
poetry run python -c "from src.features import lexicon; lexicon()"
poetry run python -m src.clusters
```

Тесты изолированы от исходного набора. Таблицы создаются в reports, графики в plots. [Блокноты](notebooks) открываются в Jupyter или VS Code с ядром Poetry. Порядок 01–08. [Выполненный блокнот Google Colab](https://colab.research.google.com/drive/1yLYcBIxRb5wGYClYfyLR87y_JVLMpAr5?usp=sharing) · [Копия с результатами](notebooks/colab.ipynb). Код загружает ADA-USDT через Kaggle и выбирает первые 200 000 строк.

## Базы

Для SQLite на первом запуске выполните `poetry run python -m src.database`. Создаётся data/interim/binance.db. Для PostgreSQL создайте отдельную пустую базу и роль с правом создавать таблицы. Скопируйте .env.example в .env, впишите реквизиты и выполните `poetry run python -m src.database postgres`. В ходе сравнения INSERT и COPY программа очищает только созданную ею таблицу candle. Для повторного замера используйте новую пустую базу. [Схемы](sql) и [ER-диаграмма](docs/er.png).

## Частые ошибки

- Если порт занят, запускайте Uvicorn с `--port 8767` и клиент командой `API_URL=http://127.0.0.1:8767 poetry run python -m src.desktop.app` в Bash. В PowerShell сначала выполните `$env:API_URL="http://127.0.0.1:8767"`.
- При 503 проверьте наличие models/regressor.joblib, повторите создание витрины и моделей и перезапустите сервер. Пути переопределяются через FEATURES_PATH, MODEL_PATH, IMPORTANCE_PATH.
- Если окно не открывается, проверьте графический сеанс, python3-tk и `poetry run python -m tkinter`. Для кириллицы нужен шрифт с поддержкой русского, например DejaVu Sans, и сборка Tk с Xft.
- Ошибка 422 означает, что поля не прошли проверку. Минимум не должен превышать открытие или закрытие, максимум не может быть ниже них. В десятичных числах ставьте точку.
