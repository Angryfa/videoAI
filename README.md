# Анализ видео

Минимальная запускаемая база сервиса из ТЗ: загрузка материалов, очередь-заглушка анализа, SQLite и вопросы по сохранённым результатам. Qwen/Whisper пока подключаются отдельными адаптерами после проверки окружения.

## Запуск на Mac

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp config/app.example.json config/app.json
cp .env.example .env
set -a; source .env; set +a
uvicorn app.main:app --reload
```

Открыть: http://127.0.0.1:8000  
Документация API: http://127.0.0.1:8000/docs

Актуальный переносимый контракт API хранится в [openapi.yaml](openapi.yaml). Файл совместим с Swagger UI и OpenAPI-инструментами; при изменении маршрутов его нужно пересоздать из `app.openapi()`.

Данные сохраняются в `data/app.db`, загруженные файлы — в `data/uploads/`.

## Проверка

1. Загрузите MP4, JPEG или PNG на главной странице.
2. Дождитесь статуса `completed`.
3. Задайте вопрос в блоке диалога.

До установки MLX-VLM результат анализа помечается как тестовый. Для подключения Qwen:

```bash
brew install python@3.12
/opt/homebrew/opt/python@3.12/bin/python3.12 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install -U pip mlx-vlm
```

При первом запуске модель `mlx-community/Qwen3.5-4B-4bit` загрузится автоматически (около 3 GB). После установки перезапустите API и повторно загрузите видео. Для временного переопределения модели можно задать `QWEN_MODEL`.

## Авторизация

Режим авторизации задаётся в `config/app.json` или переменной окружения:

```json
{
  "auth_required": false
}
```

Для включения обязательной проверки Bearer-токена измените значение на `true`. Переменная окружения может временно переопределить конфиг:

```bash
AUTH_REQUIRED=1 uvicorn app.main:app
```

`config/app.json` и `.env` не должны добавляться в Git: в них находятся локальные настройки и учётные данные. Для нового компьютера скопируйте шаблоны, затем задайте свои значения в `.env`:

```bash
cp config/app.example.json config/app.json
cp .env.example .env
```

Минимальные переменные для администратора: `ADMIN_USERNAME` и `ADMIN_PASSWORD`. Если они указаны, они имеют приоритет над значениями JSON.

## Модели и перенос на другой компьютер

Виртуальные окружения, кэш Hugging Face, веса Qwen/Whisper и каталог `data/` намеренно не входят в GitHub: это локальные данные, которые могут занимать несколько гигабайт и зависят от операционной системы. После клонирования сначала установите базовые зависимости, затем отдельно подготовьте окружения моделей:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Mac с Apple Silicon: визуальный Qwen и Whisper
python3.12 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install -U pip mlx-vlm mlx-audio

# Qwen Embedding и YAMNet устанавливаются в окружения,
# указанные в config/model.json.
```

При первом запуске нужные веса скачиваются в локальный кэш Hugging Face. Поэтому для публикации нужен именно GitHub-репозиторий с исходниками и настройками, а не архив с виртуальными окружениями и модельными файлами. На Windows MLX-вариант не используется; для него потребуется отдельный backend, что не меняет API проекта.

Пользователя и токен можно создать через Swagger: `POST /api/v1/auth/register`, затем получить токен через `POST /api/v1/auth/token`.

## Надёжность и история

Для повторяемых POST-запросов можно передать заголовок `Idempotency-Key`. Повтор того же запроса с тем же ключом вернёт сохранённый ответ и не создаст новое задание. Это поддерживается для загрузки материала, запуска анализа и вопросов.

Вопросы сохраняются в диалогах. Ответ нового вопроса содержит `conversation_id`; историю можно получить через `GET /api/v1/conversations` и `GET /api/v1/conversations/{conversation_id}`.

Ошибки API дополнительно содержат поля `error.code`, `error.message`, `error.details` и `error.request_id`. Старое поле `detail` сохранено для совместимости с текущей страницей.

## Резервное копирование

Скрипт сохраняет SQLite-базу и каталог загруженных материалов в один архив, затем автоматически проверяет контрольные суммы:

```bash
python scripts/backup.py backup
python scripts/backup.py verify data/backups/backup-ГГГГММДД-ЧЧММСС.tar.gz
```

Тестовое восстановление выполняется только в отдельную пустую папку и не изменяет рабочие данные:

```bash
python scripts/backup.py restore data/backups/backup-ГГГГММДД-ЧЧММСС.tar.gz /tmp/ai-video-restore
```

## Дизайн интерфейса

Активный вариант задаётся одной строкой в `config/app.json`:

```json
"design": "default"
```

`default` — текущий интерфейс прототипа. `v1.0` — новый монохромный редакционный стиль из `design/DESIGN.md`. Файлы стилей разделены по наборам в `static/styles/default/` и `static/styles/v1.0/` (типографика, компоновка, формы, кнопки и компоненты). После изменения значения перезапустите сервер; данные и API от выбора дизайна не меняются.
