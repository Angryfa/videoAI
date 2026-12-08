# Запуск Ai-video на другом Mac

Это инструкция для чистой установки проекта из GitHub. Проект запускается как
локальный Python-сервис; отдельного бинарного «билда» или установщика сейчас
нет. Для полноценного анализа нужны Mac с Apple Silicon (M1/M2/M3/M4). На
Intel Mac можно поднять API и интерфейс, но MLX-модели в текущей конфигурации
не поддерживаются.

## Краткая схема развёртывания

1. Клонировать репозиторий и перейти в его каталог.
2. Установить Python, FFmpeg и зависимости в три виртуальных окружения.
3. Создать `.env` и `config/app.json` из шаблонов, затем задать администратора.
4. Подготовить веса моделей и каталог YAMNet.
5. Запустить диагностику и контрактные тесты.
6. Запустить Uvicorn и открыть интерфейс или Swagger.

База данных в репозиторий не входит. При первом запуске приложение создаёт
`data/app.db` и необходимые каталоги автоматически.

## 1. Подготовить Mac

Установите Xcode Command Line Tools (если их ещё нет), Homebrew, затем Python
3.12, FFmpeg и Git:

```bash
xcode-select --install
brew install python@3.12 ffmpeg git
```

Проверьте архитектуру и инструменты:

```bash
uname -m                 # для полного режима должно быть arm64
ffmpeg -version
ffprobe -version
```

Оставьте свободными несколько гигабайт: веса моделей скачиваются отдельно и
не находятся в GitHub.

## 2. Скачать исходный код

```bash
cd ~/Desktop
git clone https://github.com/Angryfa/videoAI.git Ai-video
cd Ai-video
```

Все следующие команды выполняются из каталога `Ai-video`.

## 3. Создать окружения Python

Используйте Python 3.12 из Homebrew. Команда с `brew --prefix` работает и на
Apple Silicon, и на Intel:

```bash
PYTHON_BIN="$(brew --prefix python@3.12)/bin/python3.12"
"$PYTHON_BIN" --version

"$PYTHON_BIN" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

# Визуальный Qwen, Whisper и Qwen Embedding (Apple Silicon)
"$PYTHON_BIN" -m venv .venv-mlx
.venv-mlx/bin/python -m pip install --upgrade pip
.venv-mlx/bin/python -m pip install -r requirements-mlx.txt

# YAMNet для звуковых событий
"$PYTHON_BIN" -m venv .venv-yamnet
.venv-yamnet/bin/python -m pip install --upgrade pip
.venv-yamnet/bin/python -m pip install -r requirements-yamnet.txt
```

## 4. Создать локальную конфигурацию

Файлы с паролями и локальными настройками не хранятся в Git:

```bash
cp .env.example .env
cp config/app.example.json config/app.json
```

Откройте `.env` и задайте собственный пароль администратора длиной не менее
12 символов:

```text
AUTH_REQUIRED=1
ADMIN_USERNAME=Admin
ADMIN_PASSWORD=уникальный_пароль_не_короче_12_символов
```

Не используйте `qwerty`, `password` и пароль из этого примера. На чистой базе
пользователь `Admin` создаётся при первом запуске. Если перенесена старая
`data/app.db`, в ней уже сохранены пользователи и токены — пароль берётся из
этой базы, а не создаётся заново из `.env`.

## 5. Подготовить веса моделей

Скачайте закреплённые версии визуальной модели, Whisper и Embedding:

```bash
.venv-mlx/bin/python scripts/prepare_models.py
```

Проверить план без скачивания можно так:

```bash
.venv-mlx/bin/python scripts/prepare_models.py --dry-run
```

Модель YAMNet — отдельный TensorFlow SavedModel. Её нужно положить в
`data/models/yamnet/` (или перенести с уже подготовленного компьютера). В
каталоге должны быть как минимум:

```text
data/models/yamnet/saved_model.pb
data/models/yamnet/assets/yamnet_class_map.csv
data/models/yamnet/variables/variables.index
```

Пример переноса каталога с другого Mac:

```bash
mkdir -p data/models
rsync -a "/путь/к/старому/Ai-video/data/models/yamnet/" data/models/yamnet/
```

Если звуковые события пока не нужны, в `config/model.json` можно временно
установить `"enable_audio_events": false`. Для полноценного теста оставьте
значение `true` и подготовьте YAMNet.

## 6. Проверить установку до запуска

```bash
.venv/bin/python scripts/diagnose.py
.venv/bin/python -m unittest discover -s tests -q
```

В отчёте диагностики ожидаются `ok` для `ffmpeg`, `ffprobe`, окружений моделей
и YAMNet. Строки `not_configured` означают, что соответствующая модель или её
окружение ещё не подготовлены.

## 7. Запустить сервис

Для обычного запуска без автоматических перезагрузок:

```bash
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Для разработки с перезагрузкой файлов:

```bash
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Откройте в браузере:

- интерфейс: <http://127.0.0.1:8000>
- Swagger: <http://127.0.0.1:8000/docs>

Войдите под администратором из `.env`. Проверить готовность API можно после
авторизации в Swagger через `GET /api/v1/ready`. Журнал приложения записывается
в `data/logs/application.jsonl`, а база и загруженные материалы — в каталоге
`data/`.

## 8. Быстрый первый тест

1. Войдите как `Admin`.
2. Создайте тестового стримера и профиль анализа.
3. Загрузите небольшой MP4 H.264/AAC (до 20 минут и 500 MiB) и запустите
   анализ.
4. Дождитесь `completed`, откройте результат, сегменты, события и кадры.
5. Задайте вопрос по сохранённому материалу и проверьте источники ответа.
6. Проверьте раздел заданий и журнал при отмене или повторном запуске.

## 9. Частые ошибки

| Сообщение | Что проверить |
| --- | --- |
| `Не настроены учётные данные администратора` | Заполнен `.env`, пароль не пустой и не является слабым; сервер перезапущен после изменения. |
| `ffmpeg` или `ffprobe: missing` | Выполнить `brew install ffmpeg`, затем снова запустить диагностику. |
| `Qwen/Whisper not configured` | Установлен `.venv-mlx`, выполнен `prepare_models.py`, запуск идёт из корня проекта. |
| `YAMNet not_configured` | Проверить `.venv-yamnet` и наличие `data/models/yamnet/saved_model.pb`. |
| MLX не запускается | Убедиться, что `uname -m` возвращает `arm64`; Intel Mac требует другого backend. |
| Ошибка после изменения конфигурации | Остановить Uvicorn (`Ctrl+C`) и запустить его заново. |

В этой тестовой публикации `config/app.json` и журналы могут быть включены для
воспроизводимости. База `data/app.db` в Git не включается и создаётся при
первом запуске. Для production нужно удалить тестовый `config/app.json` и
заменить секреты. Не добавляйте `.env`, `data/uploads/`, `data/backups/`,
виртуальные окружения, кэш Hugging Face или большие файлы весов моделей.
