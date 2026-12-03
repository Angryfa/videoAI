"""OpenAPI/Swagger customisation for the HTTP API.

Keeping the generated contract here keeps ``app.main`` focused on application
startup, routing and the processing pipeline while preserving the public
``/docs``, ``/redoc`` and ``/openapi.json`` endpoints provided by FastAPI.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi


OPENAPI_TAGS = [
    {"name": "Общее", "description": "Общие настройки, состояние и готовность сервиса. Эти методы не относятся к конкретному пользователю."},
    {"name": "Авторизация", "description": "Регистрация, получение, проверка и отзыв пользовательских API-токенов."},
    {"name": "Администрирование", "description": "Управление пользователями, их доступом и токенами. Требуется токен администратора."},
    {"name": "Стримеры", "description": "Карточки стримеров и их сведения."},
    {"name": "Профили", "description": "Редактируемые правила анализа."},
    {"name": "Знания", "description": "Пользовательские факты и заметки."},
    {"name": "Обратная связь", "description": "Подтверждение, исправление и экспорт результатов."},
    {"name": "Материалы", "description": "Загрузка и список видео и изображений."},
    {"name": "Анализ", "description": "Задания анализа и их результаты."},
    {"name": "Вопросы", "description": "Вопросы по сохранённым материалам."},
]


# Only these endpoints are intentionally usable without a Bearer token.  The
# registration endpoint is deliberately not public: accounts are created by
# an administrator through the protected admin API.
PUBLIC_PATHS = {
    "/api/v1/config/ui",
    "/api/v1/health",
    "/api/v1/ready",
    "/api/v1/auth/token",
}


OPERATION_DESCRIPTIONS = {
    ("get", "/api/v1/config/ui"): "Возвращает активную тему интерфейса. Авторизация не требуется.",
    ("get", "/api/v1/health"): "Быстрая проверка, что HTTP-сервис отвечает. Это не проверка готовности моделей.",
    ("get", "/api/v1/ready"): "Проверяет базу, хранилище, FFmpeg, среду моделей и фонового обработчика. Может вернуть 503, пока сервис запускается.",
    ("post", "/api/v1/auth/register"): "Создаёт пользователя. Доступно только администратору; открытая регистрация отключена.",
    ("post", "/api/v1/auth/token"): "Проверяет логин и пароль и выдаёт Bearer API-токен. Секрет токена показывается только в этом ответе.",
    ("get", "/api/v1/auth/me"): "Проверяет текущий Bearer-токен и возвращает пользователя, его роль и доступ к сервису.",
    ("post", "/api/v1/auth/revoke"): "Немедленно отзывает токен из заголовка Authorization.",
    ("get", "/api/v1/admin/users"): "Постраничный список пользователей и число их активных токенов. Требуется роль администратора.",
    ("get", "/api/v1/admin/tokens"): "Постраничный список токенов с безопасным префиксом вместо секрета. Требуется роль администратора.",
    ("post", "/api/v1/admin/users/{user_id}/tokens"): "Выдаёт пользователю новый токен. Полный секрет возвращается только один раз.",
    ("patch", "/api/v1/admin/users/{user_id}/access"): "Включает или отключает доступ пользователя к защищённым функциям.",
    ("patch", "/api/v1/admin/tokens/{token_id}/revoke"): "Отзывает активный токен. Единственный активный токен администратора отозвать нельзя.",
    ("delete", "/api/v1/admin/tokens/{token_id}"): "Удаляет токен из базы. Единственный активный токен администратора удалить нельзя.",
    ("post", "/api/v1/admin/backup"): "Создаёт резервную копию данных и сразу проверяет её целостность.",
    ("get", "/api/v1/admin/backups"): "Возвращает список созданных резервных копий.",
    ("get", "/api/v1/admin/backups/{filename}/download"): "Скачивает проверенный архив резервной копии. Требуется роль администратора.",
    ("post", "/api/v1/admin/backups/{filename}/verify"): "Проверяет целостность выбранной резервной копии без восстановления.",
    ("post", "/api/v1/streamers"): "Создаёт карточку стримера.",
    ("get", "/api/v1/streamers"): "Возвращает курсорную страницу карточек стримеров.",
    ("get", "/api/v1/streamers/{streamer_id}"): "Возвращает одну карточку стримера.",
    ("get", "/api/v1/streamers/{streamer_id}/revisions"): "Возвращает историю ревизий карточки стримера.",
    ("patch", "/api/v1/streamers/{streamer_id}"): "Изменяет карточку стримера и создаёт новую ревизию.",
    ("post", "/api/v1/streamers/{streamer_id}/revisions/{revision}/restore"): "Восстанавливает выбранную ревизию стримера и создаёт новую текущую ревизию.",
    ("post", "/api/v1/assets"): "Загружает MP4, JPEG или PNG через multipart/form-data и возвращает метаданные материала.",
    ("get", "/api/v1/assets"): "Возвращает курсорную страницу материалов с фильтрами по стримеру, статусу и датам.",
    ("get", "/api/v1/assets/{asset_id}"): "Возвращает метаданные одного материала без бинарного содержимого.",
    ("get", "/api/v1/assets/{asset_id}/content"): "Отдаёт исходный файл. Поддерживает Range-запросы для потокового просмотра видео.",
    ("delete", "/api/v1/assets/{asset_id}"): "Удаляет материал и связанные результаты, помечая источники старых ответов как недоступные.",
    ("post", "/api/v1/profiles"): "Создаёт профиль анализа с первой ревизией.",
    ("get", "/api/v1/profiles"): "Возвращает курсорную страницу профилей анализа.",
    ("get", "/api/v1/profiles/{profile_id}"): "Возвращает текущую версию профиля анализа.",
    ("get", "/api/v1/profiles/{profile_id}/revisions"): "Возвращает историю ревизий профиля.",
    ("patch", "/api/v1/profiles/{profile_id}"): "Изменяет профиль и создаёт новую ревизию.",
    ("post", "/api/v1/profiles/{profile_id}/revisions/{revision}/restore"): "Восстанавливает выбранную ревизию профиля и создаёт новую текущую ревизию.",
    ("post", "/api/v1/knowledge"): "Добавляет пользовательское знание и ставит его семантическую индексацию в очередь.",
    ("get", "/api/v1/knowledge"): "Возвращает активные пользовательские знания курсорными страницами.",
    ("get", "/api/v1/knowledge/{item_id}"): "Возвращает одно пользовательское знание.",
    ("get", "/api/v1/knowledge/{item_id}/revisions"): "Возвращает историю ревизий пользовательского знания.",
    ("patch", "/api/v1/knowledge/{item_id}"): "Исправляет знание, создаёт ревизию и ставит переиндексацию в очередь.",
    ("delete", "/api/v1/knowledge/{item_id}"): "Исключает знание из поиска, сохраняя историю ревизий.",
    ("post", "/api/v1/analyses"): "Создаёт асинхронное задание визуального, аудио- и текстового анализа. Верните 202, затем отслеживайте job_id.",
    ("get", "/api/v1/analyses"): "Возвращает курсорную страницу результатов анализа и текущий этап задания.",
    ("get", "/api/v1/jobs"): "Возвращает курсорную страницу фоновых заданий. Фильтр type принимает analysis, question или index_update.",
    ("get", "/api/v1/jobs/{job_id}"): "Возвращает статус, этап, прогресс и ошибку одного фонового задания.",
    ("post", "/api/v1/jobs/{job_id}/cancel"): "Запрашивает отмену задания. Ответ 202 означает, что запрос на отмену принят.",
    ("post", "/api/v1/jobs/{job_id}/retry"): "Повторно ставит в очередь только ошибочное или отменённое задание.",
    ("get", "/api/v1/analyses/{analysis_id}"): "Возвращает полный результат анализа, конфигурацию модели и состояние ревизии.",
    ("get", "/api/v1/analyses/{analysis_id}/revisions"): "Возвращает историю результатов анализа с текущей ревизией.",
    ("post", "/api/v1/analyses/{analysis_id}/revisions/{revision}/restore"): "Восстанавливает выбранную ревизию анализа и ставит переиндексацию в очередь.",
    ("get", "/api/v1/analyses/{analysis_id}/segments"): "Возвращает курсорную страницу речевых сегментов анализа.",
    ("get", "/api/v1/analyses/{analysis_id}/events"): "Возвращает курсорную страницу звуковых или визуальных событий анализа.",
    ("get", "/api/v1/analyses/{analysis_id}/frames"): "Возвращает курсорную страницу кадров с таймкодами и ссылками на содержимое.",
    ("get", "/api/v1/analyses/{analysis_id}/frames/{frame_id}/content"): "Отдаёт JPEG/PNG-кадр анализа как бинарное содержимое.",
    ("post", "/api/v1/questions"): "Ставит вопрос по сохранённым материалам в очередь. Передайте conversation_id, чтобы продолжить диалог.",
    ("get", "/api/v1/questions/{question_id}"): "Возвращает вопрос, ответ, источники, предупреждения и состояние задания.",
    ("get", "/api/v1/conversations"): "Возвращает историю диалогов с количеством вопросов и курсором следующей страницы.",
    ("get", "/api/v1/conversations/{conversation_id}"): "Возвращает сообщения выбранного диалога курсорными страницами.",
    ("get", "/api/v1/results/{target_type}/{target_id}/revisions"): "Возвращает ревизии сегмента, события или ответа.",
    ("post", "/api/v1/results/{target_type}/{target_id}/revisions/{revision}/restore"): "Восстанавливает выбранную ревизию сегмента, события или ответа.",
    ("post", "/api/v1/feedback"): "Подтверждает, отклоняет или исправляет результат. expected_revision защищает от перезаписи чужого изменения.",
    ("get", "/api/v1/feedback"): "Возвращает журнал подтверждений, отклонений и исправлений.",
    ("get", "/api/v1/datasets/export"): "Выгружает подтверждённые примеры в JSONL для обучения и проверки качества.",
}


PARAMETER_DESCRIPTIONS = {
    "limit": "Размер страницы: от 1 до 100. По умолчанию 20.",
    "cursor": "Курсор из next_cursor предыдущего ответа. Не изменяйте его вручную.",
    "status": "Фильтр по статусу задания или материала.",
    "type": "Тип задания: analysis, question или index_update.",
    "streamer_id": "UUID стримера для фильтрации или привязки материала.",
    "profile_id": "UUID профиля анализа.",
    "asset_id": "UUID сохранённого материала.",
    "analysis_id": "UUID результата анализа.",
    "job_id": "UUID фонового задания.",
    "question_id": "UUID вопроса.",
    "conversation_id": "UUID диалога.",
    "target_type": "Тип результата: segment, event или answer.",
    "revision": "Положительный номер ревизии.",
    "Idempotency-Key": "Обязательный уникальный ключ для повторяемых запросов загрузки, анализа и вопросов. Повтор с тем же телом вернёт исходный результат.",
}


PROPERTY_DESCRIPTIONS = {
    "UserCreate": {
        "username": "Уникальный логин пользователя.",
        "password": "Пароль длиной от 8 до 200 символов.",
        "role": "Роль пользователя: member или admin.",
    },
    "LoginCreate": {
        "username": "Логин пользователя.",
        "password": "Пароль пользователя.",
    },
    "AccessUpdate": {"enabled": "Разрешить или запретить доступ пользователя к защищённым функциям."},
    "StreamerCreate": {
        "display_name": "Отображаемое имя стримера.",
        "aliases": "Дополнительные имена, по которым его можно найти.",
        "channels": "Ссылки на каналы стримера.",
        "description": "Описание стримера.",
    },
    "StreamerUpdate": {
        "expected_revision": "Версия карточки, которую клиент видел перед изменением.",
        "display_name": "Новое отображаемое имя стримера.",
        "aliases": "Новый список дополнительных имён.",
        "channels": "Новый список ссылок на каналы.",
        "description": "Новое описание стримера.",
    },
    "ProfileCreate": {
        "name": "Название профиля анализа.",
        "streamer_id": "Необязательный UUID стримера.",
        "instructions": "Инструкции модели: что искать и в каком формате описывать.",
        "categories": "Категории анализа, например visual или audio.",
        "language": "Язык ответа модели, например ru.",
    },
    "ProfileUpdate": {
        "expected_revision": "Версия профиля, которую клиент видел перед изменением.",
        "name": "Новое название профиля анализа.",
        "instructions": "Новые инструкции для модели.",
        "categories": "Новый список категорий анализа.",
        "language": "Язык ответа модели.",
    },
    "AnalysisCreate": {
        "asset_id": "UUID загруженного материала.",
        "profile_id": "Необязательный UUID профиля анализа.",
    },
    "QuestionCreate": {
        "question": "Вопрос по сохранённым материалам.",
        "mode": "knowledge использует базу знаний; general разрешает общий ответ.",
        "conversation_id": "UUID существующего диалога для продолжения истории.",
        "streamer_ids": "Ограничить поиск указанными стримерами.",
        "asset_ids": "Ограничить поиск указанными материалами.",
        "scope": "Дополнительный фильтр стримера, материала и периода.",
        "profile_id": "Профиль, зафиксированный для контекста вопроса.",
        "image_asset_ids": "Материалы-изображения, которые нужно добавить в вопрос.",
    },
    "QuestionScope": {
        "streamer_ids": "UUID стримеров, входящих в область поиска.",
        "asset_ids": "UUID материалов, входящих в область поиска.",
        "recorded_from": "Начало периода в ISO 8601.",
        "recorded_to": "Конец периода в ISO 8601.",
    },
    "FeedbackCreate": {
        "target_type": "Тип цели: analysis, segment, event или answer.",
        "target_id": "UUID исправляемого результата.",
        "action": "Действие: confirm, reject или correct.",
        "expected_revision": "Версия, которую клиент видел перед изменением.",
        "corrected_value": "Новое значение при action=correct.",
        "comment": "Комментарий проверяющего.",
    },
    "KnowledgeCreate": {
        "text": "Текст факта или заметки, который будет доступен поиску.",
        "kind": "Тип записи: user_fact или user_note.",
        "streamer_id": "Необязательный UUID стримера.",
        "source": "Источник или пояснение к записи.",
        "author_id": "UUID автора, если он задаётся явно.",
        "valid_from": "Начало срока действия в ISO 8601.",
        "valid_to": "Конец срока действия в ISO 8601.",
    },
    "KnowledgeUpdate": {
        "expected_revision": "Версия записи, которую клиент видел перед изменением.",
        "text": "Новый текст записи.",
        "source": "Новый источник или пояснение.",
        "active": "Включить или исключить запись из поиска.",
        "valid_from": "Новое начало срока действия в ISO 8601.",
        "valid_to": "Новый конец срока действия в ISO 8601.",
    },
}


def _swagger_example(path: str, method: str, status: str) -> Any:
    """Return a small, representative response example for the API contract."""
    exact: dict[tuple[str, str], Any] = {
        ("get", "/api/v1/config/ui"): {"design": "v1.0"},
        ("get", "/api/v1/health"): {"status": "ok", "database": "sqlite", "model_runtime": "mlx-vlm"},
        ("get", "/api/v1/ready"): {"status": "ready", "checks": {"database": "ok", "storage": "ok", "ffmpeg": "ok", "ffprobe": "ok", "model_runtime": "ok", "worker": "ok"}},
        ("post", "/api/v1/auth/register"): {"id": "uuid", "username": "user1", "role": "member", "created_at": "2026-12-03T10:00:00Z"},
        ("get", "/api/v1/auth/me"): {"id": "uuid", "username": "Admin", "role": "admin", "access_enabled": True},
        ("post", "/api/v1/auth/revoke"): {"status": "revoked"},
        ("get", "/api/v1/admin/backups"): {"items": [{"filename": "backup-20261203-100000.tar.gz", "size_bytes": 123456, "created_at": "2026-12-03T10:00:00Z"}]},
        ("post", "/api/v1/admin/backup"): {"status": "completed", "filename": "backup-20261203-100000.tar.gz", "size_bytes": 123456, "verified": True},
        ("post", "/api/v1/admin/backups/{filename}/verify"): {"status": "verified", "filename": "backup-20261203-100000.tar.gz", "size_bytes": 123456, "verified_at": "2026-12-03T10:00:00Z"},
        ("get", "/api/v1/analyses/{analysis_id}/revisions"): {"items": [], "current_revision": None},
        ("get", "/api/v1/profiles/{profile_id}/revisions"): [],
        ("get", "/api/v1/streamers/{streamer_id}/revisions"): [],
        ("post", "/api/v1/profiles/{profile_id}/revisions/{revision}/restore"): {"status": "restored", "restored_from_revision": 1, "revision": 2},
        ("post", "/api/v1/streamers/{streamer_id}/revisions/{revision}/restore"): {"status": "restored", "restored_from_revision": 1, "revision": 2},
        ("get", "/api/v1/knowledge/{item_id}/revisions"): [],
        ("get", "/api/v1/results/{target_type}/{target_id}/revisions"): {"items": [], "next_cursor": None},
        ("post", "/api/v1/jobs/{job_id}/cancel"): {"job_id": "uuid", "status": "cancellation_requested"},
        ("post", "/api/v1/jobs/{job_id}/retry"): {"job_id": "uuid", "status": "queued"},
        ("post", "/api/v1/feedback"): {"id": "uuid", "status": "completed", "target_type": "analysis", "target_id": "uuid", "action": "confirm"},
    }
    if (method.lower(), path) in exact:
        return exact[(method.lower(), path)]
    if path == "/api/v1/health":
        return {"status": "ok", "database": "sqlite", "model_runtime": "mlx-vlm"}
    if path == "/api/v1/ready":
        return {"status": "ready", "checks": {"database": "ok", "storage": "ok", "model_runtime": "ok"}}
    if path.endswith("/auth/token"):
        return {"access_token": "eyJ...example...", "token_type": "bearer", "username": "Admin", "role": "admin", "access_enabled": True}
    if path.endswith("/auth/me"):
        return {"id": "uuid", "username": "Admin", "role": "admin", "access_enabled": True}
    if method == "get" and (path.endswith("s") or "/revisions" in path or path.endswith("/segments") or path.endswith("/events") or path.endswith("/frames")):
        return {"items": [], "next_cursor": None}
    if method == "delete" or status == "204" or path.endswith("/content"):
        return {}
    if method == "post" and (path.endswith("/analyses") or path.endswith("/questions") or "/cancel" in path or "/retry" in path):
        return {"status": "queued", "job_id": "uuid"}
    if path.endswith("/knowledge") and method == "post":
        return {"id": "uuid", "job_id": "uuid", "status": "queued", "revision": 1}
    if path.startswith("/api/v1/knowledge/") and method == "patch":
        return {"id": "uuid", "job_id": "uuid", "status": "queued", "revision": 2}
    if "/content" in path:
        return {"content_type": "video/mp4", "description": "Бинарное содержимое файла"}
    return {"id": "uuid", "status": "completed"}


def _error_response(description: str, code: str = "HTTP_400") -> dict[str, Any]:
    return {
        "description": description,
        "content": {
            "application/json": {
                "schema": {"$ref": "#/components/schemas/ErrorResponse"},
                "example": {"error": {"code": code, "message": description, "details": {}, "request_id": "uuid"}, "detail": description},
            }
        },
    }


def install_openapi(app: FastAPI) -> None:
    """Install the project's cached, documented OpenAPI schema on ``app``."""

    def custom_openapi() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=(
                app.description
                + "\n\nАвторизация: передайте `Authorization: Bearer <токен>`. Для создания материала, анализа и вопроса обязателен уникальный `Idempotency-Key`. Долгие операции возвращают `202` и `job_id`; состояние проверяется через `/api/v1/jobs/{job_id}`."
            ),
            routes=app.routes,
            tags=app.openapi_tags,
        )
        components = schema.setdefault("components", {})
        components.setdefault("securitySchemes", {})["BearerAuth"] = {
            "type": "http",
            "scheme": "bearer",
            "bearerFormat": "API token",
            "description": "API-токен из `POST /api/v1/auth/token`. Не передавайте токен в URL.",
        }
        components.setdefault("schemas", {})["ErrorResponse"] = {
            "type": "object",
            "description": "Единый формат ошибки API.",
            "properties": {
                "error": {"type": "object", "properties": {"code": {"type": "string", "example": "HTTP_404"}, "message": {"type": "string"}, "details": {"anyOf": [{"type": "object"}, {"type": "array"}]}, "request_id": {"type": "string", "format": "uuid"}}, "required": ["code", "message", "details", "request_id"]},
                "detail": {"description": "Обратная совместимость с клиентами. Для ошибок проверки это может быть массив ошибок.", "anyOf": [{"type": "string"}, {"type": "array"}, {"type": "object"}]},
            },
            "required": ["error", "detail"],
            "example": {"error": {"code": "HTTP_404", "message": "Материал не найден.", "details": {}, "request_id": "uuid"}, "detail": "Материал не найден."},
        }
        schema_examples = {
            "UserCreate": {"username": "user1", "password": "strong-password", "role": "member"},
            "LoginCreate": {"username": "Admin", "password": "qwerty"},
            "StreamerCreate": {"display_name": "Тестовый стример", "aliases": ["test"], "channels": ["https://example.com"], "description": "Описание"},
            "ProfileCreate": {"name": "Проверка жестов", "streamer_id": "uuid", "instructions": "Опишите последовательность жестов с таймкодами.", "categories": ["visual"], "language": "ru"},
            "AnalysisCreate": {"asset_id": "uuid", "profile_id": "uuid"},
            "QuestionCreate": {"question": "Сравни последовательность жестов в двух видео.", "mode": "knowledge", "asset_ids": ["uuid"]},
            "FeedbackCreate": {"target_type": "analysis", "target_id": "uuid", "action": "confirm", "expected_revision": 1, "comment": "Результат проверен."},
            "AccessUpdate": {"enabled": True},
            "KnowledgeCreate": {"text": "Видео 1 показывает жесты от одного до пяти пальцев.", "kind": "user_note", "streamer_id": "uuid", "source": "Ввод пользователя"},
        }
        for name, example in schema_examples.items():
            if name in components["schemas"]:
                components["schemas"][name]["examples"] = [example]
        for name, fields in PROPERTY_DESCRIPTIONS.items():
            properties = components["schemas"].get(name, {}).get("properties", {})
            for field, description in fields.items():
                if field in properties:
                    properties[field]["description"] = description

        # A compact list of operations that can legitimately return a conflict.
        # Keeping this explicit avoids advertising 409 for every POST/PATCH.
        conflict_paths = {
            ("post", "/api/v1/auth/register"),
            ("post", "/api/v1/auth/revoke"),
            ("patch", "/api/v1/admin/users/{user_id}/access"),
            ("patch", "/api/v1/admin/tokens/{token_id}/revoke"),
            ("delete", "/api/v1/admin/tokens/{token_id}"),
            ("post", "/api/v1/assets"),
            ("patch", "/api/v1/profiles/{profile_id}"),
            ("post", "/api/v1/knowledge"),
            ("patch", "/api/v1/knowledge/{item_id}"),
            ("post", "/api/v1/analyses"),
            ("post", "/api/v1/jobs/{job_id}/cancel"),
            ("post", "/api/v1/jobs/{job_id}/retry"),
            ("post", "/api/v1/questions"),
            ("post", "/api/v1/feedback"),
        }
        for path, operations in schema["paths"].items():
            for method, operation in operations.items():
                if method not in {"get", "post", "patch", "put", "delete"}:
                    continue
                operation["description"] = OPERATION_DESCRIPTIONS.get((method, path), operation.get("summary", "Операция API."))

                # The token is entered once through Swagger's Authorize button.
                # FastAPI also exposes Header(None) as a normal parameter; that
                # duplicate field is confusing and is removed from the contract.
                parameters = []
                for parameter in operation.get("parameters", []):
                    name = parameter.get("name")
                    if name == "authorization" and path.startswith("/api/v1/") and path not in PUBLIC_PATHS:
                        continue
                    if name in PARAMETER_DESCRIPTIONS:
                        parameter["description"] = PARAMETER_DESCRIPTIONS[name]
                    if name == "limit":
                        parameter.setdefault("schema", {}).update({"minimum": 1, "maximum": 100, "default": 20})
                        parameter.setdefault("example", 20)
                    elif name == "cursor":
                        parameter.setdefault("example", "eyJjcmVhdGVkX2F0Ijoi...")
                    elif name in {"recorded_from", "recorded_to"}:
                        parameter["description"] = "Граница периода в ISO 8601."
                        parameter.setdefault("example", "2026-12-01T00:00:00Z")
                    parameters.append(parameter)
                operation["parameters"] = parameters
                if "requestBody" in operation:
                    for media_type, content in operation["requestBody"].get("content", {}).items():
                        if media_type == "multipart/form-data":
                            content["description"] = "Выберите файл MP4, JPEG или PNG. Для видео streamer_id обязателен."
                            content.setdefault("examples", {"Загрузка видео": {"value": {"file": "IMG_4316.mp4", "title": "Проверка жестов", "streamer_id": "uuid", "profile_id": "uuid"}}})
                        else:
                            schema_ref = content.get("schema", {}).get("$ref", "")
                            schema_name = schema_ref.rsplit("/", 1)[-1]
                            content.setdefault("examples", {"Пример запроса": {"value": schema_examples.get(schema_name, {"см. схему тела запроса": "заполните обязательные поля"})}})
                if path.startswith("/api/v1/") and path not in PUBLIC_PATHS:
                    operation["security"] = [{"BearerAuth": []}]
                    operation.setdefault("responses", {})["401"] = _error_response("Требуется действительный Bearer-токен.", "HTTP_401")
                    if path.startswith("/api/v1/admin/"):
                        operation.setdefault("responses", {})["403"] = _error_response("Недостаточно прав администратора.", "HTTP_403")
                elif path.startswith("/api/v1/"):
                    # Explicitly show that these endpoints do not use the
                    # global Authorize button.
                    operation["security"] = []
                if path == "/api/v1/auth/token":
                    operation.setdefault("responses", {})["401"] = _error_response("Неверное имя пользователя или пароль.", "HTTP_401")
                    operation.setdefault("responses", {})["403"] = _error_response("Доступ пользователя отключён администратором.", "HTTP_403")
                if path == "/api/v1/assets" and method == "post":
                    operation.setdefault("responses", {})["413"] = _error_response("Файл превышает допустимый размер.", "HTTP_413")
                    operation.setdefault("responses", {})["415"] = _error_response("Поддерживаются MP4, JPEG и PNG.", "HTTP_415")
                if path == "/api/v1/assets/{asset_id}/content":
                    operation.setdefault("responses", {})["416"] = {
                        "description": "Неверный или неподдерживаемый диапазон bytes.",
                        "headers": {"Content-Range": {"description": "Допустимый размер файла.", "schema": {"type": "string"}, "example": "bytes */123456"}},
                    }
                if path == "/api/v1/ready":
                    operation.setdefault("responses", {})["503"] = {
                        "description": "Один или несколько компонентов ещё не готовы.",
                        "content": {"application/json": {"examples": {"Сервис не готов": {"value": {"status": "not_ready", "checks": {"database": "ok", "worker": "starting"}}}}}},
                    }
                if "{" in path:
                    operation.setdefault("responses", {})["404"] = _error_response("Запрошенный ресурс не найден.", "HTTP_404")
                if (method, path) in conflict_paths:
                    operation.setdefault("responses", {})["409"] = _error_response("Конфликт версии, состояния или повторяемого запроса.", "HTTP_409")

                # Correct the generated response for files. Returning JSON
                # examples here made Swagger suggest that a video or frame was
                # a JSON document instead of binary content.
                if path == "/api/v1/assets/{asset_id}/content":
                    operation["responses"]["200"] = {
                        "description": "Исходный файл материала. Без Range возвращается целиком.",
                        "headers": {"Accept-Ranges": {"schema": {"type": "string"}, "example": "bytes"}},
                        "content": {media: {"schema": {"type": "string", "format": "binary"}} for media in ("video/mp4", "image/jpeg", "image/png")},
                    }
                    operation["responses"]["206"] = {
                        "description": "Частичный диапазон файла для потокового просмотра.",
                        "headers": {
                            "Accept-Ranges": {"schema": {"type": "string"}, "example": "bytes"},
                            "Content-Range": {"schema": {"type": "string"}, "example": "bytes 0-1023/123456"},
                            "Content-Length": {"schema": {"type": "integer"}, "example": 1024},
                        },
                        "content": {media: {"schema": {"type": "string", "format": "binary"}} for media in ("video/mp4", "image/jpeg", "image/png")},
                    }
                elif path == "/api/v1/analyses/{analysis_id}/frames/{frame_id}/content":
                    operation["responses"]["200"] = {
                        "description": "JPEG/PNG-изображение кадра анализа.",
                        "content": {media: {"schema": {"type": "string", "format": "binary"}} for media in ("image/jpeg", "image/png")},
                    }
                elif path == "/api/v1/datasets/export":
                    operation["responses"]["200"] = {
                        "description": "Поток JSONL: одна подтверждённая обучающая запись в каждой строке.",
                        "content": {"application/jsonl": {"schema": {"type": "string", "format": "binary"}, "example": '{"example_id":"uuid","task_type":"video_analysis","answer":"..."}\n'}},
                    }
                elif path == "/api/v1/admin/backups/{filename}/download":
                    operation["responses"]["200"] = {
                        "description": "Проверенный архив резервной копии в формате tar.gz.",
                        "content": {"application/gzip": {"schema": {"type": "string", "format": "binary"}}},
                    }
                for status, response in operation.get("responses", {}).items():
                    if status in {"200", "201", "202", "204"}:
                        if status == "204":
                            response["description"] = "Успешно. Тело ответа отсутствует."
                        else:
                            response.setdefault("description", "Успешный ответ.")
                            example = _swagger_example(path, method, status)
                            if example is not None and not path.endswith("/content"):
                                for content in response.get("content", {}).values():
                                    if "example" not in content:
                                        content.setdefault("examples", {"Успешный ответ": {"value": example}})
                    elif status == "422":
                        response["description"] = "Ошибка проверки параметров или тела запроса."
                        response["content"] = {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}, "examples": {"Ошибка проверки": {"value": {"error": {"code": "VALIDATION_ERROR", "message": "Проверьте параметры запроса.", "details": [], "request_id": "uuid"}, "detail": []}}}}}
                    elif status in {"401", "403", "404", "409", "413", "415"}:
                        response.setdefault("description", "Запрос не выполнен.")
                    elif status == "429":
                        response["description"] = "Очередь заданий заполнена. Повторите запрос позже."
                        response["content"] = {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}, "examples": {"Очередь заполнена": {"value": {"error": {"code": "HTTP_429", "message": "Очередь заданий заполнена.", "details": {}, "request_id": "uuid"}, "detail": "Очередь заданий заполнена."}}}}}
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi
