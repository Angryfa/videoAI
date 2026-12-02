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


def _swagger_example(path: str, method: str, status: str) -> dict[str, Any]:
    """Return a small, representative response example for the API contract."""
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
    if method == "delete" or status == "204":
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
                "error": {"type": "object", "properties": {"code": {"type": "string", "example": "HTTP_404"}, "message": {"type": "string"}, "details": {"type": "object"}, "request_id": {"type": "string", "format": "uuid"}}, "required": ["code", "message", "details", "request_id"]},
                "detail": {"description": "Обратная совместимость с клиентами.", "type": "string"},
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

        public = {"/api/v1/config/ui", "/api/v1/health", "/api/v1/auth/register", "/api/v1/auth/token"}
        descriptions = {
            "/api/v1/auth/token": "Проверяет логин и пароль и выдаёт Bearer API-токен. Секрет токена показывается только в этом ответе.",
            "/api/v1/assets": "Принимает MP4/JPEG/PNG через multipart/form-data и возвращает метаданные сохранённого материала.",
            "/api/v1/analyses": "Создаёт асинхронное задание анализа. После ответа 202 отслеживайте job_id до стадии completed или failed.",
            "/api/v1/questions": "Ставит вопрос по сохранённым материалам в очередь. Передайте conversation_id, чтобы продолжить существующий диалог.",
            "/api/v1/jobs": "Возвращает пагинированный список заданий. Используйте type=analysis или type=question, status, limit и cursor.",
            "/api/v1/feedback": "Подтверждает, отклоняет или исправляет результат; expected_revision защищает от перезаписи чужого изменения.",
        }
        for path, operations in schema["paths"].items():
            for method, operation in operations.items():
                if method not in {"get", "post", "patch", "put", "delete"}:
                    continue
                operation["description"] = descriptions.get(path, operation.get("summary", "Операция API."))
                for parameter in operation.get("parameters", []):
                    if parameter.get("name") == "Idempotency-Key":
                        parameter["description"] = "Уникальный ключ повторяемого запроса. Повтор с тем же ключом и телом возвращает тот же результат."
                        parameter.setdefault("example", "analysis-upload-2026-12-02-001")
                    elif parameter.get("name") == "authorization":
                        parameter["description"] = "Bearer API-токен. В Swagger используйте кнопку Authorize."
                if "requestBody" in operation:
                    for media_type, content in operation["requestBody"].get("content", {}).items():
                        if media_type == "multipart/form-data":
                            content.setdefault("examples", {"Загрузка видео": {"value": {"file": "IMG_4316.mp4", "title": "Проверка жестов", "streamer_id": "uuid", "profile_id": "uuid"}}})
                        else:
                            schema_ref = content.get("schema", {}).get("$ref", "")
                            schema_name = schema_ref.rsplit("/", 1)[-1]
                            content.setdefault("examples", {"Пример запроса": {"value": schema_examples.get(schema_name, {"см. схему тела запроса": "заполните обязательные поля"})}})
                if path.startswith("/api/v1/") and path not in public:
                    operation["security"] = [{"BearerAuth": []}]
                    operation.setdefault("responses", {})["401"] = _error_response("Требуется действительный Bearer-токен.", "HTTP_401")
                    if path.startswith("/api/v1/admin/"):
                        operation.setdefault("responses", {})["403"] = _error_response("Недостаточно прав администратора.", "HTTP_403")
                if path == "/api/v1/ready":
                    operation.setdefault("responses", {})["503"] = {
                        "description": "Один или несколько компонентов ещё не готовы.",
                        "content": {"application/json": {"examples": {"Сервис не готов": {"value": {"status": "not_ready", "checks": {"database": "ok", "worker": "starting"}}}}}},
                    }
                if "{" in path:
                    operation.setdefault("responses", {})["404"] = _error_response("Запрошенный ресурс не найден.", "HTTP_404")
                if method in {"post", "patch"}:
                    operation.setdefault("responses", {})["409"] = _error_response("Конфликт версии или состояния ресурса.", "HTTP_409")
                for status, response in operation.get("responses", {}).items():
                    if status in {"200", "201", "202", "204"}:
                        for content in response.get("content", {}).values():
                            content.setdefault("examples", {"Успешный ответ": {"value": _swagger_example(path, method, status)}})
                        response.setdefault("description", "Успешный ответ.")
                    elif status == "422":
                        response["description"] = "Ошибка проверки параметров или тела запроса."
                        for content in response.get("content", {}).values():
                            content.setdefault("examples", {"Ошибка проверки": {"value": {"error": {"code": "VALIDATION_ERROR", "message": "Проверьте параметры запроса.", "details": [], "request_id": "uuid"}, "detail": []}}})
                    elif status == "429":
                        response["description"] = "Очередь заданий заполнена. Повторите запрос позже."
                        response.setdefault("content", {"application/json": {}})["application/json"].setdefault("examples", {"Очередь заполнена": {"value": {"error": {"code": "HTTP_429", "message": "Очередь заданий заполнена.", "details": {}, "request_id": "uuid"}, "detail": "Очередь заданий заполнена."}}})
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi
