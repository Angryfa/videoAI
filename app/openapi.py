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
    "/api/v1/auth/token",
}
PUBLIC_PATH_PREFIXES = (
    "/api/v1/media/tickets/",
)


def is_public_path(path: str) -> bool:
    return path in PUBLIC_PATHS or any(path.startswith(prefix) for prefix in PUBLIC_PATH_PREFIXES)


OPERATION_DESCRIPTIONS = {
    ("get", "/api/v1/config/ui"): "Возвращает активную тему интерфейса. Авторизация не требуется.",
    ("get", "/api/v1/health"): "Быстрая проверка, что HTTP-сервис отвечает. Это не проверка готовности моделей.",
    ("get", "/api/v1/ready"): "Проверяет базу, хранилище, FFmpeg, среду моделей и фонового обработчика. Требуется Bearer-токен; может вернуть 503, пока сервис запускается.",
    ("post", "/api/v1/auth/register"): "Создаёт пользователя. Доступно только администратору; открытая регистрация отключена.",
    ("post", "/api/v1/auth/token"): "Проверяет логин и пароль и выдаёт Bearer API-токен. Секрет токена показывается только в этом ответе.",
    ("post", "/api/v1/media/tickets"): "Выдаёт короткоживущую ссылку одному авторизованному пользователю для потокового просмотра видео или кадра без передачи Bearer-токена в URL.",
    ("get", "/api/v1/media/tickets/{ticket}/content"): "Потоково отдаёт видео или кадр по временной ссылке; поддерживает HTTP Range и не принимает обычные API-токены в URL.",
    ("get", "/api/v1/auth/me"): "Проверяет текущий Bearer-токен и возвращает пользователя, его роль и доступ к сервису.",
    ("post", "/api/v1/auth/revoke"): "Немедленно отзывает токен из заголовка Authorization.",
    ("post", "/api/v1/auth/password"): "Меняет пароль текущего пользователя и отзывает его остальные активные токены. Требуется текущий Bearer-токен.",
    ("get", "/api/v1/admin/users"): "Постраничный список пользователей и число их активных токенов. Требуется роль администратора.",
    ("get", "/api/v1/admin/logs"): "Возвращает последние структурированные эксплуатационные события запуска приложения, worker-цикла и заданий. Требуется роль администратора; секреты не выдаются.",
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
    ("post", "/api/v1/streamers/{streamer_id}/revisions/{revision}/restore"): "Восстанавливает выбранную ревизию стримера и создаёт новую текущую ревизию. Передайте expected_revision для защиты от конкурентного изменения.",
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
    ("post", "/api/v1/profiles/{profile_id}/revisions/{revision}/restore"): "Восстанавливает выбранную ревизию профиля и создаёт новую текущую ревизию. Передайте expected_revision для защиты от конкурентного изменения.",
    ("post", "/api/v1/knowledge"): "Добавляет пользовательское знание и ставит его семантическую индексацию в очередь.",
    ("get", "/api/v1/knowledge"): "Возвращает активные пользовательские знания курсорными страницами.",
    ("get", "/api/v1/knowledge/{item_id}"): "Возвращает одно пользовательское знание.",
    ("get", "/api/v1/knowledge/{item_id}/revisions"): "Возвращает историю ревизий пользовательского знания.",
    ("patch", "/api/v1/knowledge/{item_id}"): "Исправляет знание, создаёт ревизию и ставит переиндексацию в очередь.",
    ("delete", "/api/v1/knowledge/{item_id}"): "Исключает знание из поиска, сохраняя историю ревизий. Требуется expected_revision.",
    ("post", "/api/v1/analyses"): "Создаёт асинхронное задание визуального, аудио- и текстового анализа. Верните 202, затем отслеживайте job_id.",
    ("get", "/api/v1/analyses"): "Возвращает курсорную страницу результатов анализа и текущий этап задания.",
    ("get", "/api/v1/jobs"): "Возвращает курсорную страницу фоновых заданий. Фильтр type принимает analysis, question или index_update.",
    ("get", "/api/v1/jobs/{job_id}"): "Возвращает статус, этап, прогресс и ошибку одного фонового задания.",
    ("post", "/api/v1/jobs/{job_id}/cancel"): "Запрашивает отмену задания. Ответ 202 означает, что запрос на отмену принят.",
    ("post", "/api/v1/jobs/{job_id}/retry"): "Повторно ставит в очередь только ошибочное или отменённое задание.",
    ("get", "/api/v1/analyses/{analysis_id}"): "Возвращает полный результат анализа, конфигурацию модели и состояние ревизии.",
    ("get", "/api/v1/analyses/{analysis_id}/revisions"): "Возвращает историю результатов анализа с текущей ревизией.",
    ("post", "/api/v1/analyses/{analysis_id}/revisions/{revision}/restore"): "Восстанавливает выбранную ревизию анализа и ставит переиндексацию в очередь. Передайте expected_revision для защиты от конкурентного изменения.",
    ("get", "/api/v1/analyses/{analysis_id}/segments"): "Возвращает курсорную страницу речевых сегментов анализа.",
    ("get", "/api/v1/analyses/{analysis_id}/events"): "Возвращает курсорную страницу звуковых или визуальных событий анализа.",
    ("get", "/api/v1/analyses/{analysis_id}/frames"): "Возвращает курсорную страницу кадров с таймкодами и ссылками на содержимое.",
    ("get", "/api/v1/analyses/{analysis_id}/frames/{frame_id}/content"): "Отдаёт JPEG/PNG-кадр анализа как бинарное содержимое.",
    ("post", "/api/v1/questions"): "Ставит вопрос по сохранённым материалам в очередь. Передайте conversation_id, чтобы продолжить диалог. Выберите либо видео (asset_ids), либо изображения (image_asset_ids): одновременно оба типа запрещены.",
    ("get", "/api/v1/questions/{question_id}"): "Возвращает вопрос, ответ, источники, предупреждения и состояние задания.",
        ("get", "/api/v1/conversations"): "Возвращает историю диалогов с количеством вопросов, наличием сохранённых источников и курсором следующей страницы.",
    ("get", "/api/v1/conversations/{conversation_id}"): "Возвращает сообщения выбранного диалога курсорными страницами.",
    ("get", "/api/v1/results/{target_type}/{target_id}/revisions"): "Возвращает ревизии сегмента, события или ответа.",
    ("post", "/api/v1/results/{target_type}/{target_id}/revisions/{revision}/restore"): "Восстанавливает выбранную ревизию сегмента, события или ответа. Передайте expected_revision для защиты от конкурентного изменения.",
    ("post", "/api/v1/feedback"): "Подтверждает, отклоняет или исправляет результат. expected_revision защищает от перезаписи чужого изменения.",
    ("get", "/api/v1/feedback"): "Возвращает журнал подтверждений, отклонений и исправлений.",
    ("get", "/api/v1/datasets/export"): "Выгружает подтверждённые примеры в JSONL для обучения и проверки качества.",
}


PARAMETER_DESCRIPTIONS = {
    "limit": "Размер страницы: от 1 до 100. По умолчанию 20.",
    "level": "Необязательный фильтр уровня журнала: DEBUG, INFO, WARNING, ERROR или CRITICAL.",
    "event": "Необязательный фильтр имени структурированного события, например job_failed или application_startup_complete.",
    "cursor": "Курсор из next_cursor предыдущего ответа. Не изменяйте его вручную.",
    "status": "Фильтр по статусу задания или материала.",
    "type": "Тип задания: analysis, question или index_update.",
    "probe": "Если true, дополнительно выполнить ограниченную проверку CLI, импортов и короткого реального inference включённых runtime; для probe=true нужен Bearer-токен администратора. По умолчанию модели не запускаются.",
    "streamer_id": "UUID стримера для фильтрации или привязки материала.",
    "profile_id": "UUID профиля анализа.",
    "asset_id": "UUID сохранённого материала.",
    "analysis_id": "UUID результата анализа.",
    "job_id": "UUID фонового задания.",
    "question_id": "UUID вопроса.",
    "conversation_id": "UUID диалога.",
    "target_type": "Тип результата: segment, event или answer.",
    "revision": "Положительный номер ревизии.",
    "expected_revision": "Текущая ревизия, которую клиент видел перед изменением или восстановлением.",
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
    "PasswordChange": {
        "current_password": "Текущий пароль для подтверждения смены.",
        "new_password": "Новый пароль длиной от 12 до 200 символов.",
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
        "topics": "Темы, которые профиль должен отслеживать.",
        "entities": "Сущности и имена, которые нужно распознавать.",
        "term_dictionary": "Словарь терминов и допустимых вариантов написания.",
        "response_format": "Предпочтительный формат итогового ответа.",
    },
    "ProfileUpdate": {
        "expected_revision": "Версия профиля, которую клиент видел перед изменением.",
        "name": "Новое название профиля анализа.",
        "instructions": "Новые инструкции для модели.",
        "categories": "Новый список категорий анализа.",
        "language": "Язык ответа модели.",
        "topics": "Новый список отслеживаемых тем.",
        "entities": "Новый список распознаваемых сущностей.",
        "term_dictionary": "Новый словарь терминов.",
        "response_format": "Новый формат итогового ответа.",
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
        "asset_ids": "UUID выбранных видео; нельзя передавать одновременно с image_asset_ids.",
        "scope": "Дополнительный фильтр стримера, материала и периода.",
        "profile_id": "Профиль, зафиксированный для контекста вопроса.",
        "image_asset_ids": "UUID выбранных изображений; нельзя передавать одновременно с asset_ids.",
    },
    "QuestionScope": {
        "streamer_ids": "UUID стримеров, входящих в область поиска.",
        "asset_ids": "UUID материалов, входящих в область поиска.",
        "recorded_from": "Начало периода в ISO 8601.",
        "recorded_to": "Конец периода в ISO 8601.",
    },
    "MediaTicketCreate": {
        "asset_id": "UUID видео или изображения; укажите либо asset_id, либо frame_id.",
        "frame_id": "UUID сохранённого кадра; укажите либо frame_id, либо asset_id.",
        "ttl_seconds": "Срок действия ссылки в секундах: от 30 до 900.",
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
        ("get", "/api/v1/ready"): {"status": "ready", "checks": {"database": "ok", "storage": "ok", "ffmpeg": "ok", "ffprobe": "ok", "model_runtime": "ok", "model_inference_probe": "not_run", "transcription_inference_probe": "not_run", "embeddings_inference_probe": "not_run", "audio_events_inference_probe": "not_run", "worker": "ok", "infrastructure": "ok", "analysis_profile": "ok", "probe_mode": "not_run"}},
        ("post", "/api/v1/auth/register"): {"id": "uuid", "username": "user1", "role": "member", "created_at": "2026-12-03T10:00:00Z"},
        ("get", "/api/v1/auth/me"): {"id": "uuid", "username": "Admin", "role": "admin", "access_enabled": True},
        ("post", "/api/v1/auth/revoke"): {"status": "revoked"},
        ("post", "/api/v1/auth/password"): {"status": "password_changed"},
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
    # Keep examples useful for Swagger's "Try it out" and for client
    # generators.  They use valid UUID/date values rather than placeholders
    # such as ``uuid`` that cannot pass the declared response schemas.
    user_id = "11111111-1111-4111-8111-111111111111"
    streamer_id = "22222222-2222-4222-8222-222222222222"
    profile_id = "33333333-3333-4333-8333-333333333333"
    asset_id = "44444444-4444-4444-8444-444444444444"
    analysis_id = "55555555-5555-4555-8555-555555555555"
    job_id = "66666666-6666-4666-8666-666666666666"
    question_id = "77777777-7777-4777-8777-777777777777"
    timestamp = "2026-12-04T10:00:00Z"
    common_streamer = {"id": streamer_id, "display_name": "Тестовый стример", "aliases": ["test"], "channels": [{"platform": "youtube", "url": "https://example.com/channel", "external_id": "channel-1"}], "description": "Описание", "author_id": user_id, "revision": 1, "created_at": timestamp, "updated_at": timestamp}
    common_profile = {"id": profile_id, "streamer_id": streamer_id, "name": "Проверка жестов", "instructions": "Опишите последовательность жестов с таймкодами.", "categories": ["visual"], "language": "ru", "topics": [], "entities": [], "term_dictionary": {}, "response_format": "summary", "author_id": user_id, "revision": 1, "created_at": timestamp, "updated_at": timestamp}
    common_asset = {"id": asset_id, "streamer_id": streamer_id, "title": "Видео 1", "filename": "video1.mp4", "source_url": None, "recorded_at": timestamp, "media_type": "video/mp4", "size_bytes": 1024, "sha256": "a" * 64, "status": "ready", "created_at": timestamp, "duration_sec": 10.0, "width": 1080, "height": 1920, "video_codec": "h264", "audio_codec": "aac", "has_audio": True, "technical_warnings": []}
    exact.update({
        ("post", "/api/v1/auth/register"): {"id": user_id, "username": "user1", "role": "member", "created_at": timestamp},
        ("post", "/api/v1/auth/token"): {"access_token": "eyJhbGciOiJub25lIn0.example", "token_type": "bearer", "username": "Admin", "role": "admin", "access_enabled": True},
        ("get", "/api/v1/auth/me"): {"id": user_id, "username": "Admin", "role": "admin", "access_enabled": True, "created_at": timestamp},
        ("get", "/api/v1/admin/users"): {"items": [{"id": user_id, "username": "Admin", "role": "admin", "access_enabled": True, "created_at": timestamp}], "next_cursor": None},
        ("get", "/api/v1/admin/tokens"): {"items": [{"id": job_id, "user_id": user_id, "username": "Admin", "role": "admin", "token_prefix": "eyJhbGci", "created_at": timestamp, "revoked_at": None, "access_enabled": True, "active_token_count": 1}], "next_cursor": None, "active_count": 1, "revoked_count": 0},
        ("patch", "/api/v1/admin/users/{user_id}/access"): {"id": user_id, "username": "user1", "role": "member", "access_enabled": True},
        ("post", "/api/v1/admin/users/{user_id}/tokens"): {"id": job_id, "user_id": user_id, "username": "user1", "role": "member", "access_enabled": True, "access_token": "eyJhbGciOiJub25lIn0.example", "token_type": "bearer", "created_at": timestamp},
        ("post", "/api/v1/streamers"): common_streamer,
        ("get", "/api/v1/streamers"): {"items": [common_streamer], "next_cursor": None},
        ("get", "/api/v1/streamers/{streamer_id}"): common_streamer,
        ("patch", "/api/v1/streamers/{streamer_id}"): common_streamer,
        ("post", "/api/v1/profiles"): common_profile,
        ("get", "/api/v1/profiles"): {"items": [common_profile], "next_cursor": None},
        ("get", "/api/v1/profiles/{profile_id}"): common_profile,
        ("patch", "/api/v1/profiles/{profile_id}"): common_profile,
        ("post", "/api/v1/assets"): {"asset_id": asset_id, "status": "uploaded", "size_bytes": 1024, "duration_sec": 10.0, "width": 1080, "height": 1920, "video_codec": "h264", "audio_codec": "aac", "has_audio": True, "technical_warnings": []},
        ("get", "/api/v1/assets"): {"items": [common_asset], "next_cursor": None},
        ("get", "/api/v1/assets/{asset_id}"): common_asset,
        ("post", "/api/v1/knowledge"): {"id": profile_id, "job_id": job_id, "status": "queued", "kind": "user_note", "text": "Видео 1 показывает жесты от одного до пяти пальцев.", "source": "Ввод пользователя", "streamer_id": streamer_id, "author_id": user_id, "valid_from": None, "valid_to": None, "active": True, "revision": 1, "knowledge_revision": 1, "created_at": timestamp, "updated_at": timestamp},
        ("get", "/api/v1/knowledge"): {"items": [], "next_cursor": None},
        ("get", "/api/v1/knowledge/{item_id}"): {"id": profile_id, "kind": "user_note", "text": "Видео 1 показывает жесты от одного до пяти пальцев.", "source": "Ввод пользователя", "streamer_id": streamer_id, "author_id": user_id, "valid_from": None, "valid_to": None, "active": True, "revision": 1, "created_at": timestamp, "updated_at": timestamp},
        ("post", "/api/v1/analyses"): {"analysis_id": analysis_id, "job_id": job_id, "status": "queued", "profile_id": profile_id, "profile_revision": 1, "model_id": "mlx-community/Qwen3.5-4B-4bit", "model_revision": "weights-revision", "model_config_revision": "config-revision", "processing_config": {"fps": 4.0}},
        ("get", "/api/v1/jobs"): {"items": [{"id": job_id, "type": "analysis", "analysis_id": analysis_id, "question_id": None, "status": "running", "stage": "vision", "progress": {"processed_units": 4, "total_units": 12, "unit": "segment"}, "attempt": 1, "error": None, "created_at": timestamp, "updated_at": timestamp}], "next_cursor": None},
        ("get", "/api/v1/jobs/{job_id}"): {"id": job_id, "type": "analysis", "analysis_id": analysis_id, "question_id": None, "status": "running", "stage": "vision", "progress": {"processed_units": 4, "total_units": 12, "unit": "segment"}, "attempt": 1, "error": None, "created_at": timestamp, "updated_at": timestamp},
        ("post", "/api/v1/questions"): {"question_id": question_id, "conversation_id": user_id, "job_id": job_id, "status": "queued", "model_id": "mlx-community/Qwen3.5-4B-4bit", "model_revision": "deployed-model-revision", "model_config_revision": "config-revision", "prompt_revision": "qwen-question-v1", "embedding_index_version": "qwen3-embedding-0.6b-v1", "knowledge_revision": 1},
        ("get", "/api/v1/conversations"): {"items": [{"id": user_id, "title": "Сравнение видео", "created_at": timestamp, "updated_at": timestamp, "question_count": 1, "last_question": "Сравни выбранные видео", "last_status": "completed", "sourced_question_count": 1}], "next_cursor": None},
        ("get", "/api/v1/feedback"): {"items": [], "next_cursor": None},
    })
    if (method.lower(), path) in exact:
        return exact[(method.lower(), path)]
    if path == "/api/v1/health":
        return {"status": "ok", "database": "sqlite", "model_runtime": "mlx-vlm"}
    if path == "/api/v1/ready":
        return {"status": "ready", "checks": {"database": "ok", "storage": "ok", "model_runtime": "ok", "model_inference_probe": "not_run", "transcription_inference_probe": "not_run", "embeddings_inference_probe": "not_run", "audio_events_inference_probe": "not_run", "infrastructure": "ok", "analysis_profile": "ok", "probe_mode": "not_run"}}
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


def _contract_schemas() -> dict[str, Any]:
    """Reusable response schemas for the public API contract.

    The route functions intentionally return dictionaries so they can be used
    by the small local UI without a second serialization layer.  OpenAPI still
    needs named response models, otherwise generated clients only see an
    anonymous ``object``.  These schemas document the dictionaries returned by
    the routes without changing runtime behaviour.
    """

    def ref(name: str) -> dict[str, str]:
        return {"$ref": f"#/components/schemas/{name}"}

    def nullable(schema: dict[str, Any]) -> dict[str, Any]:
        return {"anyOf": [schema, {"type": "null"}]}

    def obj(properties: dict[str, Any], required: tuple[str, ...] = (), description: str = "") -> dict[str, Any]:
        value: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            value["required"] = list(required)
        if description:
            value["description"] = description
        return value

    def page(item_schema: dict[str, Any], extra: dict[str, Any] | None = None, description: str = "") -> dict[str, Any]:
        properties = {"items": {"type": "array", "items": item_schema}, "next_cursor": nullable({"type": "string"})}
        if extra:
            properties.update(extra)
        return obj(properties, ("items", "next_cursor"), description)

    uuid_prop = {"type": "string", "format": "uuid"}
    timestamp = {"type": "string", "format": "date-time"}
    nullable_uuid = nullable(uuid_prop)
    nullable_timestamp = nullable(timestamp)

    channel = ref("StreamerChannel")
    streamer = obj(
        {
            "id": uuid_prop,
            "display_name": {"type": "string"},
            "aliases": {"type": "array", "items": {"type": "string"}},
            "channels": {"type": "array", "items": {"anyOf": [channel, {"type": "string"}]}},
            "description": {"type": "string"},
            "author_id": nullable_uuid,
            "revision": {"type": "integer", "minimum": 1},
            "created_at": timestamp,
            "updated_at": timestamp,
        },
        ("id", "display_name", "aliases", "channels", "description", "author_id", "revision", "created_at", "updated_at"),
        "Карточка стримера и текущая ревизия.",
    )
    profile = obj(
        {
            "id": uuid_prop,
            "streamer_id": nullable_uuid,
            "name": {"type": "string"},
            "instructions": {"type": "string"},
            "categories": {"type": "array", "items": {"anyOf": [ref("ProfileCategory"), {"type": "string"}]}},
            "language": {"type": "string"},
            "topics": {"type": "array", "items": {"type": "string"}},
            "entities": {"type": "array", "items": {"type": "string"}},
            "term_dictionary": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "string"}}},
            "response_format": {"type": "string"},
            "author_id": nullable_uuid,
            "revision": {"type": "integer", "minimum": 1},
            "created_at": timestamp,
            "updated_at": timestamp,
        },
        ("id", "name", "instructions", "categories", "language", "topics", "entities", "term_dictionary", "response_format", "author_id", "revision", "created_at", "updated_at"),
        "Профиль анализа и зафиксированные правила модели.",
    )
    knowledge = obj(
        {
            "id": uuid_prop,
            "kind": {"type": "string", "enum": ["user_fact", "user_note"]},
            "text": {"type": "string"},
            "source": {"type": "string"},
            "streamer_id": nullable_uuid,
            "author_id": nullable_uuid,
            "valid_from": nullable_timestamp,
            "valid_to": nullable_timestamp,
            "active": {"type": "boolean"},
            "revision": {"type": "integer", "minimum": 1},
            "created_at": timestamp,
            "updated_at": timestamp,
        },
        ("id", "kind", "text", "source", "active", "revision", "created_at", "updated_at"),
        "Пользовательская запись, доступная поиску по базе знаний.",
    )
    asset = obj(
        {
            "id": uuid_prop,
            "asset_id": uuid_prop,
            "streamer_id": nullable_uuid,
            "title": {"type": "string"},
            "filename": {"type": "string"},
            "source_url": nullable({"type": "string", "format": "uri"}),
            "recorded_at": nullable_timestamp,
            "media_type": {"type": "string", "enum": ["video/mp4", "image/jpeg", "image/png"]},
            "size_bytes": {"type": "integer", "minimum": 0},
            "sha256": {"type": "string"},
            "status": {"type": "string"},
            "created_at": timestamp,
            "duration_sec": nullable({"type": "number", "minimum": 0}),
            "width": nullable({"type": "integer", "minimum": 1}),
            "height": nullable({"type": "integer", "minimum": 1}),
            "video_codec": nullable({"type": "string"}),
            "audio_codec": nullable({"type": "string"}),
            "has_audio": {"type": "boolean"},
            "technical_warnings": {"type": "array", "items": {"type": "string"}},
        },
        ("id", "title", "filename", "media_type", "size_bytes", "sha256", "status", "created_at", "technical_warnings"),
        "Метаданные загруженного видео или изображения; бинарное содержимое выдаётся отдельным endpoint.",
    )
    segment = obj(
        {
            "id": uuid_prop,
            "analysis_id": uuid_prop,
            "kind": {"type": "string", "enum": ["transcript", "speech"]},
            "start_sec": {"type": "number", "minimum": 0},
            "end_sec": {"type": "number", "exclusiveMinimum": 0},
            "text": {"type": "string"},
            "language": nullable({"type": "string"}),
            "speaker_id": nullable({"type": "string"}),
            "evidence_kind": {"type": "string", "enum": ["speech", "visual", "audio_event", "user_input", "interpretation"]},
            "review_status": {"type": "string", "enum": ["unreviewed", "confirmed", "corrected", "rejected", "superseded"]},
            "revision": {"type": "integer", "minimum": 1},
            "created_at": timestamp,
            "updated_at": timestamp,
        },
        ("id", "analysis_id", "start_sec", "end_sec", "text", "evidence_kind", "review_status", "revision"),
        "Речевой или текстовый сегмент с проверяемым интервалом.",
    )
    event = obj(
        {
            "id": uuid_prop,
            "analysis_id": uuid_prop,
            "category": {"type": "string"},
            "label": {"type": "string"},
            "start_sec": {"type": "number", "minimum": 0},
            "end_sec": {"type": "number", "exclusiveMinimum": 0},
            "score": nullable({"type": "number", "minimum": 0, "maximum": 1}),
            "evidence_kind": {"type": "string", "enum": ["visual", "audio_event", "interpretation"]},
            "details": {"type": "object"},
            "review_status": {"type": "string", "enum": ["unreviewed", "confirmed", "corrected", "rejected", "superseded"]},
            "revision": {"type": "integer", "minimum": 1},
            "created_at": timestamp,
            "updated_at": timestamp,
        },
        ("id", "analysis_id", "category", "label", "start_sec", "end_sec", "evidence_kind", "review_status", "revision"),
        "Визуальное или звуковое событие с интервалом и технической оценкой классификатора.",
    )
    frame = obj(
        {
            "id": uuid_prop,
            "analysis_id": uuid_prop,
            "timestamp_sec": {"type": "number", "minimum": 0},
            "path": {"type": "string"},
            "sha256": {"type": "string"},
            "created_at": timestamp,
        },
        ("id", "analysis_id", "timestamp_sec", "path", "sha256", "created_at"),
        "Сохранённый кадр анализа; просмотр выполняется через отдельный content endpoint.",
    )
    processing_config = obj(
        {
            "model": {"type": "string"},
            "model_revision": nullable({"type": "string"}),
            "fps": {"type": "number", "minimum": 0},
            "frame_interval_seconds": {"type": "number", "exclusiveMinimum": 0},
            "segment_seconds": {"type": "number", "exclusiveMinimum": 0},
            "segment_overlap_seconds": {"type": "number", "minimum": 0},
            "max_frames_per_segment": {"type": "integer", "minimum": 1},
            "enable_scene_change_frames": {"type": "boolean"},
            "scene_change_threshold": {"type": "number", "minimum": 0, "maximum": 1},
            "max_tokens": {"type": "integer", "minimum": 1},
            "enable_summary_synthesis": {"type": "boolean", "description": "Включает отдельный текстовый этап общей сводки по речи, изображению и звуку."},
            "context_max_tokens": {"type": "integer", "minimum": 1},
            "visual_retries": {"type": "integer", "minimum": 0},
            "timeout_seconds": {"type": "number", "exclusiveMinimum": 0},
            "question_max_tokens": {"type": "integer", "minimum": 1},
            "question_timeout_seconds": {"type": "number", "exclusiveMinimum": 0},
            "enable_transcription": {"type": "boolean"},
            "whisper_model": {"type": "string"},
            "whisper_model_revision": {"type": ["string", "null"], "description": "Закреплённая ревизия локального snapshot Whisper."},
            "whisper_language": {"type": "string"},
            "whisper_max_tokens": {"type": "integer", "minimum": 1},
            "whisper_timeout_seconds": {"type": "number", "exclusiveMinimum": 0},
            "enable_embeddings": {"type": "boolean"},
            "embedding_model": {"type": "string"},
            "embedding_model_revision": {"type": ["string", "null"], "description": "Закреплённая ревизия весов embedding-модели; смена требует переиндексации."},
            "embedding_dimension": {"type": "integer", "const": 1024, "description": "Фиксированный размер вектора Qwen3-Embedding-0.6B."},
            "embedding_index_version": {"type": "string"},
            "embedding_python_bin": {"type": "string"},
            "embedding_timeout_seconds": {"type": "number", "exclusiveMinimum": 0},
            "enable_audio_events": {"type": "boolean"},
            "audio_events_model": {"type": "string"},
            "audio_event_categories": {"type": "array", "items": {"type": "string"}},
            "audio_event_min_score": {"type": "number", "minimum": 0, "maximum": 1},
            "yamnet_python_bin": {"type": "string"},
            "yamnet_timeout_seconds": {"type": "number", "exclusiveMinimum": 0},
            "effective_frame_interval_seconds": {"type": "number", "exclusiveMinimum": 0},
            "effective_frame_fps": {"type": "number", "exclusiveMinimum": 0},
            "effective_video_max_frames": {"type": "integer", "minimum": 1},
            "configured_segment_seconds": {"type": "number", "exclusiveMinimum": 0},
            "effective_segment_seconds": {"type": "number", "exclusiveMinimum": 0},
        },
        description="Неподвижный снимок настроек, с которыми было поставлено и выполнено задание.",
    )
    job_progress = obj(
        {
            "processed_units": {"type": "integer", "minimum": 0},
            "total_units": nullable({"type": "integer", "minimum": 0}),
            "unit": {"type": "string"},
            "peak_memory_mb": {"type": "number", "minimum": 0},
            "queue_wait_ms": {"type": "number", "minimum": 0},
            "last_heartbeat_at": nullable_timestamp,
            "stages": {"type": "object", "additionalProperties": {"type": "object"}},
        },
        description="Монотонный прогресс задания и наблюдаемое пиковое потребление памяти.",
    )
    job = ref("JobStatus")
    schemas: dict[str, Any] = {
        "User": obj({"id": uuid_prop, "username": {"type": "string"}, "role": {"type": "string", "enum": ["admin", "member"]}, "access_enabled": {"type": "boolean"}, "created_at": timestamp, "updated_at": timestamp}, ("id", "username", "role", "created_at"), "Пользователь и его состояние доступа."),
        "Token": obj({"id": uuid_prop, "user_id": uuid_prop, "username": {"type": "string"}, "role": {"type": "string", "enum": ["admin", "member"]}, "token_prefix": {"type": "string"}, "created_at": timestamp, "revoked_at": nullable_timestamp, "access_enabled": {"type": "boolean"}, "active_token_count": {"type": "integer", "minimum": 0}}, ("id", "user_id", "username", "role", "token_prefix", "created_at", "revoked_at", "access_enabled"), "Токен с безопасным префиксом; полный секрет никогда не возвращается в списках."),
        "TokenIssue": obj({"id": uuid_prop, "user_id": uuid_prop, "username": {"type": "string"}, "role": {"type": "string", "enum": ["admin", "member"]}, "access_enabled": {"type": "boolean"}, "access_token": {"type": "string", "description": "Полный секрет. Сохраните его сейчас: повторно он не показывается."}, "token_type": {"type": "string", "enum": ["bearer"]}, "created_at": timestamp}, ("id", "user_id", "username", "role", "access_enabled", "access_token", "token_type", "created_at"), "Одноразовый ответ с полным секретом нового токена."),
        "AuthToken": obj({"access_token": {"type": "string"}, "token_type": {"type": "string", "enum": ["bearer"]}, "username": {"type": "string"}, "role": {"type": "string", "enum": ["admin", "member"]}, "access_enabled": {"type": "boolean"}}, ("access_token", "token_type", "username", "role", "access_enabled"), "Ответ выдачи Bearer-токена."),
        "AccessUpdateResult": obj({"id": uuid_prop, "username": {"type": "string"}, "role": {"type": "string"}, "access_enabled": {"type": "boolean"}}, ("id", "username", "role", "access_enabled")),
        "Streamer": streamer,
        "StreamerRevision": obj({"id": uuid_prop, "streamer_id": uuid_prop, "revision": {"type": "integer", "minimum": 1}, "display_name": {"type": "string"}, "aliases": {"type": "array", "items": {"type": "string"}}, "channels": {"type": "array", "items": {"anyOf": [channel, {"type": "string"}]}}, "description": {"type": "string"}, "created_at": timestamp}, ("id", "streamer_id", "revision", "display_name", "aliases", "channels", "description", "created_at"), "Снимок конкретной ревизии стримера."),
        "Profile": profile,
        "ProfileRevision": obj({"id": uuid_prop, "profile_id": uuid_prop, "revision": {"type": "integer", "minimum": 1}, "name": {"type": "string"}, "instructions": {"type": "string"}, "categories": {"type": "array", "items": {"anyOf": [ref("ProfileCategory"), {"type": "string"}]}}, "language": {"type": "string"}, "topics": {"type": "array", "items": {"type": "string"}}, "entities": {"type": "array", "items": {"type": "string"}}, "term_dictionary": {"type": "object"}, "response_format": {"type": "string"}, "created_at": timestamp}, ("id", "profile_id", "revision", "name", "instructions", "categories", "language", "topics", "entities", "term_dictionary", "response_format", "created_at"), "Снимок конкретной ревизии профиля."),
        "Knowledge": knowledge,
        "KnowledgeAccepted": obj({"id": uuid_prop, "job_id": uuid_prop, "status": {"type": "string", "enum": ["queued"]}, "kind": {"type": "string", "enum": ["user_fact", "user_note"]}, "text": {"type": "string"}, "source": {"type": "string"}, "streamer_id": nullable_uuid, "author_id": nullable_uuid, "valid_from": nullable_timestamp, "valid_to": nullable_timestamp, "active": {"type": "boolean"}, "revision": {"type": "integer", "minimum": 1}, "knowledge_revision": {"type": "integer", "minimum": 0}, "created_at": timestamp, "updated_at": timestamp}, ("id", "job_id", "status", "kind", "text", "active", "revision", "knowledge_revision", "created_at", "updated_at"), "Поставленная в очередь запись пользовательского знания; knowledge_revision фиксирует состояние базы знаний на момент публикации."),
        "KnowledgeRevision": obj({"id": uuid_prop, "knowledge_id": uuid_prop, "revision": {"type": "integer", "minimum": 1}, "kind": {"type": "string", "enum": ["user_fact", "user_note"]}, "text": {"type": "string"}, "source": {"type": "string"}, "author_id": nullable_uuid, "valid_from": nullable_timestamp, "valid_to": nullable_timestamp, "active": {"type": "boolean"}, "created_at": timestamp}, ("id", "knowledge_id", "revision", "kind", "text", "source", "active", "created_at"), "Снимок конкретной ревизии пользовательского знания."),
        "Asset": asset,
        "AssetUpload": obj({"asset_id": uuid_prop, "status": {"type": "string", "enum": ["uploaded"]}, "size_bytes": {"type": "integer", "minimum": 0}, "duration_sec": nullable({"type": "number", "minimum": 0}), "width": nullable({"type": "integer", "minimum": 1}), "height": nullable({"type": "integer", "minimum": 1}), "video_codec": nullable({"type": "string"}), "audio_codec": nullable({"type": "string"}), "has_audio": {"type": "boolean"}, "technical_warnings": {"type": "array", "items": {"type": "string"}}}, ("asset_id", "status", "size_bytes", "technical_warnings"), "Результат загрузки материала и его технические характеристики."),
        "MediaTicket": obj({"ticket_id": uuid_prop, "url": {"type": "string", "description": "Короткоживущий URL с ресурсной областью; не является Bearer-токеном."}, "media_type": {"type": "string"}, "filename": {"type": "string"}, "expires_at": timestamp}, ("ticket_id", "url", "media_type", "filename", "expires_at"), "Временная ссылка для потокового просмотра одного материала или кадра."),
        "Segment": segment,
        "Event": event,
        "AudioEvent": obj(
            {
                "category": {"type": "string", "enum": ["music", "laughter", "shout"]},
                "label": {"type": "string"},
                "score": {"type": "number", "minimum": 0, "maximum": 1},
                "threshold": nullable({"type": "number", "minimum": 0, "maximum": 1}),
                "start_sec": {"type": "number", "minimum": 0},
                "end_sec": {"type": "number", "exclusiveMinimum": 0},
            },
            ("category", "label", "score", "start_sec", "end_sec"),
            "Звуковое событие YAMNet с исходной меткой, оценкой и применённым порогом; у старых записей threshold может быть null.",
        ),
        "Frame": frame,
        "ProcessingConfig": processing_config,
        "JobProgress": job_progress,
        "StreamerPage": page(ref("Streamer")),
        "StreamerRevisionList": {"type": "array", "items": ref("StreamerRevision"), "description": "История ревизий стримера, от новой к старой."},
        "ProfilePage": page(ref("Profile")),
        "ProfileRevisionList": {"type": "array", "items": ref("ProfileRevision"), "description": "История ревизий профиля, от новой к старой."},
        "KnowledgePage": page(ref("Knowledge")),
        "KnowledgeRevisionList": {"type": "array", "items": ref("KnowledgeRevision"), "description": "История ревизий знания, от новой к старой."},
        "AssetPage": page(ref("Asset")),
        "SegmentPage": page(ref("Segment")),
        "EventPage": page(ref("Event")),
        "FramePage": page(ref("Frame")),
        "UserPage": page(ref("User")),
        "TokenPage": page(ref("Token"), {"active_count": {"type": "integer", "minimum": 0}, "revoked_count": {"type": "integer", "minimum": 0}}),
        "RestoreResult": obj({"status": {"type": "string", "enum": ["restored"]}, "restored_from_revision": {"type": "integer", "minimum": 1}, "revision": {"type": "integer", "minimum": 1}, "streamer": nullable(ref("Streamer")), "profile": nullable(ref("Profile"))}, ("status", "restored_from_revision", "revision")),
        "AnalysisAccepted": obj({"analysis_id": uuid_prop, "job_id": uuid_prop, "status": {"type": "string", "enum": ["queued"]}, "profile_id": nullable_uuid, "profile_revision": nullable({"type": "integer", "minimum": 1}), "model_id": nullable({"type": "string"}), "model_revision": nullable({"type": "string"}), "model_config_revision": nullable({"type": "string"}), "processing_config": ref("ProcessingConfig")}, ("analysis_id", "job_id", "status")),
        "AnalysisListItem": obj({"id": uuid_prop, "asset_id": uuid_prop, "title": {"type": "string"}, "filename": {"type": "string"}, "status": {"type": "string"}, "summary": {"type": "string"}, "review_status": nullable({"type": "string"}), "warnings": {"type": "array", "items": {"type": "string"}}, "job_id": nullable_uuid, "stage": nullable({"type": "string"}), "progress": {"type": "object"}, "error": nullable({"type": "string"}), "created_at": timestamp, "updated_at": timestamp}, ("id", "asset_id", "status", "summary", "warnings", "created_at", "updated_at")),
        "AnalysisPage": page(ref("AnalysisListItem")),
        "AnalysisRevision": obj({"id": uuid_prop, "analysis_id": uuid_prop, "revision": {"type": "integer", "minimum": 1}, "summary": {"type": "string"}, "structured_result": {"type": "object"}, "transcript": {"type": "string"}, "audio_events": {"type": "array", "items": ref("AudioEvent")}, "warnings": {"type": "array", "items": {"type": "string"}}, "review_status": {"type": "string"}, "source": {"type": "string"}, "created_at": timestamp}, ("id", "analysis_id", "revision", "summary", "warnings", "created_at")),
        "AnalysisRevisionPage": obj({"items": {"type": "array", "items": ref("AnalysisRevision")}, "current_revision": nullable({"type": "integer", "minimum": 1})}, ("items", "current_revision")),
        "QuestionAccepted": obj({"question_id": uuid_prop, "conversation_id": uuid_prop, "job_id": uuid_prop, "status": {"type": "string", "enum": ["queued"]}, "model_id": nullable({"type": "string"}), "model_revision": nullable({"type": "string"}), "model_config_revision": nullable({"type": "string"}), "prompt_revision": {"type": "string"}, "embedding_index_version": nullable({"type": "string"}), "knowledge_revision": {"type": "integer", "minimum": 0}}, ("question_id", "conversation_id", "job_id", "status", "knowledge_revision")),
        "ConversationSummary": obj({"id": uuid_prop, "title": {"type": "string"}, "created_at": timestamp, "updated_at": timestamp, "question_count": {"type": "integer", "minimum": 0}, "last_question": nullable({"type": "string"}), "last_status": nullable({"type": "string"}), "sourced_question_count": {"type": "integer", "minimum": 0}}, ("id", "title", "created_at", "updated_at", "question_count", "last_question", "last_status", "sourced_question_count")),
        "ConversationPage": page(ref("ConversationSummary")),
        "Conversation": obj({"id": uuid_prop, "title": {"type": "string"}, "created_at": timestamp, "updated_at": timestamp, "questions": {"type": "array", "items": ref("QuestionResult")}, "next_cursor": nullable({"type": "string"})}, ("id", "title", "created_at", "updated_at", "questions", "next_cursor")),
        "ResultRevision": obj({"id": uuid_prop, "target_type": {"type": "string", "enum": ["segment", "event", "answer"]}, "target_id": uuid_prop, "revision": {"type": "integer", "minimum": 1}, "value": {"type": "object"}, "source": {"type": "string"}, "feedback_id": nullable_uuid, "created_at": timestamp}, ("id", "target_type", "target_id", "revision", "value", "created_at")),
        "ResultRevisionPage": page(ref("ResultRevision")),
        "Feedback": obj({"id": uuid_prop, "target_type": {"type": "string", "enum": ["analysis", "segment", "event", "answer"]}, "target_id": uuid_prop, "action": {"type": "string", "enum": ["confirm", "reject", "correct"]}, "expected_revision": {"type": "integer", "minimum": 1}, "revision": {"type": "integer", "minimum": 1}, "corrected_value": {}, "comment": {"type": "string"}, "author_id": nullable_uuid, "status": {"type": "string"}, "job_id": nullable_uuid, "created_at": timestamp}, ("id", "target_type", "target_id", "action", "revision", "status", "created_at")),
        "FeedbackPage": page(ref("Feedback")),
        "Backup": obj({"filename": {"type": "string"}, "size_bytes": {"type": "integer", "minimum": 0}, "created_at": timestamp, "verified": {"type": "boolean"}}, ("filename", "size_bytes", "created_at")),
        "BackupPage": obj({"items": {"type": "array", "items": ref("Backup")}}, ("items",)),
        "BackupResult": obj({"status": {"type": "string", "enum": ["completed", "verified"]}, "filename": {"type": "string"}, "size_bytes": {"type": "integer", "minimum": 0}, "verified": {"type": "boolean"}, "verified_at": nullable_timestamp}, ("status", "filename", "size_bytes")),
        "MutationStatus": obj({"status": {"type": "string"}}, ("status",)),
        "JobActionResult": obj({"job_id": uuid_prop, "analysis_id": nullable_uuid, "question_id": nullable_uuid, "status": {"type": "string"}, "cancel_requested": {"type": "boolean"}, "deduplicated": {"type": "boolean"}}, ("job_id", "status"), "Ответ операции отмены или повторной постановки задания."),
        "JobStatus": obj({"id": uuid_prop, "type": {"type": "string", "enum": ["analysis", "question", "index_update"]}, "analysis_id": nullable_uuid, "question_id": nullable_uuid, "status": {"type": "string", "enum": ["queued", "running", "completed", "failed", "cancelled"]}, "stage": {"type": "string"}, "progress": ref("JobProgress"), "attempt": {"type": "integer", "minimum": 1}, "error": nullable({"type": "string"}), "cancel_requested": {"type": "boolean"}, "created_at": timestamp, "updated_at": timestamp, "finished_at": nullable_timestamp, "title": nullable({"type": "string"}), "filename": nullable({"type": "string"}), "question": nullable({"type": "string"})}, ("id", "type", "status", "stage", "progress", "attempt", "error", "created_at", "updated_at"), "Состояние фонового задания, включая текущую стадию и прогресс."),
        "JobPage": page(ref("JobStatus")),
        "Ready": obj({"status": {"type": "string", "enum": ["ready", "not_ready"]}, "checks": {"type": "object", "additionalProperties": {"type": "string"}}}, ("status", "checks")),
        "Health": obj({"status": {"type": "string"}, "database": {"type": "string"}, "model_runtime": {"type": "string"}}, ("status", "database", "model_runtime")),
        "UiConfig": obj({"design": {"type": "string"}}, ("design",)),
        "QuestionResult": obj({
            "id": uuid_prop, "question": {"type": "string"}, "answer": nullable({"type": "string"}),
            "status": {"type": "string"}, "revision": {"type": "integer", "minimum": 1},
            "source_ids": {"type": "array", "items": {"type": "string"}},
            "sources": {"type": "array", "items": ref("EvidenceSource")},
            "coverage": {"type": "string", "enum": ["complete", "partial", "unknown"]},
            "insufficient_evidence": {"type": "boolean"}, "warnings": {"type": "array", "items": {"type": "string"}},
            "model_id": nullable({"type": "string"}), "model_revision": nullable({"type": "string"}),
            "model_config_revision": nullable({"type": "string"}), "processing_config": ref("ProcessingConfig"),
            "prompt_revision": {"type": "string"}, "embedding_index_version": nullable({"type": "string"}),
        }, ("id", "question", "status", "revision", "sources", "coverage", "warnings"), "Сохранённый вопрос и ответ по материалам."),
        "AnalysisResult": obj({
            "id": uuid_prop, "asset_id": uuid_prop, "status": {"type": "string"}, "revision": {"type": "integer", "minimum": 1},
            "summary": {"type": "string"}, "transcript": {"type": "string"},
            "structured_result": ref("StructuredAnalysisResult"), "audio_events": {"type": "array", "items": ref("AudioEvent")},
            "warnings": {"type": "array", "items": {"type": "string"}}, "review_status": {"type": "string"},
            "model_id": nullable({"type": "string"}), "model_revision": nullable({"type": "string"}),
            "model_config_revision": nullable({"type": "string"}), "processing_config": ref("ProcessingConfig"), "created_at": timestamp, "updated_at": timestamp,
        }, ("id", "asset_id", "status", "revision", "summary", "warnings"), "Полный результат анализа и сохранённая конфигурация обработки."),
    }
    # Keep the actual analysis/question schemas richer than the list item
    # variants and reuse them from the endpoint mappings below.
    schemas["QuestionResult"]["properties"].update({
        "mode": {"type": "string", "enum": ["knowledge", "general"]},
        "conversation_id": uuid_prop,
        "scope": ref("QuestionScope"),
        "image_asset_ids": {"type": "array", "items": uuid_prop},
        "model_id": nullable({"type": "string"}),
        "model_revision": nullable({"type": "string"}),
        "model_config_revision": nullable({"type": "string"}),
                    "processing_config": {"$ref": "#/components/schemas/ProcessingConfig"},
        "prompt_revision": {"type": "string"},
        "embedding_index_version": nullable({"type": "string"}),
        "profile_revision": nullable({"type": "integer", "minimum": 1}),
        "knowledge_revision": nullable({"type": "integer", "minimum": 0}),
        "job_id": nullable_uuid,
        "job_status": nullable({"type": "string"}),
        "job_stage": nullable({"type": "string"}),
        "job_progress": {"type": "object"},
        "error": nullable({"type": "string"}),
        "review_status": {"type": "string"},
        "created_at": timestamp,
        "updated_at": timestamp,
    })
    schemas["QuestionResult"]["required"] += ["mode", "conversation_id", "answer", "coverage", "insufficient_evidence", "warnings", "created_at", "updated_at"]
    schemas["AnalysisResult"]["properties"].update({
        "title": {"type": "string"}, "filename": {"type": "string"}, "profile_id": nullable_uuid,
        "profile_revision": nullable({"type": "integer", "minimum": 1}), "job_id": nullable_uuid,
        "job_type": nullable({"type": "string"}), "job_stage": nullable({"type": "string"}),
        "job_progress": {"type": "object"}, "job_attempt": {"type": "integer", "minimum": 1},
        "job_error": nullable({"type": "string"}), "job_updated_at": nullable_timestamp,
        "review_status": {"type": "string"},
    })
    schemas["AnalysisResult"]["required"] += ["structured_result", "transcript", "audio_events", "model_id", "model_revision", "model_config_revision", "processing_config", "created_at", "updated_at"]
    return schemas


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
                "error": {"type": "object", "properties": {"code": {"type": "string", "enum": ["VALIDATION_ERROR", "REVISION_CONFLICT", "EMPTY_SCOPE", "IDEMPOTENCY_CONFLICT", "IDEMPOTENCY_IN_PROGRESS", "UNSUPPORTED_MEDIA", "FILE_TOO_LARGE", "DISK_SPACE_LOW", "INVALID_RANGE", "RATE_LIMITED", "CONFLICT", "HTTP_400", "HTTP_401", "HTTP_403", "HTTP_404", "HTTP_409", "HTTP_413", "HTTP_415", "HTTP_416", "HTTP_422", "HTTP_429", "HTTP_507", "INTERNAL_ERROR"], "example": "HTTP_404"}, "message": {"type": "string"}, "details": {"anyOf": [{"type": "object"}, {"type": "array"}]}, "request_id": {"type": "string", "format": "uuid"}}, "required": ["code", "message", "details", "request_id"]},
                "detail": {"description": "Обратная совместимость с клиентами. Для ошибок проверки это может быть массив ошибок.", "anyOf": [{"type": "string"}, {"type": "array"}, {"type": "object"}]},
            },
            "required": ["error", "detail"],
            "example": {"error": {"code": "HTTP_404", "message": "Материал не найден.", "details": {}, "request_id": "uuid"}, "detail": "Материал не найден."},
        }
        components["schemas"].update({
            "EvidenceSource": {
                "type": "object",
                "description": "Проверяемый фрагмент, переданный модели и показанный пользователю.",
                "properties": {
                    "id": {"type": "string", "example": "S1"},
                    "kind": {"type": "string", "example": "visual"},
                    "analysis_id": {"type": "string", "format": "uuid"},
                    "asset_id": {"type": "string", "format": "uuid"},
                    "evidence_id": {"type": "string", "format": "uuid"},
                    "title": {"type": "string"},
                    "start_sec": {"type": ["number", "null"]},
                    "end_sec": {"type": ["number", "null"]},
                    "excerpt": {"type": "string"},
                    "review_status": {"type": "string"},
                },
                "required": ["id", "kind", "excerpt", "review_status"],
            },
            "StructuredAnalysisResult": {
                "type": "object",
                "description": "Нормализованный результат визуального и мультимодального анализа.",
                "properties": {
                    "schema_version": {"type": "integer", "example": 1},
                    "parse_status": {"type": "string", "enum": ["valid", "partial", "invalid", "unavailable"]},
                    "summary": {"type": "string"},
                    "scene_type": {"type": "string"},
                    "segment_coverage": {"type": "array", "items": {"type": "object", "properties": {"start_sec": {"type": "number"}, "end_sec": {"type": "number"}}, "required": ["start_sec", "end_sec"]}},
                    "frame_sampling": {"type": "object", "description": "Фактический профиль и охват выборки кадров."},
                    "stage_results": {"type": "object", "additionalProperties": {"type": "object"}},
                    "observations": {"type": "array", "items": {"type": "object"}},
                    "events": {"type": "array", "items": {"type": "object"}},
                    "screen_text": {"type": "array", "items": {"type": "object"}},
                    "topics": {"type": "array", "items": {"type": "string"}},
                    "quotes": {"type": "array", "items": {"type": "object"}},
                    "interpretations": {"type": "array", "items": {"type": "object"}},
                    "synthesis": {"type": "object"},
                    "evidence": {"type": "object"},
                    "provenance": {"type": "object"},
                    "warnings": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["schema_version", "parse_status", "summary", "scene_type", "warnings"],
            },
            "AnalysisResult": {
                "type": "object",
                "description": "Результат анализа с текущей ревизией и состоянием фоновых стадий.",
                "properties": {
                    "id": {"type": "string", "format": "uuid"},
                    "asset_id": {"type": "string", "format": "uuid"},
                    "status": {"type": "string"},
                    "revision": {"type": "integer"},
                    "summary": {"type": "string"},
                    "transcript": {"type": "string"},
                    "structured_result": {"$ref": "#/components/schemas/StructuredAnalysisResult"},
                    "audio_events": {"type": "array", "items": {"$ref": "#/components/schemas/AudioEvent"}},
                    "warnings": {"type": "array", "items": {"type": "string"}},
                    "review_status": {"type": "string"},
                    "model_id": {"type": ["string", "null"]},
                    "model_revision": {"type": ["string", "null"]},
                    "model_config_revision": {"type": ["string", "null"]},
                    "processing_config": {"$ref": "#/components/schemas/ProcessingConfig"},
                    "created_at": {"type": "string", "format": "date-time"},
                    "updated_at": {"type": "string", "format": "date-time"},
                },
                "required": ["id", "asset_id", "status", "revision", "summary", "warnings"],
            },
            "JobStatus": {
                "type": "object",
                "description": "Состояние фонового задания и его прогресс.",
                "properties": {
                    "id": {"type": "string", "format": "uuid"},
                    "type": {"type": "string"},
                    "status": {"type": "string", "enum": ["queued", "running", "completed", "failed", "cancelled"]},
                    "stage": {"type": "string"},
                    "progress": {"type": "object", "properties": {"processed_units": {"type": "integer"}, "total_units": {"type": "integer"}, "peak_memory_mb": {"type": "number"}}},
                    "error": {"type": ["string", "null"]},
                    "created_at": {"type": "string", "format": "date-time"},
                    "updated_at": {"type": "string", "format": "date-time"},
                },
                "required": ["id", "type", "status", "stage", "progress"],
            },
        })
        # Replace anonymous dictionary responses with stable, reusable models
        # so generated clients can validate the actual API payloads.
        components["schemas"].update(_contract_schemas())
        # Sources are intentionally discriminated by kind.  This prevents a
        # client from treating a knowledge note as if it were a media
        # timestamp and makes the provenance rules from the specification
        # machine-readable.
        source_common = {
            "id": {"type": "string", "example": "S1"},
            "excerpt": {"type": "string"},
            "review_status": {"type": "string", "enum": ["unreviewed", "confirmed", "corrected", "rejected", "superseded"]},
        }
        components["schemas"].update({
            "TranscriptSource": {"type": "object", "properties": {**source_common, "kind": {"type": "string", "enum": ["transcript", "speech"]}, "asset_id": {"type": "string", "format": "uuid"}, "analysis_id": {"type": "string", "format": "uuid"}, "evidence_id": {"type": "string", "format": "uuid"}, "source_segment_id": {"type": ["string", "null"], "format": "uuid", "description": "Для цитаты — точный Whisper-сегмент, из которого взят интервал."}, "title": {"type": "string"}, "start_sec": {"type": "number", "minimum": 0}, "end_sec": {"type": "number", "exclusiveMinimum": 0}}, "required": ["id", "kind", "asset_id", "analysis_id", "evidence_id", "start_sec", "end_sec", "excerpt", "review_status"]},
            "VisualSource": {"type": "object", "properties": {**source_common, "kind": {"type": "string", "enum": ["visual"]}, "asset_id": {"type": "string", "format": "uuid"}, "analysis_id": {"type": "string", "format": "uuid"}, "evidence_id": {"type": "string", "format": "uuid"}, "title": {"type": "string"}, "start_sec": {"type": ["number", "null"], "minimum": 0}, "end_sec": {"type": ["number", "null"], "exclusiveMinimum": 0}, "details": {"type": "object"}}, "required": ["id", "kind", "asset_id", "evidence_id", "excerpt", "review_status"]},
            "AudioEventSource": {"type": "object", "properties": {**source_common, "kind": {"type": "string", "enum": ["audio_event"]}, "asset_id": {"type": "string", "format": "uuid"}, "analysis_id": {"type": "string", "format": "uuid"}, "evidence_id": {"type": "string", "format": "uuid"}, "title": {"type": "string"}, "start_sec": {"type": "number", "minimum": 0}, "end_sec": {"type": "number", "exclusiveMinimum": 0}, "details": {"type": "object"}}, "required": ["id", "kind", "asset_id", "analysis_id", "evidence_id", "start_sec", "end_sec", "excerpt", "review_status"]},
            "KnowledgeSource": {"type": "object", "properties": {**source_common, "kind": {"type": "string", "enum": ["knowledge"]}, "knowledge_id": {"type": "string", "format": "uuid"}, "revision": {"type": "integer", "minimum": 1}, "source": {"type": "string"}}, "required": ["id", "kind", "knowledge_id", "revision", "excerpt", "review_status"]},
            "AnalysisCorrectionSource": {"type": "object", "properties": {**source_common, "kind": {"type": "string", "enum": ["analysis_correction"]}, "asset_id": {"type": "string", "format": "uuid"}, "analysis_id": {"type": "string", "format": "uuid"}, "evidence_id": {"type": "string", "format": "uuid"}, "title": {"type": "string"}, "revision": {"type": "integer", "minimum": 1}, "start_sec": {"type": ["number", "null"], "minimum": 0}, "end_sec": {"type": ["number", "null"], "exclusiveMinimum": 0}, "details": {"type": "object"}}, "required": ["id", "kind", "asset_id", "analysis_id", "evidence_id", "revision", "excerpt", "review_status"]},
        })
        components["schemas"]["EvidenceSource"] = {
            "oneOf": [
                {"$ref": "#/components/schemas/TranscriptSource"},
                {"$ref": "#/components/schemas/VisualSource"},
                {"$ref": "#/components/schemas/AudioEventSource"},
                {"$ref": "#/components/schemas/KnowledgeSource"},
                {"$ref": "#/components/schemas/AnalysisCorrectionSource"},
            ],
            "discriminator": {"propertyName": "kind", "mapping": {"transcript": "#/components/schemas/TranscriptSource", "speech": "#/components/schemas/TranscriptSource", "visual": "#/components/schemas/VisualSource", "audio_event": "#/components/schemas/AudioEventSource", "knowledge": "#/components/schemas/KnowledgeSource", "analysis_correction": "#/components/schemas/AnalysisCorrectionSource"}},
            "description": "Дискриминированный источник ответа: речевой/визуальный/звуковой фрагмент или пользовательское знание.",
        }
        schema_examples = {
            "UserCreate": {"username": "user1", "password": "strong-password", "role": "member"},
            "LoginCreate": {"username": "Admin", "password": "strong-password"},
            "StreamerCreate": {"display_name": "Тестовый стример", "aliases": ["test"], "channels": [{"platform": "youtube", "url": "https://example.com/channel", "external_id": "channel-1"}], "description": "Описание"},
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
            ("patch", "/api/v1/streamers/{streamer_id}"),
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

                response_refs = {
                    # Health and configuration
                    ("get", "/api/v1/config/ui", "200"): "UiConfig",
                    ("get", "/api/v1/health", "200"): "Health",
                    ("get", "/api/v1/ready", "200"): "Ready",
                    # Authentication and administration
                    ("post", "/api/v1/auth/register", "201"): "User",
                    ("post", "/api/v1/auth/token", "200"): "AuthToken",
                    ("get", "/api/v1/auth/me", "200"): "User",
                    ("post", "/api/v1/auth/revoke", "200"): "MutationStatus",
                    ("get", "/api/v1/admin/users", "200"): "UserPage",
                    ("get", "/api/v1/admin/tokens", "200"): "TokenPage",
                    ("patch", "/api/v1/admin/users/{user_id}/access", "200"): "AccessUpdateResult",
                    ("post", "/api/v1/admin/users/{user_id}/tokens", "201"): "TokenIssue",
                    ("patch", "/api/v1/admin/tokens/{token_id}/revoke", "200"): "MutationStatus",
                    ("post", "/api/v1/admin/backup", "200"): "BackupResult",
                    ("get", "/api/v1/admin/backups", "200"): "BackupPage",
                    ("post", "/api/v1/admin/backups/{filename}/verify", "200"): "BackupResult",
                    # Streamers, profiles, knowledge and materials
                    ("post", "/api/v1/streamers", "201"): "Streamer",
                    ("get", "/api/v1/streamers", "200"): "StreamerPage",
                    ("get", "/api/v1/streamers/{streamer_id}", "200"): "Streamer",
                    ("get", "/api/v1/streamers/{streamer_id}/revisions", "200"): "StreamerRevisionList",
                    ("patch", "/api/v1/streamers/{streamer_id}", "200"): "Streamer",
                    ("post", "/api/v1/streamers/{streamer_id}/revisions/{revision}/restore", "200"): "RestoreResult",
                    ("post", "/api/v1/assets", "201"): "AssetUpload",
                    ("get", "/api/v1/assets", "200"): "AssetPage",
                    ("get", "/api/v1/assets/{asset_id}", "200"): "Asset",
                    ("post", "/api/v1/media/tickets", "201"): "MediaTicket",
                    ("post", "/api/v1/profiles", "201"): "Profile",
                    ("get", "/api/v1/profiles", "200"): "ProfilePage",
                    ("get", "/api/v1/profiles/{profile_id}", "200"): "Profile",
                    ("patch", "/api/v1/profiles/{profile_id}", "200"): "Profile",
                    ("get", "/api/v1/profiles/{profile_id}/revisions", "200"): "ProfileRevisionList",
                    ("post", "/api/v1/profiles/{profile_id}/revisions/{revision}/restore", "200"): "RestoreResult",
                    ("post", "/api/v1/knowledge", "202"): "KnowledgeAccepted",
                    ("get", "/api/v1/knowledge", "200"): "KnowledgePage",
                    ("get", "/api/v1/knowledge/{item_id}", "200"): "Knowledge",
                    ("patch", "/api/v1/knowledge/{item_id}", "202"): "KnowledgeAccepted",
                    ("get", "/api/v1/knowledge/{item_id}/revisions", "200"): "KnowledgeRevisionList",
                    # Analysis and jobs
                    ("post", "/api/v1/analyses", "202"): "AnalysisAccepted",
                    ("get", "/api/v1/analyses", "200"): "AnalysisPage",
                    ("get", "/api/v1/jobs", "200"): "JobPage",
                    ("get", "/api/v1/jobs/{job_id}", "200"): "JobStatus",
                    ("post", "/api/v1/jobs/{job_id}/cancel", "202"): "JobActionResult",
                    ("post", "/api/v1/jobs/{job_id}/retry", "202"): "JobActionResult",
                    ("get", "/api/v1/analyses/{analysis_id}", "200"): "AnalysisResult",
                    ("get", "/api/v1/analyses/{analysis_id}/revisions", "200"): "AnalysisRevisionPage",
                    ("post", "/api/v1/analyses/{analysis_id}/revisions/{revision}/restore", "200"): "RestoreResult",
                    ("get", "/api/v1/analyses/{analysis_id}/segments", "200"): "SegmentPage",
                    ("get", "/api/v1/analyses/{analysis_id}/events", "200"): "EventPage",
                    ("get", "/api/v1/analyses/{analysis_id}/frames", "200"): "FramePage",
                    # Questions and review
                    ("post", "/api/v1/questions", "202"): "QuestionAccepted",
                    ("get", "/api/v1/questions/{question_id}", "200"): "QuestionResult",
                    ("get", "/api/v1/conversations", "200"): "ConversationPage",
                    ("get", "/api/v1/conversations/{conversation_id}", "200"): "Conversation",
                    ("get", "/api/v1/results/{target_type}/{target_id}/revisions", "200"): "ResultRevisionPage",
                    ("post", "/api/v1/results/{target_type}/{target_id}/revisions/{revision}/restore", "200"): "RestoreResult",
                    ("post", "/api/v1/feedback", "202"): "Feedback",
                    ("get", "/api/v1/feedback", "200"): "FeedbackPage",
                }
                response_schema_name = response_refs.get((method, path, "200")) or response_refs.get((method, path, "201")) or response_refs.get((method, path, "202"))
                if response_schema_name:
                    response_status = "201" if (method, path, "201") in response_refs else "202" if (method, path, "202") in response_refs else "200"
                    response = operation.setdefault("responses", {}).setdefault(response_status, {})
                    response.setdefault("content", {}).setdefault("application/json", {})["schema"] = {"$ref": f"#/components/schemas/{response_schema_name}"}

                # The token is entered once through Swagger's Authorize button.
                # FastAPI also exposes Header(None) as a normal parameter; that
                # duplicate field is confusing and is removed from the contract.
                parameters = []
                for parameter in operation.get("parameters", []):
                    name = parameter.get("name")
                    if name == "authorization" and path.startswith("/api/v1/") and not is_public_path(path):
                        continue
                    if name in PARAMETER_DESCRIPTIONS:
                        parameter["description"] = PARAMETER_DESCRIPTIONS[name]
                    if name == "limit":
                        parameter.setdefault("schema", {}).update({"minimum": 1, "maximum": 100, "default": 20})
                        parameter.setdefault("example", 20)
                    elif name == "cursor":
                        parameter.setdefault("example", "eyJjcmVhdGVkX2F0Ijoi...")
                    elif name == "Idempotency-Key":
                        parameter.setdefault("schema", {}).update({"minLength": 1, "maxLength": 200})
                        parameter.setdefault("example", "analysis-20261204-001")
                    elif name in {"recorded_from", "recorded_to"}:
                        parameter["description"] = "Граница периода в ISO 8601."
                        parameter.setdefault("example", "2026-12-01T00:00:00Z")
                    if name in {"streamer_id", "profile_id", "asset_id", "analysis_id", "job_id", "question_id", "conversation_id", "user_id", "token_id", "frame_id", "item_id", "target_id"}:
                        parameter_schema = parameter.setdefault("schema", {})
                        if "anyOf" in parameter_schema:
                            for branch in parameter_schema["anyOf"]:
                                if branch.get("type") == "string":
                                    branch.update({"format": "uuid", "example": "11111111-1111-4111-8111-111111111111"})
                        else:
                            parameter_schema.update({"format": "uuid", "example": "11111111-1111-4111-8111-111111111111"})
                    if name == "revision":
                        parameter.setdefault("schema", {}).update({"minimum": 1, "example": 1})
                    if name == "target_type":
                        parameter.setdefault("schema", {}).update({"enum": ["segment", "event", "answer"], "example": "segment"})
                    if name == "type":
                        parameter.setdefault("schema", {}).update({"enum": ["analysis", "question", "index_update"], "example": "analysis"})
                    parameters.append(parameter)
                operation["parameters"] = parameters
                if "requestBody" in operation:
                    for media_type, content in operation["requestBody"].get("content", {}).items():
                        if media_type == "multipart/form-data":
                            content["description"] = "Выберите файл MP4, JPEG или PNG. Для видео streamer_id обязателен."
                            content.setdefault("examples", {
                                "Загрузка видео": {"value": {"file": "IMG_4316.mp4", "title": "Проверка жестов", "streamer_id": "11111111-1111-4111-8111-111111111111", "profile_id": "22222222-2222-4222-8222-222222222222", "recorded_at": "2026-12-01T10:00:00Z"}},
                                "Загрузка изображения": {"value": {"file": "frame.png", "title": "Кадр", "streamer_id": "", "profile_id": ""}},
                            })
                            body_schema = content.get("schema", {})
                            if body_schema.get("$ref", "").endswith("Body_upload_asset_api_v1_assets_post"):
                                body_properties = components["schemas"].get("Body_upload_asset_api_v1_assets_post", {}).get("properties", {})
                                body_properties.setdefault("file", {})["description"] = "Файл MP4, JPEG или PNG."
                                for field, description in {
                                    "title": "Понятное название материала.",
                                    "streamer_id": "UUID стримера; обязателен для видео.",
                                    "profile_id": "Необязательный UUID профиля анализа.",
                                    "source_url": "Справочная ссылка источника; сервер не скачивает её.",
                                    "recorded_at": "Дата записи в ISO 8601 UTC.",
                                }.items():
                                    if field in body_properties:
                                        body_properties[field]["description"] = description
                        else:
                            schema_ref = content.get("schema", {}).get("$ref", "")
                            schema_name = schema_ref.rsplit("/", 1)[-1]
                            content.setdefault("examples", {"Пример запроса": {"value": schema_examples.get(schema_name, {"см. схему тела запроса": "заполните обязательные поля"})}})
                if path.startswith("/api/v1/") and not is_public_path(path):
                    operation["security"] = [{"BearerAuth": []}]
                    operation.setdefault("responses", {})["401"] = _error_response("Требуется действительный Bearer-токен.", "HTTP_401")
                    if path.startswith("/api/v1/admin/"):
                        operation.setdefault("responses", {})["403"] = _error_response("Недостаточно прав администратора.", "HTTP_403")
                elif path.startswith("/api/v1/"):
                    # Explicitly show that these endpoints do not use the
                    # global Authorize button.
                    operation["security"] = []
                if path.startswith("/api/v1/"):
                    operation.setdefault("responses", {})["400"] = _error_response("Некорректный запрос.", "HTTP_400")
                    operation.setdefault("responses", {})["500"] = _error_response("Внутренняя ошибка сервиса.", "INTERNAL_ERROR")
                    operation.setdefault("responses", {})["429"] = _error_response("Превышен лимит частоты запросов или очередь заданий заполнена.", "RATE_LIMITED")
                if path == "/api/v1/auth/token":
                    operation.setdefault("responses", {})["401"] = _error_response("Неверное имя пользователя или пароль.", "HTTP_401")
                    operation.setdefault("responses", {})["403"] = _error_response("Доступ пользователя отключён администратором.", "HTTP_403")
                if path == "/api/v1/assets" and method == "post":
                    operation.setdefault("responses", {})["413"] = _error_response("Файл превышает допустимый размер.", "FILE_TOO_LARGE")
                    operation.setdefault("responses", {})["415"] = _error_response("Поддерживаются MP4, JPEG и PNG.", "UNSUPPORTED_MEDIA")
                    operation.setdefault("responses", {})["507"] = _error_response("Недостаточно свободного места для загрузки файла.", "DISK_SPACE_LOW")
                if path == "/api/v1/assets/{asset_id}/content":
                    invalid_range = _error_response("Неверный или неподдерживаемый диапазон bytes.", "INVALID_RANGE")
                    invalid_range["headers"] = {"Content-Range": {"description": "Допустимый размер файла.", "schema": {"type": "string"}, "example": "bytes */123456"}}
                    operation.setdefault("responses", {})["416"] = invalid_range
                if path == "/api/v1/ready":
                    operation.setdefault("responses", {})["503"] = {
                        "description": "Один или несколько компонентов ещё не готовы.",
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Ready"}, "examples": {"Сервис не готов": {"value": {"status": "not_ready", "checks": {"database": "ok", "worker": "starting"}}}}}},
                    }
                if "{" in path:
                    operation.setdefault("responses", {})["404"] = _error_response("Запрошенный ресурс не найден.", "HTTP_404")
                if (method, path) in conflict_paths:
                    conflict_code = "CONFLICT"
                    if (method, path) in {
                        ("patch", "/api/v1/streamers/{streamer_id}"),
                        ("patch", "/api/v1/profiles/{profile_id}"),
                        ("patch", "/api/v1/knowledge/{item_id}"),
                        ("post", "/api/v1/feedback"),
                    }:
                        conflict_code = "REVISION_CONFLICT"
                    elif (method, path) in {
                        ("post", "/api/v1/assets"),
                        ("post", "/api/v1/analyses"),
                        ("post", "/api/v1/questions"),
                    }:
                        conflict_code = "IDEMPOTENCY_CONFLICT"
                    operation.setdefault("responses", {})["409"] = _error_response("Конфликт версии, состояния или повторяемого запроса.", conflict_code)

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
                        validation_code = "EMPTY_SCOPE" if path == "/api/v1/questions" else "VALIDATION_ERROR"
                        validation_message = "В выбранной области нет доступных завершённых материалов." if validation_code == "EMPTY_SCOPE" else "Проверьте параметры запроса."
                        response["content"] = {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}, "examples": {"Ошибка проверки": {"value": {"error": {"code": validation_code, "message": validation_message, "details": [], "request_id": "uuid"}, "detail": validation_message}}}}}
                    elif status in {"401", "403", "404", "409", "413", "415", "507"}:
                        response.setdefault("description", "Запрос не выполнен.")
                    elif status == "429":
                        response["description"] = "Превышен лимит очереди или частоты запросов. Повторите запрос позже."
                        response["content"] = {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}, "examples": {"Ограничение запроса": {"value": {"error": {"code": "RATE_LIMITED", "message": "Очередь заданий заполнена или превышен лимит запросов.", "details": {}, "request_id": "uuid"}, "detail": "Очередь заданий заполнена или превышен лимит запросов."}}}}}
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi
