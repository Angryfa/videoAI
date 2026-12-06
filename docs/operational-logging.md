# Эксплуатационный журнал

Сервис записывает структурированный журнал в `data/logs/application.jsonl`.
Каждая строка — отдельный JSON-объект с полями `timestamp`, `level`, `logger`,
`event` и `message`; дополнительные поля описывают безопасный контекст.

Файл ротируется автоматически: по умолчанию после 10 MiB сохраняются пять
архивов. Настройки находятся в `config/app.json` (пример —
`config/app.example.json`): `log_file`, `log_level`, `log_max_bytes` и
`log_backup_count`. Каталог журналов исключён из Git.

В журнал попадают, в частности:

- `application_startup_begin`, `application_startup_complete`,
  `application_startup_failed`, `application_shutdown`;
- `worker_lease_acquired`, `worker_waiting_for_lease`, `worker_started`,
  `jobs_recovered_after_restart`, `worker_lease_lost`;
- `job_queued`, `job_claimed`, `job_progress`, `job_completed`,
  `job_cancel_requested`, `job_cancelled`, `job_retry_queued` и `job_failed`;
- запуск, завершение, отмена, тайм-аут и ошибка внешних процессов моделей/медиатулов;
- `http_error` и `request_validation_failed` с безопасными деталями и тем же
  `request_id`, который возвращён клиенту;
- отказ авторизации и неудачные попытки входа.

Пароли, Bearer-токены, ключи и заголовки авторизации маскируются до записи.
Администратор может получить последние записи через `GET /api/v1/admin/logs`
с параметрами `limit`, `level` и `event`.
