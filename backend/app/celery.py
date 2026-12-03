from celery import Celery, signals
from celery.utils.log import get_multiprocessing_logger

from app.core.config import settings
from app.logger import protect_log_handlers


app = Celery(
    settings.PROJECT_NAME,
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)


@signals.after_setup_logger.connect
def protect_worker_logs(logger, **kwargs):
    protect_log_handlers(logger)
    multiprocessing_logger = get_multiprocessing_logger()
    if multiprocessing_logger is not None:
        protect_log_handlers(multiprocessing_logger)


@signals.after_setup_task_logger.connect
def protect_task_logs(logger, **kwargs):
    protect_log_handlers(logger)


app.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_routes=[
        {"app.tasks.evaluate.*": {"queue": "evaluation"}},
        {"*": {"queue": "default"}},
    ],
    broker_connection_retry_on_startup=True,
)

app.autodiscover_tasks(["app"])
