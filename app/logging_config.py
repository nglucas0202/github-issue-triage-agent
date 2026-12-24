import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from app.logging_context import execution_id_context

class ExecutionIdFilter(logging.Filter):
    def filter(self, record):
        record.execution_id = execution_id_context.get()
        return True
    
def setup_logging():
    log_directory = Path("logs")
    log_directory.mkdir(exist_ok=True)

    console_handler = logging.StreamHandler()
    console_handler.addFilter(ExecutionIdFilter())

    file_handler = RotatingFileHandler(
        log_directory / "agent.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.addFilter(ExecutionIdFilter())

    # TODO: Review log output for sensitive information and implement appropriate redaction if necessary.
    
    logging.basicConfig(
        level=logging.DEBUG,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(execution_id)s | %(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            console_handler,
            file_handler,
        ],
    )

    # Suppress routine third-party library logs.
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpcore2").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)