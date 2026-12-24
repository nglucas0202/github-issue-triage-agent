from contextvars import ContextVar


execution_id_context = ContextVar(
    "execution_id",
    default="-",
)