"""The names that ``backend=`` accepts."""

from .backend_policy import TABLE_BACKENDS, validate_table_backend

__all__ = ["TABLE_BACKENDS", "validate_table_backend"]
