from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from typing import Any

from config.config import Config


class ObservabilityManager:
    """Structured logging plus optional LangSmith environment setup."""

    def __init__(self):
        self.logger = logging.getLogger("advanced_rag")
        if not self.logger.handlers:
            self.logger.setLevel(logging.INFO)
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            self.logger.addHandler(handler)
        self.log_path = Config.OBSERVABILITY_LOG_PATH
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        self.configure_langsmith()

    def configure_langsmith(self) -> None:
        if Config.ENABLE_LANGSMITH_TRACING:
            os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
            os.environ.setdefault("LANGCHAIN_PROJECT", Config.LANGSMITH_PROJECT)

    def log_interaction(self, payload: dict[str, Any]) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **self._json_safe(payload),
        }
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.logger.info(
            "question=%s confidence=%s latency_ms=%s",
            record.get("question"),
            record.get("confidence"),
            record.get("latency_ms"),
        )

    def _json_safe(self, value: Any) -> Any:
        if is_dataclass(value):
            return asdict(value)
        if isinstance(value, dict):
            return {str(key): self._json_safe(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._json_safe(item) for item in value]
        if hasattr(value, "page_content"):
            return {"page_content": value.page_content, "metadata": getattr(value, "metadata", {})}
        return value


RAGObservability = ObservabilityManager
