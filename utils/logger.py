from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Dict, Optional

from .io import ensure_dir


class CSVLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        ensure_dir(self.path.parent)
        self._header_written = self.path.exists() and self.path.stat().st_size > 0

    def log(self, row: Dict[str, object]) -> None:
        fields = list(row.keys())
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if not self._header_written:
                writer.writeheader()
                self._header_written = True
            writer.writerow(row)


class ExperimentLogger:
    def __init__(
        self,
        log_dir: str | Path,
        level: str = "INFO",
        use_tensorboard: bool = True,
        use_csv: bool = True,
    ):
        self.log_dir = Path(log_dir)
        ensure_dir(self.log_dir)

        self.logger = logging.getLogger(str(self.log_dir))
        self.logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        self.logger.propagate = False

        self.logger.handlers.clear()
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        self.logger.addHandler(sh)

        fh = logging.FileHandler(self.log_dir / "run.log", encoding="utf-8")
        fh.setFormatter(fmt)
        self.logger.addHandler(fh)

        self.csv_logger: Optional[CSVLogger] = CSVLogger(self.log_dir / "metrics.csv") if use_csv else None
        self.tb_writer: Optional[object] = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tb_writer = SummaryWriter(log_dir=str(self.log_dir / "tb"))
            except Exception:
                self.logger.warning("TensorBoard is unavailable; continuing without it.")

    def info(self, msg: str) -> None:
        self.logger.info(msg)

    def warning(self, msg: str) -> None:
        self.logger.warning(msg)

    def error(self, msg: str) -> None:
        self.logger.error(msg)

    def log_metrics(self, step: int, metrics: Dict[str, float], prefix: str = "") -> None:
        payload = {"step": step}
        for k, v in metrics.items():
            name = f"{prefix}{k}" if prefix else k
            payload[name] = float(v)
            if self.tb_writer is not None:
                self.tb_writer.add_scalar(name, float(v), step)

        if self.csv_logger is not None:
            self.csv_logger.log(payload)

    def close(self) -> None:
        if self.tb_writer is not None:
            self.tb_writer.close()
