import logging
import datetime
from dataclasses import dataclass
from enum import Enum
from collections import deque
from pathlib import Path


class Severity(Enum):
    DEBUG = logging.DEBUG
    INFO = logging.INFO
    WARNING = logging.WARNING
    ERROR = logging.ERROR
    CRITICAL = logging.CRITICAL


@dataclass
class LogData:
    message: str
    severity: Severity
    logged_by: "Log"
    time: datetime.datetime


class Log:

    LOG_FILENAME = "SM_LOG.log"


    def new(self, message: str, severity: Severity = Severity.DEBUG, *args, **kwargs) -> None:

        new_log = LogData(message, severity, self, datetime.datetime.now())

        self._history.append(new_log)

        match severity:
            case Severity.DEBUG:
                self._logger.debug(message, *args, **kwargs)
            case Severity.INFO:
                self._logger.info(message, *args, **kwargs)
            case Severity.WARNING:
                self._logger.warning(message, *args, **kwargs)
            case Severity.ERROR:
                self._logger.error(message, *args, **kwargs)
            case Severity.CRITICAL:
                self._logger.critical(message, *args, **kwargs)


    def __init__(self, name: str, max_severity: Severity = Severity.DEBUG, write_to_file: bool = False, max_history: int = 1000, file_directory: str | Path = "") -> None:

        if max_history < 1:
            raise ValueError("Log: Max history must be greater than or equal to 1.")

        self._name: str = name
        self._write_to_file = write_to_file

        self._directory = Path(file_directory)
        self._directory.mkdir(parents=True, exist_ok=True)
        self._file_path = self._directory / self.LOG_FILENAME

        self._history: deque[LogData] = deque(maxlen=max_history)

        self._logger = logging.getLogger(name)
        self._logger.setLevel(max_severity.value)

        #if this is a reused name for the log, it will remove any duped handlers
        self._logger.handlers.clear()

        self._console_handler = logging.StreamHandler()
        self._console_handler.setLevel(max_severity.value)
        self._logger.addHandler(self._console_handler)

        self._file_handler: logging.FileHandler | None = None
        if write_to_file:
            path = Path(self.file_path)
            #creates needed parent directories for the log file
            path.parent.mkdir(parents=True, exist_ok=True)
            #setting up file handler
            self._file_handler = logging.FileHandler(path)
            self._file_handler.setLevel(max_severity.value)
            self._logger.addHandler(self._file_handler)

        #setting up log format
        self._format = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )

        self._console_handler.setFormatter(self._format)
        if self._file_handler:
            self._file_handler.setFormatter(self._format)


    @property
    def history(self) -> deque[LogData]:
        return self._history


    @property
    def file_path(self) -> str:
        return str(Path.cwd() / self._file_path)
            

