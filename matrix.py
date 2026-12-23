import asyncio
import json
from pathlib import Path
import numpy
from numpy.typing import NDArray
import safetensors, safetensors.numpy

from .log import Log, Severity


class Matrix:

    VOCABULARY_FILENAME = "SM_VOCABULARY.json"
    WEIGHTS_FILENAME = "SM_WEIGHTS.safetensors"

    #write-in for empty safetensors file
    EMPTY_WEIGHTS = (2).to_bytes(8, "little") + b"{}"

    #default structure for vocabulary json
    EMPTY_VOCABULARY = json.dumps(
        {"name": "Slankmachine Vocabulary", "tokens": {}},
        indent=4
    )


    def set_token_weights(self, token: str, weights: NDArray[numpy.float32]) -> None:

        if weights.shape != (self._dimensions,) or weights.dtype != numpy.float32:
            raise ValueError(
                f"Provided weights must have shape ({self._dimensions},) and dtype float32."
            )

        row = self._vocabulary_tokens.get(token)

        if row is None:
            self._log.new(
                f"Token '{token}' was requested for weight update but does not exist in the vocabulary.",
                Severity.WARNING,
            )
            return

        self._weights[row] = weights


    async def make_weights_current(self) -> None:

        #using a temp file allows you to prevent any I/O failure while overwriting
        temporary_filepath = self._weights_filepath.with_name(
            f".{self._weights_filepath.name}.tmp"
        )

        #async write to the temp file
        await asyncio.to_thread(
            safetensors.numpy.save_file,
            {"weights": self._weights},
            temporary_filepath,
        )  
        #final operation to replace weights
        temporary_filepath.replace(self._weights_filepath)


    def __init__(self, directory: str) -> None:

        self._log = Log("Matrix")

        #creating necessary directories
        self._directory = Path(directory)
        self._directory.mkdir(parents=True, exist_ok=True)

        self._vocabulary_filepath = self._directory / self.VOCABULARY_FILENAME
        self._weights_filepath = self._directory / self.WEIGHTS_FILENAME

        #creating vocabulary json at the filepath if necessary
        if not self._vocabulary_filepath.exists():
            self._vocabulary_filepath.write_text(self.EMPTY_VOCABULARY, encoding="utf-8")

        #creating weights safetensors with data for new file
        if not self._weights_filepath.exists():
            self._weights_filepath.write_bytes(self.EMPTY_WEIGHTS)

        self._dimensions: int = 16

        #getting data from vocabulary json
        self._vocabulary = json.loads(self._vocabulary_filepath.read_text(encoding="utf-8"))
        self._vocabulary_tokens: dict[str, int] = self._vocabulary["tokens"]

        expected_shape = (len(self._vocabulary_tokens), self._dimensions)

        self._weights: NDArray[numpy.float32] = numpy.zeros(
            expected_shape,
            dtype=numpy.float32,
        )

        #getting current weights
        weights_file = safetensors.numpy.load_file(self._weights_filepath)
        stored_weights = weights_file.get("weights")

        #updating in-memory weights to old weights
        if stored_weights is not None:
            if stored_weights.shape != expected_shape or stored_weights.dtype != numpy.float32:
                raise ValueError(f"The current state of the shape of the weights file did not match the required shape of (len({self._vocabulary_tokens}, {self._dimensions}))")
            self._weights = stored_weights


    @property
    def vocabulary_filepath(self) -> Path:
        return self._vocabulary_filepath


    @property
    def weights_filepath(self) -> Path:
        return self._weights_filepath


    @property
    def dimensions(self) -> int:
        return self._dimensions


