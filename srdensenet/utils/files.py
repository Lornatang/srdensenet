# Copyright Larry. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from srdensenet.config import PRETRAINED_DIR

MODEL_NAME = "srdensenet-x4"
RELEASE_URL = "https://github.com/Lornatang/srdensenet/releases/download/v1.0.0"
SHA256, FILENAME = files("srdensenet").joinpath("SHA256SUMS").read_text(encoding="utf-8").split()
WEIGHTS = PRETRAINED_DIR / FILENAME


@contextmanager
def stage_output_file(path: Path) -> Iterator[Path]:
    """Replace a destination only after its temporary sibling is closed successfully.

    Args:
        path (Path): Destination path for the completed file.

    Yields:
        Path: Sibling temporary file, published atomically when the context exits successfully.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_weights(payload: bytes) -> None:
    """Authenticate the exact bytes before loading the released checkpoint.

    Args:
        payload (bytes): Exact bytes to verify before deserialization.

    Raises:
        ValueError: If the payload does not match the pinned SHA-256 digest.
    """
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError(f"SHA-256 mismatch for {WEIGHTS.name}")


def download_weights(model: str) -> Path:
    """Cache and verify the released SRDenseNet inference model.

    Args:
        model (str): Model name accepted by the download command.

    Returns:
        Path: Path to the verified local model file.

    Raises:
        ValueError: If the name is unknown or a checksum fails.
    """
    if model != MODEL_NAME:
        raise ValueError(f"Unknown model: {model}")
    if WEIGHTS.is_file():
        verify_weights(WEIGHTS.read_bytes())
        return WEIGHTS
    with urlopen(f"{RELEASE_URL}/{WEIGHTS.name}", timeout=90) as response:
        payload = response.read()
    verify_weights(payload)
    with stage_output_file(WEIGHTS) as temporary:
        temporary.write_bytes(payload)
    return WEIGHTS
