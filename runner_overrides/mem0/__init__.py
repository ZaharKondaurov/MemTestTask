import importlib.metadata

try:
    __version__ = importlib.metadata.version("mem0ai")
except importlib.metadata.PackageNotFoundError:
    __version__ = "vendored-5380260"

from mem0.client.main import AsyncMemoryClient, MemoryClient  # noqa
from mem0.memory.main import Memory  # noqa
