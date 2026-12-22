"""Durable, per-context checkpoints for the benchmark's graph-enabled Mem0."""

import fcntl
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from neo4j import GraphDatabase

from mem0.memory.main import Memory


logger = logging.getLogger(__name__)


def _fingerprint(agent_config, dataset_config, chunks):
    settings = {key: value for key, value in agent_config.items() if key != "output_dir"}
    digest = hashlib.sha256(json.dumps([settings, dataset_config], sort_keys=True).encode())
    for chunk in chunks:
        encoded = chunk.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _atomic_json(path, data):
    staging = path.with_suffix(".tmp")
    with staging.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.flush()
        os.fsync(file.fileno())
    os.replace(staging, path)
    _sync_directory(path.parent)


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _backup_sqlite(source, destination):
    if not source.is_file():
        raise FileNotFoundError(source)
    with closing(sqlite3.connect(source)) as src, closing(sqlite3.connect(destination)) as dst:
        src.backup(dst)


def _snapshot_local_memory(working_path, destination):
    """Copy committed Qdrant data and SQLite history while the vector worker is idle."""
    qdrant = working_path / "qdrant"
    destination.mkdir(parents=True, exist_ok=False)
    for source in qdrant.rglob("*"):
        target = destination / "qdrant" / source.relative_to(qdrant)
        if source.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif source.name != ".lock" and not source.name.endswith(("-wal", "-shm", "-journal")):
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.suffix == ".sqlite":
                _backup_sqlite(source, target)
            else:
                shutil.copyfile(source, target)
    _backup_sqlite(working_path / "history.db", destination / "history.db")
    for file in destination.rglob("*"):
        if file.is_file():
            with file.open("rb") as handle:
                os.fsync(handle.fileno())
    for directory in sorted((p for p in destination.rglob("*") if p.is_dir()), reverse=True):
        _sync_directory(directory)
    _sync_directory(destination)
    _sync_directory(destination.parent)


@dataclass
class PendingChunk:
    number: int
    snapshot: str = field(default_factory=lambda: uuid4().hex)
    started: float = field(default_factory=time.monotonic)
    vector_ready: threading.Event = field(default_factory=threading.Event)
    vector_error: BaseException | None = None
    elapsed: float = 0.0


class Mem0Checkpoint:
    """The Neo4j commit marker selects the matching durable vector snapshot."""

    def __init__(self, path, agent_config, dataset_config, chunks):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.snapshots = self.path / "snapshots"
        self.snapshots.mkdir(exist_ok=True)
        self.manifest_path = self.path / "checkpoint.json"
        self.total_chunks = len(chunks)
        self._lock = (self.path / "run.lock").open("a")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise RuntimeError(f"This experiment is already running: {self.path}") from None

        try:
            fingerprint = _fingerprint(agent_config, dataset_config, chunks)
            if self.manifest_path.exists():
                self.manifest = json.loads(self.manifest_path.read_text())
                if self.manifest.get("fingerprint") != fingerprint:
                    raise ValueError(f"Checkpoint configuration or context has changed: {self.path}")
            else:
                self.manifest = {
                    "fingerprint": fingerprint,
                    "namespace": f"mem0g-{uuid4().hex}",
                    "completed_chunks": 0,
                    "total_chunks": self.total_chunks,
                    "memory_seconds": 0.0,
                }
                _atomic_json(self.manifest_path, self.manifest)

            self.namespace = self.manifest["namespace"]
            self._read_graph_marker()
        except BaseException:
            self.close()
            raise

    def _read_graph_marker(self):
        uri = os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687")
        auth = (os.environ.get("NEO4J_USERNAME", "neo4j"), os.environ["NEO4J_PASSWORD"])
        with GraphDatabase.driver(uri, auth=auth) as driver:
            records, _, _ = driver.execute_query(
                "MATCH (c:Mem0ExperimentCheckpoint {run_id: $run_id}) "
                "RETURN c.completed_chunks AS completed, c.snapshot AS snapshot, "
                "c.memory_seconds AS memory_seconds",
                run_id=self.namespace,
                database_=os.environ.get("NEO4J_DATABASE", "neo4j"),
            )
        if len(records) > 1:
            raise RuntimeError("Multiple Neo4j checkpoint markers found")
        record = records[0] if records else None
        self.completed_chunks = record["completed"] if record else 0
        self.snapshot = record["snapshot"] if record else None
        self.memory_seconds = record["memory_seconds"] if record else 0.0
        if not self.manifest["completed_chunks"] <= self.completed_chunks <= self.total_chunks:
            raise RuntimeError(f"Neo4j checkpoint is missing or inconsistent: {self.path}")
        if self.completed_chunks:
            snapshot = self.snapshots / self.snapshot if self.snapshot else None
            if snapshot is None or not (snapshot / "qdrant" / "meta.json").is_file() or not (snapshot / "history.db").is_file():
                raise RuntimeError(f"Vector snapshot for Neo4j checkpoint is missing: {self.path}")
        self._publish_progress()

    def restore_local_memory(self, working_path):
        if self.completed_chunks:
            snapshot = self.snapshots / self.snapshot
            shutil.copytree(snapshot / "qdrant", working_path / "qdrant")
            shutil.copyfile(snapshot / "history.db", working_path / "history.db")

    def stage_vector_memory(self, working_path, pending):
        _snapshot_local_memory(working_path, self.snapshots / pending.snapshot)

    def record_graph_commit(self, transaction, pending):
        pending.elapsed = self.memory_seconds + time.monotonic() - pending.started
        record = transaction.run(
            "MERGE (c:Mem0ExperimentCheckpoint {run_id: $run_id}) "
            "ON CREATE SET c.completed_chunks = 0 "
            "WITH c WHERE c.completed_chunks = $previous "
            "SET c.completed_chunks = $completed, c.snapshot = $snapshot, "
            "c.memory_seconds = $memory_seconds RETURN c.completed_chunks AS completed",
            run_id=self.namespace,
            previous=pending.number - 1,
            completed=pending.number,
            snapshot=pending.snapshot,
            memory_seconds=pending.elapsed,
        ).single()
        if record is None:
            raise RuntimeError("Neo4j checkpoint advanced unexpectedly; rolling back this chunk")

    def confirm(self, pending):
        self.completed_chunks = pending.number
        self.snapshot = pending.snapshot
        self.memory_seconds = pending.elapsed
        self._publish_progress()
        logger.info("Saved Mem0g checkpoint: %d/%d chunks", self.completed_chunks, self.total_chunks)

    def _publish_progress(self):
        self.manifest.update(
            completed_chunks=self.completed_chunks,
            snapshot=self.snapshot,
            memory_seconds=self.memory_seconds,
        )
        _atomic_json(self.manifest_path, self.manifest)
        for path in self.snapshots.iterdir():
            if path.name != self.snapshot and path.is_dir() and not path.is_symlink():
                # Only UUID-named snapshot directories are managed here.
                if len(path.name) == 32 and all(c in "0123456789abcdef" for c in path.name):
                    shutil.rmtree(path)

    def close(self):
        if not self._lock.closed:
            self._lock.close()


class _TransactionGraph:
    def __init__(self, transaction):
        self.transaction = transaction

    def query(self, query, params=None):
        return self.transaction.run(query, params or {}).data()


class CheckpointedMemory(Memory):
    """Use Mem0's normal parallel ingestion, committing the graph only after the vector snapshot."""

    def attach_checkpoint(self, checkpoint, working_path):
        self.checkpoint = checkpoint
        self.working_path = Path(working_path)
        self.pending = None

    def add_checkpointed(self, messages, user_id, chunk_index):
        if chunk_index != self.checkpoint.completed_chunks:
            raise ValueError("Chunk index does not match the saved memory checkpoint")
        pending = PendingChunk(number=chunk_index + 1)
        self.pending = pending
        try:
            result = super().add(messages, user_id=user_id)
            self.checkpoint.confirm(pending)
            return result
        finally:
            self.pending = None

    def _add_to_vector_store(self, messages, metadata, filters, infer):
        pending = self.pending
        if pending is None:
            return super()._add_to_vector_store(messages, metadata, filters, infer)
        try:
            result = super()._add_to_vector_store(messages, metadata, filters, infer)
            self.checkpoint.stage_vector_memory(self.working_path, pending)
            return result
        except BaseException as exc:
            pending.vector_error = exc
            raise
        finally:
            pending.vector_ready.set()

    def _add_to_graph(self, messages, filters):
        pending = self.pending
        if pending is None:
            return super()._add_to_graph(messages, filters)
        graph = self.graph.graph
        with graph._driver.session(database=graph._database) as session:
            with session.begin_transaction() as transaction:
                self.graph.graph = _TransactionGraph(transaction)
                try:
                    result = super()._add_to_graph(messages, filters)
                    pending.vector_ready.wait()
                    if pending.vector_error is not None:
                        raise RuntimeError("Vector memory failed; rolling back graph changes") from pending.vector_error
                    self.checkpoint.record_graph_commit(transaction, pending)
                    transaction.commit()
                    return result
                finally:
                    self.graph.graph = graph
