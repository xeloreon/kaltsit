"""One-shot schedules: tools for her, a job store and the worker loop.

A schedule is a prompt (``what``) that runs once at ``when`` (a timezone-aware
datetime) through the same agent turn and goes to the front end that created it:
a Discord channel or the terminal console. Jobs live in
``~/.local/state/kaltsit/schedules.json`` behind a file lock so console and
gateway processes can share them.

The worker runs inside a front end (``Worker("discord", deliver)`` or
``Worker("console", deliver)``) and is generic: a job whose target front end is
not running when it comes due is logged as an error (missed) and removed, never
fired late.
"""

from __future__ import annotations

import contextlib
import contextvars
import fcntl
import json
import logging
import secrets
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kaltsit import config
from kaltsit.utils.errors import KaltsitError

log = logging.getLogger(__name__)

#: Seconds between worker checks.
TICK = 15.0


@dataclass(frozen=True)
class Target:
    """Where a scheduled reply goes: a Discord channel or the console."""

    kind: str
    channel_id: int = 0
    author_id: int = 0


@dataclass(frozen=True)
class Job:
    id: str
    when: datetime
    what: str
    target: Target

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "when": self.when.isoformat(),
            "what": self.what,
            "target": {
                "kind": self.target.kind,
                "channel_id": self.target.channel_id,
                "author_id": self.target.author_id,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Job:
        when = datetime.fromisoformat(str(data["when"]))
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        target_data = data.get("target") or {}
        target = Target(
            kind=str(target_data["kind"]),
            channel_id=int(target_data.get("channel_id", 0)),
            author_id=int(target_data.get("author_id", 0)),
        )
        return cls(id=str(data["id"]), when=when, what=str(data["what"]), target=target)


_current_target: contextvars.ContextVar[Target | None] = contextvars.ContextVar(
    "schedule_target", default=None
)


@contextlib.contextmanager
def use_target(target: Target | None) -> Iterator[None]:
    """Mark the front-end target for ``schedule`` calls in this turn."""
    token = _current_target.set(target)
    try:
        yield
    finally:
        _current_target.reset(token)


def store_path() -> Path:
    return config.STATE_HOME / "schedules.json"


class ScheduleStore:
    """The jobs file; every operation locks ``schedules.lock`` across processes."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or store_path()

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(self.path.parent / "schedules.lock", "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def load(self) -> list[Job]:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        except OSError as exc:
            log.error("cannot read %s: %s", self.path, exc)
            return []
        try:
            data = json.loads(raw)
        except ValueError as exc:
            log.error("%s is not valid JSON: %s", self.path, exc)
            return []
        jobs: list[Job] = []
        if isinstance(data, list):
            for item in data:
                try:
                    jobs.append(Job.from_dict(item))
                except (KeyError, TypeError, ValueError) as exc:
                    log.error("skipping a bad schedule entry: %s", exc)
        return jobs

    def save(self, jobs: list[Job]) -> None:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(
            json.dumps([job.to_dict() for job in jobs], indent=2) + "\n", encoding="utf-8"
        )
        temp.replace(self.path)

    def add(self, when: datetime, what: str, target: Target) -> Job:
        with self.locked():
            jobs = self.load()
            taken = {job.id for job in jobs}
            job_id = secrets.token_hex(3)
            while job_id in taken:
                job_id = secrets.token_hex(3)
            job = Job(id=job_id, when=when, what=what, target=target)
            jobs.append(job)
            jobs.sort(key=lambda item: item.when)
            self.save(jobs)
            return job

    def all(self) -> list[Job]:
        with self.locked():
            return self.load()

    def remove(self, id: str) -> Job | None:
        with self.locked():
            jobs = self.load()
            found = [job for job in jobs if job.id == id]
            if not found:
                return None
            self.save([job for job in jobs if job.id != id])
            return found[0]


def parse_when(raw: str) -> datetime:
    """Parse an ISO 8601 time that must carry a UTC offset."""
    try:
        when = datetime.fromisoformat(raw.strip())
    except ValueError as exc:
        raise KaltsitError(
            f"when must be ISO 8601 like 2026-12-31T18:00:00+07:00 (got {raw!r})"
        ) from exc
    if when.tzinfo is None:
        raise KaltsitError("when needs a UTC offset (like +07:00); call current_time first")
    return when


class Scheduler:
    """The schedule tools' backing object; needs a front end's target context."""

    def __init__(self, store: ScheduleStore | None = None) -> None:
        self.store = store or ScheduleStore()

    def schedule(self, when: str, what: str) -> str:
        target = _current_target.get()
        if target is None:
            raise KaltsitError("scheduling works in console chat and Discord text chat only")
        due = parse_when(when)
        text = what.strip()
        if not text:
            raise KaltsitError("what to do at that time is required")
        if due <= datetime.now(UTC):
            raise KaltsitError("that time is in the past")
        job = self.store.add(due, text, target)
        return f"scheduled {job.id} for {job.when.isoformat()}: {job.what}"

    def list(self) -> str:
        jobs = self.store.all()
        if not jobs:
            return "no schedules"
        return "\n".join(
            f"{job.id}  {job.when.isoformat()}  [{job.target.kind}]  {job.what}" for job in jobs
        )

    def cancel(self, id: str) -> str:
        job = self.store.remove(id.strip())
        if job is None:
            raise KaltsitError(f"no schedule with id {id!r}")
        return f"cancelled {job.id}: {job.what}"


def target_running(kind: str) -> bool:
    """Whether a front end of this kind is up (any console, or the named gateway)."""
    if kind == "console":
        from kaltsit import processes

        return bool(processes.open_consoles())
    from kaltsit import gateways

    return gateways.running(kind) is not None


class Worker:
    """One front end's scheduler loop: claims and delivers jobs targeting ``kind``."""

    def __init__(
        self,
        kind: str,
        deliver: Callable[[Job], None],
        *,
        store: ScheduleStore | None = None,
        tick: float = TICK,
        running: Callable[[str], bool] = target_running,
        started_at: datetime | None = None,
    ) -> None:
        self.kind = kind
        self.deliver = deliver
        self.store = store or ScheduleStore()
        self.tick_seconds = tick
        self.running = running
        self.started_at = started_at or datetime.now(UTC)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def tick(self, now: datetime | None = None) -> None:
        now = now or datetime.now(UTC)
        fire: list[Job] = []
        missed: list[Job] = []
        with self.store.locked():
            jobs = self.store.load()
            keep: list[Job] = []
            for job in jobs:
                if job.when > now:
                    keep.append(job)
                    continue
                if job.target.kind == self.kind:
                    if job.when < self.started_at:
                        missed.append(job)
                    else:
                        fire.append(job)
                elif self.running(job.target.kind):
                    keep.append(job)
                else:
                    missed.append(job)
            if len(keep) != len(jobs):
                self.store.save(keep)
        for job in missed:
            log.error(
                "schedule %s missed: %s was not running when it was due (%s): %s",
                job.id,
                job.target.kind,
                job.when.isoformat(),
                job.what,
            )
        for job in fire:
            log.info("schedule %s firing (%s): %s", job.id, job.target.kind, job.what)
            try:
                self.deliver(job)
            except Exception as exc:
                log.error("schedule %s delivery failed: %s", job.id, exc)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._loop, name=f"scheduler-{self.kind}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
        self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:
                log.exception("scheduler tick failed")
            self._stop.wait(self.tick_seconds)
