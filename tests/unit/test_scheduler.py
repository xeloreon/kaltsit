"""One-shot schedules: store, tools, worker firing and missed jobs."""

from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from kaltsit.brain.knowledge import FactStore
from kaltsit.brain.toolbox import Toolbox
from kaltsit.brain.topics import TopicStore
from kaltsit.scheduler import (
    Job,
    Scheduler,
    ScheduleStore,
    Target,
    Worker,
    parse_when,
    use_target,
)
from kaltsit.utils.errors import KaltsitError

NOW = datetime.now(UTC).replace(microsecond=0) + timedelta(days=1)


class Case(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.store = ScheduleStore(self.dir / "schedules.json")
        self.scheduler = Scheduler(self.store)


class TestStore(Case):
    def test_add_list_remove(self):
        job = self.store.add(NOW + timedelta(minutes=5), "ping", Target("console"))
        self.assertEqual([j.id for j in self.store.all()], [job.id])
        self.assertEqual(job.what, "ping")
        self.assertIsNone(self.store.remove("nope"))
        self.assertEqual(self.store.remove(job.id), job)
        self.assertEqual(self.store.all(), [])

    def test_persisted_shape_round_trips(self):
        job = self.store.add(NOW + timedelta(minutes=5), "ping", Target("discord", 42, 7))
        [again] = self.store.all()
        self.assertEqual(again, job)
        self.assertIn('"channel_id": 42', self.store.path.read_text())

    def test_a_broken_file_logs_and_reads_empty(self):
        self.store.path.write_text("{not json")
        with self.assertLogs("kaltsit.scheduler", level="ERROR"):
            self.assertEqual(self.store.all(), [])

    def test_ids_are_unique(self):
        ids = {
            self.store.add(NOW + timedelta(minutes=i + 1), "x", Target("console")).id
            for i in range(5)
        }
        self.assertEqual(len(ids), 5)


class TestTools(Case):
    def test_schedule_needs_a_target(self):
        with self.assertRaises(KaltsitError):
            self.scheduler.schedule((NOW + timedelta(minutes=5)).isoformat(), "hi")

    def test_schedule_writes_a_job_for_the_current_target(self):
        when = (NOW + timedelta(minutes=5)).isoformat()
        with use_target(Target("console")):
            message = self.scheduler.schedule(when, "remind me")
        [job] = self.store.all()
        self.assertIn(job.id, message)
        self.assertEqual(job.target, Target("console"))
        self.assertIn("remind me", self.scheduler.list())
        self.assertEqual(self.scheduler.cancel(job.id), f"cancelled {job.id}: remind me")
        self.assertEqual(self.scheduler.list(), "no schedules")

    def test_bad_times_and_blank_prompts_are_refused(self):
        with use_target(Target("console")):
            with self.assertRaises(KaltsitError):
                self.scheduler.schedule("tomorrow at nine", "x")
            with self.assertRaises(KaltsitError):
                self.scheduler.schedule("2026-12-31T18:00:00", "x")
            past = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
            with self.assertRaises(KaltsitError):
                self.scheduler.schedule(past, "x")
            soon = (datetime.now(UTC) + timedelta(minutes=5)).isoformat()
            with self.assertRaises(KaltsitError):
                self.scheduler.schedule(soon, "  ")

    def test_cancel_unknown_id(self):
        with self.assertRaises(KaltsitError):
            self.scheduler.cancel("nope")

    def test_parse_when_keeps_the_offset(self):
        self.assertEqual(
            parse_when("2026-12-31T18:00:00+07:00").isoformat(), "2026-12-31T18:00:00+07:00"
        )


class TestToolbox(unittest.TestCase):
    def box(self, schedules=None) -> Toolbox:
        db = Path(tempfile.mkdtemp()) / "memory.db"
        return Toolbox(TopicStore(db), FactStore(db), schedules=schedules)

    def test_schedule_tools_appear_only_with_a_scheduler(self):
        self.assertNotIn("schedule", [s["function"]["name"] for s in self.box().schemas()])
        store = ScheduleStore(Path(tempfile.mkdtemp()) / "s.json")
        box = self.box(schedules=Scheduler(store))
        names = [s["function"]["name"] for s in box.schemas()]
        self.assertEqual(
            [name for name in names if "schedule" in name],
            ["schedule", "list_schedules", "cancel_schedule"],
        )
        self.assertEqual(box.call("list_schedules", "{}"), "no schedules")


class TestWorker(Case):
    def worker(self, kind="console", running=lambda kind: False, started=NOW, deliver=None):
        self.delivered: list[Job] = []
        return Worker(
            kind,
            deliver or self.delivered.append,
            store=self.store,
            running=running,
            started_at=started,
        )

    def test_future_jobs_wait(self):
        self.store.add(NOW + timedelta(minutes=5), "later", Target("console"))
        self.worker().tick(NOW)
        self.assertEqual(len(self.store.all()), 1)
        self.assertEqual(self.delivered, [])

    def test_due_job_for_this_front_end_fires_and_is_removed(self):
        job = self.store.add(NOW + timedelta(minutes=1), "ring", Target("console"))
        self.worker().tick(NOW + timedelta(minutes=2))
        self.assertEqual([j.id for j in self.delivered], [job.id])
        self.assertEqual(self.store.all(), [])

    def test_due_job_from_before_this_worker_started_is_missed(self):
        self.store.add(NOW, "old", Target("console"))
        with self.assertLogs("kaltsit.scheduler", level="ERROR") as logs:
            self.worker(started=NOW + timedelta(minutes=5)).tick(NOW + timedelta(minutes=5))
        self.assertEqual(self.delivered, [])
        self.assertEqual(self.store.all(), [])
        self.assertIn("missed", "\n".join(logs.output))

    def test_other_kind_job_fires_only_when_that_front_end_is_running(self):
        self.store.add(NOW + timedelta(minutes=1), "dc", Target("discord", 1, 2))
        self.worker("console", running=lambda kind: False).tick(NOW + timedelta(minutes=2))
        self.assertEqual(self.delivered, [])
        self.assertEqual(self.store.all(), [])

        self.store.add(NOW + timedelta(minutes=3), "dc", Target("discord", 1, 2))
        self.worker("console", running=lambda kind: True).tick(NOW + timedelta(minutes=4))
        self.assertEqual(self.delivered, [])
        self.assertEqual(len(self.store.all()), 1)

    def test_discord_worker_fires_its_own_kind(self):
        job = self.store.add(NOW + timedelta(minutes=1), "dc", Target("discord", 1, 2))
        self.worker("discord").tick(NOW + timedelta(minutes=2))
        self.assertEqual([j.id for j in self.delivered], [job.id])
        self.assertEqual(self.store.all(), [])

    def test_failed_delivery_is_logged_and_the_job_is_gone(self):
        self.store.add(NOW + timedelta(minutes=1), "boom", Target("console"))

        def explode(job):
            raise RuntimeError("no channel")

        with self.assertLogs("kaltsit.scheduler", level="ERROR"):
            self.worker(deliver=explode).tick(NOW + timedelta(minutes=2))
        self.assertEqual(self.store.all(), [])


if __name__ == "__main__":
    unittest.main()
