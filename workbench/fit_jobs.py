"""Cooperative controls shared by live block jobs and the legacy interactive fit API.

The token owns only cancellation/pause state, never scientific arrays or previews.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Condition, Lock
from time import monotonic
from uuid import uuid4


class FitCancelled(Exception):
    pass


_current = ContextVar('interactive_fit_job', default=None)


def fit_checkpoint():
    job = _current.get()
    if job is not None:
        job.checkpoint()


class FitJob:
    def __init__(self):
        self.changed = Condition()
        self.cancelled = False
        self.sequence = 0
        self.pause_until = 0.

    def control(self, action, sequence):
        with self.changed:
            if sequence > self.sequence:
                self.sequence = sequence
                self.cancelled |= action == 'cancel'
                # A closed tab / lost pointerup must not strand a worker forever.
                self.pause_until = monotonic() + 15 if action == 'pause' else 0.
                self.changed.notify_all()

    def checkpoint(self):
        with self.changed:
            while not self.cancelled and (delay := self.pause_until - monotonic()) > 0:
                self.changed.wait(delay)
            if self.cancelled:
                raise FitCancelled()

    @contextmanager
    def computing(self):
        token = _current.set(self)
        try:
            self.checkpoint()
            yield
        finally:
            _current.reset(token)


class FitJobs:
    """Reserve before execution so a pause/cancel arriving before work starts is honored."""
    def __init__(self):
        self.lock = Lock()
        self.entries = {}

    def reserve(self, node_id):
        with self.lock:
            now = monotonic()
            for key, (_, expiry) in list(self.entries.items()):
                if expiry is not None and expiry < now:
                    del self.entries[key]
            key = (node_id, uuid4().hex)
            self.entries[key] = FitJob(), now + 120
            return key[1]

    def control(self, node_id, token, action, sequence):
        with self.lock:
            entry = self.entries.get((node_id, token))
        if entry:
            entry[0].control(action, sequence)

    @contextmanager
    def claim(self, node_id, token):
        key = (node_id, token)
        with self.lock:
            job, expiry = self.entries[key]
            if expiry is None or expiry < monotonic():
                raise ValueError('拟合任务已开始或已过期，请重试')
            self.entries[key] = job, None
        try:
            with job.computing():
                yield job
        finally:
            with self.lock:
                del self.entries[key]
