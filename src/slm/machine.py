"""Checks that keep a long run from getting in the way of the machine's other users.

The machine keeps a shared lock file, one line per event, each of the form
`<state> <job> <YYYY-MM-DD> <HH:MM> [zone] [note]` with state busy, free or
waiting. A job may run heavy work only when no other job's latest busy or
free line says busy within the last two hours. A job named in `defer_to`
whose waiting line is less than 45 minutes old and not yet followed by its
own busy or free line is waiting first, and the run defers to it. An older
waiting line holds nobody until that job writes a new one. Lines are only
ever appended.

A job that the lock alone keeps from starting appends a waiting line of its
own and renews it at each try, so other jobs can see it wants the next turn.
When something other than the lock keeps it back, such as the user's input
or a game, it appends no waiting line, and if its own waiting line still
holds it appends a free line that gives the place back.

Another job's busy line whose note says `quiet timing` asks for a quiet
machine for a short turn. It holds the lock until that job frees it or for
20 minutes after the line was written, whichever comes first, not for the
two hours of an ordinary busy line. A run that is already training saves
and steps aside for it as it does for a game.

Idle time comes from the system's last input time and nothing else. On
Windows that is GetLastInputInfo. Elsewhere it is unavailable, and a run
that requires idle time refuses to start.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

LOCK_HOURS = 2
QUIET_TIMING_MINUTES = 20
WAITING_MINUTES = 45
QUIET_TIMING = "quiet timing"
_NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


@dataclass(frozen=True)
class LockLine:
    state: str
    job: str
    when: datetime
    note: str = ""


def parse_lock(text: str) -> list[LockLine]:
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 4 or parts[0] not in ("busy", "free", "waiting"):
            continue
        try:
            when = datetime.strptime(f"{parts[2]} {parts[3]}", "%Y-%m-%d %H:%M")
        except ValueError:
            continue
        out.append(LockLine(parts[0], parts[1], when, " ".join(parts[4:])))
    return out


def is_quiet_timing(line: LockLine) -> bool:
    return line.state == "busy" and QUIET_TIMING in line.note.lower()


def lock_blocker(lock: Path, me: str, defer_to: Iterable[str] = (), now: datetime | None = None) -> str | None:
    """Why this job may not start heavy work now, or None when it may."""
    if not lock.exists():
        return None
    now = now or datetime.now()
    recent = timedelta(hours=LOCK_HOURS)
    held: dict[str, LockLine] = {}
    queued: dict[str, LockLine] = {}
    for line in parse_lock(lock.read_text(encoding="utf-8", errors="replace")):
        if line.state == "waiting":
            queued[line.job] = line
        else:
            held[line.job] = line
            queued.pop(line.job, None)
    quiet = timedelta(minutes=QUIET_TIMING_MINUTES)
    for job, line in held.items():
        if job != me and line.state == "busy" and now - line.when < (quiet if is_quiet_timing(line) else recent):
            return f"{job} holds the lock since {line.when:%H:%M}"
    waiting = timedelta(minutes=WAITING_MINUTES)
    for job in defer_to:
        line = queued.get(job)
        if line and job != me and now - line.when < waiting:
            return f"{job} has been waiting since {line.when:%H:%M}"
    return None


def quiet_timing_blocker(lock: Path, me: str, now: datetime | None = None) -> str | None:
    """Why a running job must step aside for another job's quiet timing, or None.

    It counts only that job's latest busy or free line, so a free line ends
    the turn, and only for the first 20 minutes after the line was written.
    A lock file that cannot be read stops the run too, since the run cannot
    tell whether a quiet turn has begun, and the run saves before it stops.
    """
    now = now or datetime.now()
    try:
        if not lock.exists():
            return None
        text = lock.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"the lock file cannot be read ({exc.__class__.__name__})"
    held: dict[str, LockLine] = {}
    for line in parse_lock(text):
        if line.state != "waiting":
            held[line.job] = line
    for job, line in held.items():
        if job != me and is_quiet_timing(line) and now - line.when < timedelta(minutes=QUIET_TIMING_MINUTES):
            return f"{job} asked for quiet timing at {line.when:%H:%M}"
    return None


def heavy_job_blocker(lock: Path | None, me: str, defer_to: Iterable[str] = (), idle_minutes: float = 0.0,
                      block_process: Iterable[str] = ()) -> str | None:
    """Why heavy work may not start now, or None. Checks the lock, the user's last input and named processes."""
    if lock is not None:
        blocker = lock_blocker(lock, me, defer_to)
        if blocker:
            return blocker
    if idle_minutes > 0:
        if in_console_session() is not True:
            return "this process does not run in the console session, so the last input time would mislead"
        idle = idle_seconds()
        if idle is None:
            return "the last input time cannot be read here"
        if idle < idle_minutes * 60:
            return f"the machine's user was active {idle / 60:.1f} minutes ago"
    names = {p.lower() for p in block_process}
    if names:
        running = running_processes()
        if running is None:
            return "the process list cannot be read"
        found = sorted(names & running)
        if found:
            return f"{', '.join(found)} is running"
    return None


def zone_abbreviation() -> str:
    """The local time zone as letters, such as CST, also where the system names it in words."""
    name = time.tzname[time.localtime().tm_isdst]
    return "".join(w[0] for w in name.split()) if " " in name else name


def append_lock(lock: Path, state: str, me: str, note: str, now: datetime | None = None) -> None:
    if state not in ("busy", "free", "waiting"):
        raise ValueError(state)
    now = now or datetime.now()
    with open(lock, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{state} {me} {now:%Y-%m-%d %H:%M} {zone_abbreviation()} {note}\n")


def holds_waiting_line(lock: Path, me: str, now: datetime | None = None) -> bool:
    """Whether this job's latest line is a waiting line that still holds, written less than 45 minutes ago."""
    if not lock.exists():
        return False
    now = now or datetime.now()
    latest = None
    for line in parse_lock(lock.read_text(encoding="utf-8", errors="replace")):
        if line.job == me:
            latest = line
    return latest is not None and latest.state == "waiting" and now - latest.when < timedelta(minutes=WAITING_MINUTES)


def keep_place(lock: Path, me: str, held_by_lock: bool, note: str, now: datetime | None = None) -> str | None:
    """Mark this job's place on the lock after a start that did not begin, and return the state appended, or None.

    `held_by_lock` says the lock was the only thing that kept the start back.
    Then the job appends a waiting line, a new one at each try, which renews
    its place. Otherwise it appends no waiting line, and if its own waiting
    line still holds it appends a free line, since a job that cannot take its
    turn should not keep others waiting for it. `note` describes the turn the
    job waits for, or why it gives its place back.
    """
    if held_by_lock:
        append_lock(lock, "waiting", me, note, now)
        return "waiting"
    if holds_waiting_line(lock, me, now):
        append_lock(lock, "free", me, note, now)
        return "free"
    return None


def in_console_session() -> bool | None:
    """Whether this process runs in the session of the machine's console, or None where that cannot be read.

    The last input time belongs to the session a process runs in. A process
    started outside the console session, as a scheduler does for a task set
    to run whether or not the user is signed in, would see no input at all.
    """
    if os.name != "nt":
        return None
    session = ctypes.c_uint()
    if not ctypes.windll.kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(session)):
        return None
    console = ctypes.windll.kernel32.WTSGetActiveConsoleSessionId() & 0xFFFFFFFF
    if console == 0xFFFFFFFF:
        return None
    return session.value == console


def idle_seconds() -> float | None:
    """Seconds since the last keyboard or mouse input in this session, or None where unavailable."""
    if os.name != "nt":
        return None

    class LASTINPUTINFO(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

    info = LASTINPUTINFO()
    info.cbSize = ctypes.sizeof(info)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        return None
    now = ctypes.windll.kernel32.GetTickCount() & 0xFFFFFFFF
    return ((now - info.dwTime) & 0xFFFFFFFF) / 1000.0  # both ticks wrap at 2**32 ms


def running_processes() -> set[str] | None:
    """Lowercased image names of running processes, or None where they cannot be read."""
    try:
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True,
                                 check=True, timeout=30, **_NO_WINDOW).stdout
            return {line.split('","')[0].strip('"').lower() for line in out.splitlines() if line}
        out = subprocess.run(["ps", "-A", "-o", "comm="], capture_output=True, text=True, check=True, timeout=30).stdout
        return {Path(line.strip()).name.lower() for line in out.splitlines() if line.strip()}
    except (OSError, subprocess.SubprocessError):
        return None
