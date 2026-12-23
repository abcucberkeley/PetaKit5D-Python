"""Submissions that Slurm refuses: which can pass by themselves, and when to give up.

MATLAB's loops submit a refused job again in every round, for ever: a refusal is not a try.
That is right for what passes by itself (a submit limit, a busy controller, a partition that is
down for now) and an endless run for what can't pass (a wrong partition, account, QOS or GRES, a
configuration no node has, a time limit over the partition's). ``refusal_kind`` tells them apart
by sbatch's message (Slurm 25.05's texts, src/common/slurm_errno.c, and its limit reasons):

- PASSES: waited for as before;
- REFUSED: tried REFUSAL_TRIES times, REFUSAL_PAUSE s apart. Then it depends on what Slurm took
  before from this process (``Refusals``): jobs it never took are given up. Those it took are asked
  for again every HELD_PAUSE s and given up after HELD_LIMIT s: a controller that restarted while it
  couldn't look up users or groups refuses good accounts for up to an hour (it looks up the users
  of its accounts again every 3600 s, the partitions' groups every GroupUpdateTime, 600 s). A
  process that computes the tasks itself meanwhile never gives up asking;
- UNSURE: anything else, also Slurm's text for "a submit limit or a size limit" without the
  limit's name: waited for, with one warning after UNSURE_WARN_AFTER s.

Only the message decides: sbatch exits with 1 for every refusal.

Some clusters take a job that no node or limit allows and leave it pending (EnforcePartLimits=NO).
``PendingWatch`` warns once per reason of a job pending for such a reason; the job is left alone.

Used by the cluster loop (``jobs.cluster``) and the single jobs (``jobs.single``)."""

from __future__ import annotations

import re
import shlex
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from petakit5d.jobs.slurm import CommandResult, split_options

__all__ = [
    "HELD_LIMIT",
    "HELD_PAUSE",
    "PASSES",
    "PENDING_WARN_AFTER",
    "REFUSAL_PAUSE",
    "REFUSAL_TRIES",
    "REFUSED",
    "UNSURE",
    "UNSURE_WARN_AFTER",
    "JobRefusedError",
    "PendingWatch",
    "Refusal",
    "Refusals",
    "SlurmSubmitError",
    "forget_accepted",
    "options_text",
    "refusal_kind",
]

PASSES, REFUSED, UNSURE = "passes", "refused", "unsure"

# A job that Slurm refuses for good is refused at once, every time. A controller that restarts or
# reads its configuration again can say the same for some seconds: three refusals over a minute
# are not that. The pause also keeps a run of many batches from asking Slurm about each of them in
# every round.
REFUSAL_TRIES = 3
REFUSAL_PAUSE = 30.0
# after these tries: the time between two questions, and how long jobs that Slurm took before are
# asked for (twice the hour a controller can refuse a good account)
HELD_PAUSE = 600.0
HELD_LIMIT = 7200.0
# s a job is pending for a reason that may never pass before the user is told, once
PENDING_WARN_AFTER = 600.0
# s that submissions fail for a reason not known here before the user is told, once
UNSURE_WARN_AFTER = 600.0

# Limits of one job's size or time (the reason's name, which sbatch prints before its message);
# those of a user's or group's jobs together (PerUser, Grp, Submit, Jobs) pass
_JOB_LIMIT = re.compile(
    r"\b(?:(?:QOS|Assoc)Max\w*Per(?:Job|Node)(?:Limit)?|QOSMin(?!ute)\w+|QOSTimeLimit"
    r"|QOSNotAllowed|AssociationTimeLimit|Partition(?:Time|Node)Limit)\b"
)
_PASSES = re.compile(
    r"\b(?:QOS|Assoc)(?:Grp|Max)\w*|timed out|try again|retry|temporarily|\bbusy\b"
    r"|unable to contact|standby mode|not available now|not usable now|currently unavailable"
    r"|required (?:node|partition) not available|partition in down state|presently disabled"
    r"|maintenance reservation|ports are in use|unable to connect to database",
    re.I,
)
_REFUSED = re.compile(
    r"invalid partition (?:name )?specified|no partition specified or system default partition"
    r"|invalid account or account/partition combination|invalid or unknown association"
    r"|user has no associations|invalid qos specification"
    r"|invalid generic resource \(gres\) specification|invalid gres specification"
    r"|invalid trackable resource|requested gres option unsupported"
    r"|invalid (?:cluster |preferred )?feature specification"
    r"|invalid (?:extra constraints|license|wckey|job array) specification"
    r"|invalid node (?:name|list) specified|requested nodes not in this partition"
    r"|requested node configuration is not available"
    r"|requested topology configuration is not available"
    r"|requested reservation is invalid|access denied to requested reservation"
    r"|requested time limit is invalid|time limit specification required"
    r"|invalid time specified|invalid time-min specification"
    r"|more processors requested than permitted|(?:cpu|node) count specification invalid"
    r"|cpu count per node can ?not be satisfied"
    r"|memory (?:required by task is not available|specification can ?not be satisfied)"
    r"|user's group not permitted to use this partition"
    r"|invalid --[a-z-]+ (?:specification|value|argument)"
    r"|unrecognized option|invalid option|option .* requires an argument",
    re.I,
)
# (a refusal of one array index, not of the options)
_ARRAY = "invalid job array specification"
# refusals of who asks and where, whatever the job's size
_ACCESS = re.compile(
    r"partition (?:name )?specified|default partition|account|association|qos specification"
    r"|qosnotallowed|user's group|reservation"
)
_ACCESS_OPTIONS = {
    "-p": "partition",
    "--partition": "partition",
    "-A": "account",
    "--account": "account",
    "-q": "qos",
    "--qos": "qos",
    "--reservation": "reservation",
    "-M": "cluster",
    "--cluster": "cluster",
    "--clusters": "cluster",
}
# reasons of pending jobs (squeue's) that don't pass by themselves, with _JOB_LIMIT's
_NEVER_STARTS = frozenset(
    {
        "AccountNotAllowed",
        "BadConstraints",
        "DependencyNeverSatisfied",
        "InvalidAccount",
        "InvalidQOS",
        "JobHeldAdmin",
        "PartitionConfig",
        "ReservationDeleted",
    }
)


class SlurmSubmitError(RuntimeError):
    """Slurm refuses a call's jobs for a reason that doesn't pass by itself. ``tasks``: the
    indices of the tasks not done of the batches it refuses (``run_tasks``)."""

    identifier = "petakit5d:jobs:submissionRefused"
    tasks: tuple[int, ...] = ()


class JobRefusedError(SlurmSubmitError):
    """Slurm refuses a single job for good, in a call it took other jobs of: the caller gives up
    this job's task and goes on."""


def refusal_kind(result: CommandResult) -> tuple[str, str]:
    """(PASSES, REFUSED or UNSURE, the reason found in sbatch's output, in lower case)"""
    # (sbatch didn't run to its end: storage or the node, not the job)
    if not result.answered or (result.returncode or 0) < 0:
        return UNSURE, ""
    out = result.output
    for kind, pattern in ((REFUSED, _JOB_LIMIT), (REFUSED, _REFUSED), (PASSES, _PASSES)):
        m = pattern.search(out)
        if m:
            return kind, m.group(0).lower()
    return UNSURE, ""


def options_text(options: Sequence[object]) -> str:
    """(CPUs, SlurmParam, SlurmConstraint, time option) as sbatch got them"""
    cpus, *texts = options
    words = [w for t in texts for w in split_options(str(t))]
    return shlex.join([f"--cpus-per-task={cpus}", *words])


def _message(result: CommandResult) -> str:
    return " ".join((result.output or result.error).split()) or "no message"


def _access(options: Sequence[object]) -> Hashable:
    """the partition, account, QOS and reservation of a job's options"""
    found: dict[str, str] = {}
    words = [w for t in options[1:3] for w in split_options(str(t))]
    for k, w in enumerate(words):
        name, eq, value = w.partition("=")
        if name in _ACCESS_OPTIONS:
            found[_ACCESS_OPTIONS[name]] = value if eq else "".join(words[k + 1 : k + 2])
        elif w[:2] in _ACCESS_OPTIONS and not w.startswith("--"):  # (-pcompute)
            found[_ACCESS_OPTIONS[w[:2]]] = w[2:]
    return ("access", *sorted(found.items()))


def _keys(options: tuple, array_id: int) -> tuple[Hashable, Hashable, Hashable]:
    """what a refusal can be about: who and where, the job's options, its array index"""
    return _access(options), options, (options, array_id)


# what Slurm took from this process (_keys)
_ACCEPTED: set[Hashable] = set()


def forget_accepted() -> None:
    """as in a new process: Slurm took no job yet"""
    _ACCEPTED.clear()


@dataclass
class _Record:
    reason: str
    message: str
    since: float
    tries: int = 0
    next_try: float = 0.0
    given_up: bool = False


@dataclass(frozen=True)
class Refusal:
    """what a failed submission means: its kind; held: refused for a minute or more, asked again
    only every HELD_PAUSE s; first: held from now on; given_up: not waited for any more"""

    kind: str
    held: bool = False
    first: bool = False
    given_up: bool = False


class Refusals:
    """The refusals of a call's jobs, by what they are about: the partition, account, QOS and
    reservation, or all options (every batch with the same ones has the same answer), or the array
    index. Times are the caller's clock (s)."""

    def __init__(self) -> None:
        self._records: dict[Hashable, _Record] = {}
        self.accepted_any = False  # Slurm took a job of this call
        self._unsure_since: float | None = None
        self._warned = False

    def __bool__(self) -> bool:
        return bool(self._records)

    def _waiting(self, options: tuple, array_id: int, now: float) -> list[_Record]:
        records = (self._records.get(k) for k in _keys(options, array_id))
        return [r for r in records if r is not None and now < r.next_try]

    def given_up(self, options: tuple, array_id: int, now: float) -> str | None:
        """sbatch's message if jobs with these options are given up, else None. (After HELD_PAUSE
        s a later job of the call asks again, once.)"""
        for r in self._waiting(options, array_id, now):
            if r.given_up:
                return r.message
        return None

    def waits(self, options: tuple, array_id: int, now: float) -> bool:
        """whether these options were refused and are not to be tried again yet"""
        return bool(self._waiting(options, array_id, now))

    def held(self, options: tuple, array_id: int, now: float) -> bool:
        """whether they wait and were refused for a minute or more"""
        return any(r.tries >= REFUSAL_TRIES for r in self._waiting(options, array_id, now))

    def accepted(self, options: tuple, array_id: int) -> None:
        """Slurm took a job with these options"""
        self.accepted_any = True
        self._unsure_since = None
        for key in _keys(options, array_id):
            _ACCEPTED.add(key)
            self._records.pop(key, None)

    def failed(
        self,
        options: tuple,
        array_id: int,
        result: CommandResult,
        now: float,
        computes: bool = False,
    ) -> Refusal:
        """counts a failed submission. computes: this process computes the tasks itself while
        Slurm refuses their jobs, and never gives up asking"""
        kind, reason = refusal_kind(result)
        if kind != UNSURE:
            self._unsure_since = None
        elif self._unsure_since is None:
            self._unsure_since = now
        keys = _keys(options, array_id)
        # (only the same refusal in a row counts)
        records = [self._records.pop(k, None) for k in keys]
        if kind != REFUSED:
            return Refusal(kind)
        which = 2 if reason == _ARRAY else 0 if _ACCESS.search(reason) else 1
        r = records[which]
        if r is None or r.reason != reason:
            r = _Record(reason, "", now)
        self._records[keys[which]] = r
        r.message = _message(result)
        r.tries += 1
        held = r.tries >= REFUSAL_TRIES
        r.next_try = now + (HELD_PAUSE if held else REFUSAL_PAUSE)
        r.given_up = (
            held and not computes and (keys[which] not in _ACCEPTED or now - r.since >= HELD_LIMIT)
        )
        return Refusal(kind, held, r.tries == REFUSAL_TRIES, r.given_up)

    def warning(self, options: tuple, result: CommandResult, now: float) -> str:
        """the text to print, once, when submissions have failed for UNSURE_WARN_AFTER s for a
        reason not known here; else ''"""
        if self._warned or self._unsure_since is None:
            return ""
        if now - self._unsure_since < UNSURE_WARN_AFTER:
            return ""
        self._warned = True
        minutes = (now - self._unsure_since) / 60
        return (
            f"Warning: no job could be submitted for {minutes:.0f} minutes: sbatch says "
            f'"{_message(result)}" (options: {options_text(options)}). They are still tried '
            "again; if this can't pass by itself, stop the run and correct the options."
        )


class PendingWatch:
    """Warns, once per reason, of a job pending for PENDING_WARN_AFTER s with the same reason if
    that reason doesn't pass by itself."""

    def __init__(self) -> None:
        self._since: dict[str, tuple[str, float]] = {}
        self._warned: set[str] = set()

    def look(self, asked: Iterable[str], reasons: Mapping[str, str], now: float) -> str:
        """asked: the jobs of a query; reasons: those of its pending jobs. The text to print, or
        ''"""
        texts = []
        for key in asked:
            reason = reasons.get(key, "")
            if reason not in _NEVER_STARTS and not _JOB_LIMIT.fullmatch(reason):
                self._since.pop(key, None)
                continue
            old = self._since.get(key)
            if old is None or old[0] != reason:
                self._since[key] = (reason, now)
            elif reason not in self._warned and now - old[1] >= PENDING_WARN_AFTER:
                self._warned.add(reason)
                same = sum(r == reason for r, _ in self._since.values())
                more = f" (and {same - 1} more)" if same > 1 else ""
                texts.append(
                    f"Warning: job {key}{more} has been pending for {(now - old[1]) / 60:.0f} "
                    f'minutes with the reason "{reason}": it may never start. The run waits for '
                    "it; if the reason can't pass, stop the run and correct the job's options."
                )
        return "\n".join(texts)
