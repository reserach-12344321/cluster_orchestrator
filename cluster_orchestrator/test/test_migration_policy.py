"""The migration policy in isolation: WHERE a stuck-PENDING job goes, and whether it must SWAP.

Pure and deterministic -- no SLURM, no ssh, no filesystem. These pin down `_plan_migration`'s three
cases and the capacity accounting it depends on:

  1. a fitting lane whose QUEUE has a free slot            -> plain one-directional move
  2. else one whose queue is FULL but holds a swappable partner  -> the two jobs trade places
  3. else                                                  -> stay put

Case 2 exists so a migration is slot-NEUTRAL. A one-directional move into a full queue leaves the
source a slot short, the next tick's fill loop tops it back up from the pending pool, and every
migration ratchets one more job out of that pool and into the queue -- without bound. Swapping keeps
every partition at exactly the queue depth it was configured for.

Case 3 exists because the swap is only worth its cost (two scancels + two full stagings) when the
two jobs are NOT interchangeable. Identical Resources means identical scheduling behaviour, so
trading such a pair changes nothing at all -- and that is the norm in a homogeneous parameter sweep.

Capacity is a property of the PHYSICAL partition and is counted from squeue, so these also pin down
what that changes: lanes over one queue share its budget, a job may move BETWEEN lanes of the queue
it is already on, a swap partner may be parked on a sibling lane, and a queue filled by jobs that are
not ours reads as full with nothing to trade against.

Run: python -m unittest cluster_orchestrator.test.test_migration_policy
"""
from __future__ import annotations

import unittest
from unittest import mock

from cluster_orchestrator import orchestrator, slurm
from cluster_orchestrator.cluster import Cluster, PhysicalPartition, LogicalPartition
from cluster_orchestrator.resources import Resources, Gres
from cluster_orchestrator.orchestrator import _Capacity, _assigned_physical, _plan_migration

CPU = Resources(n_cpus=1)                          # no gres          -> count 0
BIG_CPU = Resources(n_cpus=8)                      # differs from CPU -> a valid swap counterpart
GPU = Resources(n_cpus=1, gres=Gres("gpu", 1))     # one gpu          -> count 1

OLD = "2026-01-01T00:00:00"                        # pending_since values; string order IS time order
OLDER = "2025-12-25T00:00:00"
NEWER = "2026-01-02T00:00:00"


def _queue(slurm_name: str, allow_n_pending: int = 1, max_in_flight: int = 2) -> PhysicalPartition:
    return PhysicalPartition(slurm_name, max_in_flight=max_in_flight,
                             allow_n_pending=allow_n_pending)


def _partition(name: str, n_gpus_possible=(0, 1), allow_n_pending: int = 1, max_in_flight: int = 2,
               enabled: bool = True, physical: PhysicalPartition | None = None) -> LogicalPartition:
    """A lane over its own queue of the same name, unless `physical` hands it a shared one."""
    return LogicalPartition(
        name, physical if physical is not None else _queue(name, allow_n_pending, max_in_flight),
        enabled=enabled, n_gpus_possible=n_gpus_possible)


def _cluster(*partitions: LogicalPartition, name: str = "c") -> Cluster:
    return Cluster(name=name, ssh_host="h", experiment_dir="/e", job_file="/j",
                   partitions=list(partitions))


def _job(partition: str, sid: str, pending_since: str | None = OLD, cluster: str = "c",
         state: str = "running", physical: str | None = None) -> dict:
    """A ledger entry. `physical` defaults to the lane name, matching a one-lane-per-queue setup."""
    return {"state": state,
            "assignment": {"cluster": cluster, "partition": partition,
                           "physical": physical if physical is not None else partition,
                           "slurm_id": sid, "pending_since": pending_since}}


def _capacity(jobs: dict, cstates: dict, foreign: dict[str, dict[str, int]] | None = None) -> _Capacity:
    """A _Capacity as squeue would report it for these hand-built jobs: every assigned job whose
    slurm id appears in the snapshot counts against its PHYSICAL partition.

    `foreign` adds pending jobs that are in no ledger of ours -- {cluster: {slurm partition: n}} --
    which is what another orchestrator instance's (or another project's) work looks like from here.
    """
    squeues: dict[str, slurm.Squeue] = {}
    for j in jobs.values():
        a = j.get("assignment")
        if not a:
            continue
        state = cstates.get(a["cluster"], {}).get(a["slurm_id"])
        if state is None:                          # not in the snapshot -> holds nothing
            continue
        sq = squeues.setdefault(a["cluster"], slurm.Squeue())
        sq.states[a["slurm_id"]] = state
        if state == "PENDING":
            sq.pending[_assigned_physical(a)] += 1
        if state in slurm.ACTIVE_STATES:
            sq.inflight[_assigned_physical(a)] += 1
    for cluster_name, counts in (foreign or {}).items():
        sq = squeues.setdefault(cluster_name, slurm.Squeue())
        for partition, n in counts.items():
            sq.pending[partition] += n
            sq.inflight[partition] += n
    return _Capacity(squeues)


class PlanMigrationTest(unittest.TestCase):
    """`_plan_migration` over hand-built ledger + squeue states."""

    def _plan(self, jobs: dict, resources: dict, clusters: list[Cluster], cstates: dict,
              victim: str = "vic", cap: _Capacity | None = None):
        """The plan for `victim`, with `resources` supplying each job's request by name."""
        gres_of = lambda nm: (0 if resources[nm].gres is None else resources[nm].gres.count)
        return _plan_migration(victim, jobs[victim], gres_of(victim), clusters, set(), cstates,
                               jobs, {c.name: c for c in clusters}, gres_of, resources.__getitem__,
                               cap if cap is not None else _capacity(jobs, cstates))

    # ---- case 1: a free slot is a plain move -------------------------------------------------

    def test_free_slot_is_a_plain_move(self) -> None:
        """A fitting partition with room takes the job outright -- no partner, nothing else moves."""
        cluster = _cluster(_partition("A"), _partition("B"))
        jobs = {"vic": _job("A", "1")}
        plan = self._plan(jobs, {"vic": CPU}, [cluster], {"c": {"1": "PENDING"}})
        self.assertIsNotNone(plan, "an empty fitting partition is a valid destination")
        self.assertEqual((plan[1].name, plan[2]), ("B", None))

    def test_free_slot_preferred_over_an_available_swap(self) -> None:
        """Real capacity beats trading places: B is swappable, C is free -> C wins (no cancels)."""
        cluster = _cluster(_partition("A"), _partition("B"), _partition("C"))
        jobs = {"vic": _job("A", "1"), "par": _job("B", "2")}
        plan = self._plan(jobs, {"vic": GPU, "par": CPU}, [cluster],
                          {"c": {"1": "PENDING", "2": "PENDING"}})
        self.assertEqual((plan[1].name, plan[2]), ("C", None), "free slot must win over a swap")

    def test_no_fitting_partition_stays_put(self) -> None:
        """Nowhere that fits the gres request -> None, even with capacity going spare."""
        cluster = _cluster(_partition("A", n_gpus_possible=(1,)),
                           _partition("B", n_gpus_possible=(0,)))
        jobs = {"vic": _job("A", "1")}
        self.assertIsNone(self._plan(jobs, {"vic": GPU}, [cluster], {"c": {"1": "PENDING"}}))

    # ---- case 2: a full partition is entered by swapping ---------------------------------------

    def test_full_partition_with_differing_partner_is_a_swap(self) -> None:
        """B is at its queue depth but parks a differently-sized PENDING job -> trade places."""
        cluster = _cluster(_partition("A"), _partition("B"))
        jobs = {"vic": _job("A", "1"), "par": _job("B", "2")}
        plan = self._plan(jobs, {"vic": GPU, "par": CPU}, [cluster],
                          {"c": {"1": "PENDING", "2": "PENDING"}})
        self.assertIsNotNone(plan, "a full partition is still reachable by swapping")
        self.assertEqual((plan[1].name, plan[2]), ("B", "par"))

    def test_longest_pending_partner_wins(self) -> None:
        """Across several swappable targets, trade with the partner that has waited longest."""
        cluster = _cluster(_partition("A"), _partition("B"), _partition("C"))
        jobs = {"vic": _job("A", "1"),
                "recent": _job("B", "2", pending_since=NEWER),
                "stale": _job("C", "3", pending_since=OLDER)}
        plan = self._plan(jobs, {"vic": GPU, "recent": CPU, "stale": CPU}, [cluster],
                          {"c": {"1": "PENDING", "2": "PENDING", "3": "PENDING"}})
        self.assertEqual((plan[1].name, plan[2]), ("C", "stale"),
                         "the most-stuck partner is the one worth freeing")

    def test_swap_partner_must_fit_the_source_partition(self) -> None:
        """The partner is about to be submitted to the victim's partition, so it must fit it."""
        cluster = _cluster(_partition("A", n_gpus_possible=(1,)),      # gpu-only source
                           _partition("B", n_gpus_possible=(0, 1)))
        jobs = {"vic": _job("A", "1"), "par": _job("B", "2")}
        plan = self._plan(jobs, {"vic": GPU, "par": CPU}, [cluster],
                          {"c": {"1": "PENDING", "2": "PENDING"}})
        self.assertIsNone(plan, "a cpu-only partner cannot be pushed onto a gpu-only partition")

    # ---- case 3: pointless or unsafe moves are declined ---------------------------------------

    def test_interchangeable_partner_is_not_swapped(self) -> None:
        """Identical Resources -> the swap is a no-op for the scheduler, so it is not made. This is
        the homogeneous-sweep case, and making the move anyway is what ratcheted the queue."""
        cluster = _cluster(_partition("A"), _partition("B"))
        jobs = {"vic": _job("A", "1"), "par": _job("B", "2")}
        plan = self._plan(jobs, {"vic": GPU, "par": GPU}, [cluster],
                          {"c": {"1": "PENDING", "2": "PENDING"}})
        self.assertIsNone(plan, "trading two interchangeable jobs changes nothing -- stay put")

    def test_differing_cpus_alone_is_enough_to_swap(self) -> None:
        """Interchangeability is full Resources equality, not just the gres count: two no-gres jobs
        asking for different cpu counts are genuinely different requests."""
        cluster = _cluster(_partition("A", n_gpus_possible=(0,)), _partition("B", n_gpus_possible=(0,)))
        jobs = {"vic": _job("A", "1"), "par": _job("B", "2")}
        plan = self._plan(jobs, {"vic": CPU, "par": BIG_CPU}, [cluster],
                          {"c": {"1": "PENDING", "2": "PENDING"}})
        self.assertEqual((plan[1].name, plan[2]), ("B", "par"))

    def test_running_job_is_never_a_swap_partner(self) -> None:
        """Only never-run PENDING jobs may be moved, so a RUNNING occupant is untouchable -- B is
        full on max_in_flight alone and holds nothing swappable."""
        cluster = _cluster(_partition("A"), _partition("B", max_in_flight=1))
        jobs = {"vic": _job("A", "1"), "busy": _job("B", "2")}
        plan = self._plan(jobs, {"vic": GPU, "busy": CPU}, [cluster],
                          {"c": {"1": "PENDING", "2": "RUNNING"}})
        self.assertIsNone(plan, "swapping a RUNNING job would throw away real work")

    def test_this_ticks_own_submission_is_not_a_swap_partner(self) -> None:
        """A job sbatched earlier in this same tick fills B's queue depth -- via cap.charge, since
        squeue has not seen it yet -- but must not be churned straight back out again."""
        cluster = _cluster(_partition("A"), _partition("B"))
        jobs = {"vic": _job("A", "1"), "fresh": _job("B", "2", pending_since=None)}
        cstates = {"c": {"1": "PENDING"}}
        cap = _capacity(jobs, cstates)
        cap.charge("c", "B")                       # what the fill loop does on every submission
        plan = self._plan(jobs, {"vic": GPU, "fresh": CPU}, [cluster], cstates, cap=cap)
        self.assertIsNone(plan, "a just-submitted job is neither a free slot nor a swap partner")

    def test_disabled_source_partition_is_never_a_swap_destination(self) -> None:
        """A partition being drained must not have a partner pushed back onto it."""
        cluster = _cluster(_partition("A", enabled=False), _partition("B"))
        jobs = {"vic": _job("A", "1"), "par": _job("B", "2")}
        plan = self._plan(jobs, {"vic": GPU, "par": CPU}, [cluster],
                          {"c": {"1": "PENDING", "2": "PENDING"}})
        self.assertIsNone(plan, "swapping onto a disabled partition would fight the drain")

    def test_job_can_still_move_off_a_disabled_partition(self) -> None:
        """Draining still works the other way: the stuck job leaves for a free slot."""
        cluster = _cluster(_partition("A", enabled=False), _partition("B"))
        jobs = {"vic": _job("A", "1")}
        plan = self._plan(jobs, {"vic": GPU}, [cluster], {"c": {"1": "PENDING"}})
        self.assertEqual((plan[1].name, plan[2]), ("B", None))

    def test_unreachable_cluster_is_not_a_destination(self) -> None:
        """A cluster we could not poll this tick has no usable state -- never send work to it."""
        home = _cluster(_partition("A"), name="home")
        away = _cluster(_partition("B"), name="away")
        jobs = {"vic": _job("A", "1", cluster="home")}
        cstates = {"home": {"1": "PENDING"}}
        gres_of = lambda nm: 0
        plan = _plan_migration("vic", jobs["vic"], 0, [home, away], {"away"}, cstates, jobs,
                               {"home": home, "away": away}, gres_of, lambda nm: CPU,
                               _capacity(jobs, cstates))
        self.assertIsNone(plan, "the only other partition is on an unreachable cluster")


class SharedQueueMigrationTest(unittest.TestCase):
    """What changes once capacity belongs to the physical partition and is read from squeue."""

    def _plan(self, jobs, resources, clusters, cstates, cap=None, victim="vic"):
        gres_of = lambda nm: (0 if resources[nm].gres is None else resources[nm].gres.count)
        return _plan_migration(victim, jobs[victim], gres_of(victim), clusters, set(), cstates,
                               jobs, {c.name: c for c in clusters}, gres_of, resources.__getitem__,
                               cap if cap is not None else _capacity(jobs, cstates))

    def test_lanes_over_one_queue_share_its_depth(self) -> None:
        """A job parked on lane `resv` fills the queue for lane `general` too -- so a THIRD lane over
        a different queue is the only free destination, not the sibling."""
        shared = _queue("Q", allow_n_pending=1)
        cluster = _cluster(_partition("A"), _partition("resv", physical=shared),
                           _partition("general", physical=shared))
        jobs = {"vic": _job("A", "1"), "occupant": _job("resv", "2", physical="Q")}
        plan = self._plan(jobs, {"vic": CPU, "occupant": CPU}, [cluster],
                          {"c": {"1": "PENDING", "2": "PENDING"}})
        self.assertIsNone(plan, "the sibling lane must not offer capacity the queue does not have")

    def test_job_can_move_between_lanes_of_its_own_queue(self) -> None:
        """The victim's own pending job must not block the queue it is trying to move WITHIN: a
        different entitlement over the same partition is a real scheduling change, and the move is
        net-zero on that queue (see _Capacity.has_room's `vacating`)."""
        shared = _queue("Q", allow_n_pending=1)
        cluster = _cluster(_partition("resv", physical=shared),
                           _partition("general", physical=shared))
        jobs = {"vic": _job("resv", "1", physical="Q")}
        plan = self._plan(jobs, {"vic": CPU}, [cluster], {"c": {"1": "PENDING"}})
        self.assertIsNotNone(plan, "a lane-to-lane move on one queue is net-zero, so always has room")
        self.assertEqual((plan[1].name, plan[2]), ("general", None),
                         "and it is a plain move, not an expensive swap")

    def test_swap_partner_may_be_parked_on_a_sibling_lane(self) -> None:
        """The job holding the slot we want may have been submitted through a different entitlement.
        Searching only the target lane would report no partner while the queue is full of our work."""
        shared = _queue("Q", allow_n_pending=1)
        cluster = _cluster(_partition("A"), _partition("B1", physical=shared),
                           _partition("B2", physical=shared))
        jobs = {"vic": _job("A", "1"), "par": _job("B2", "2", physical="Q")}
        plan = self._plan(jobs, {"vic": CPU, "par": BIG_CPU}, [cluster],
                          {"c": {"1": "PENDING", "2": "PENDING"}})
        self.assertIsNotNone(plan, "a partner on a sibling lane is still a partner")
        self.assertEqual(plan[2], "par")
        self.assertEqual(plan[1].sbatch_partition, "Q", "the trade is with that queue either way")

    def test_a_queue_full_of_foreign_jobs_offers_neither_slot_nor_partner(self) -> None:
        """Another instance's work fills the queue just as ours would -- but it is not in our ledger,
        so it can never be swapped with. `full` no longer implies `rearrangeable`: we stay put."""
        cluster = _cluster(_partition("A"), _partition("B"))
        jobs = {"vic": _job("A", "1")}
        cstates = {"c": {"1": "PENDING"}}
        cap = _capacity(jobs, cstates, foreign={"c": {"B": 1}})
        plan = self._plan(jobs, {"vic": CPU}, [cluster], cstates, cap=cap)
        self.assertIsNone(plan, "no slot, and nothing of ours on B to trade with -> leave it alone")

    def test_free_destinations_are_drawn_per_queue_not_per_lane(self) -> None:
        """The draw over free destinations is uniform over QUEUES. Drawing over (cluster, lane) pairs
        would favour whichever partition declares the most entitlements, which says nothing about how
        much room it has -- and biases work toward exactly what we are trying not to pile onto."""
        many = _queue("many", allow_n_pending=4)
        cluster = _cluster(_partition("A"), _partition("m1", physical=many),
                           _partition("m2", physical=many), _partition("solo"))
        jobs = {"vic": _job("A", "1")}
        seen: list[list] = []

        def record(seq):
            seen.append(list(seq))
            return seq[0]

        with mock.patch.object(orchestrator.random, "choice", side_effect=record):
            self._plan(jobs, {"vic": CPU}, [cluster], {"c": {"1": "PENDING"}})
        self.assertEqual(seen[0], [("c", "many"), ("c", "solo")],
                         "the first draw is over queues, each appearing exactly once")


class CapacityTest(unittest.TestCase):
    """`_Capacity`: squeue-derived counts, plus the this-tick bookkeeping that squeue cannot see."""

    def _cap(self, pending: dict[str, int], inflight: dict[str, int] | None = None) -> _Capacity:
        sq = slurm.Squeue()
        sq.pending.update(pending)
        sq.inflight.update(inflight if inflight is not None else pending)
        return _Capacity({"c": sq})

    def test_counts_come_from_squeue(self) -> None:
        cap = self._cap({"A": 1})
        self.assertFalse(cap.has_room("c", _queue("A", allow_n_pending=1)))
        self.assertTrue(cap.has_room("c", _queue("A", allow_n_pending=2)))

    def test_foreign_jobs_are_counted_like_our_own(self) -> None:
        """squeue reports every job of yours on the partition; none of them are distinguishable, and
        that is the point -- the queue is congested regardless of which instance filled it."""
        self.assertFalse(self._cap({"A": 2}).has_room("c", _queue("A", allow_n_pending=2)))

    def test_max_in_flight_binds_independently_of_pending(self) -> None:
        """Running jobs consume in-flight capacity without being queued."""
        cap = self._cap({"A": 0}, inflight={"A": 2})
        self.assertFalse(cap.has_room("c", _queue("A", allow_n_pending=4, max_in_flight=2)))

    def test_charge_makes_a_fresh_submission_visible(self) -> None:
        """The snapshot predates this tick's sbatch, so the fill loop records it by hand -- which is
        what stops the migration planner treating a queue it just topped up as free."""
        cap = self._cap({})
        queue = _queue("A", allow_n_pending=1)
        self.assertTrue(cap.has_room("c", queue))
        cap.charge("c", "A")
        self.assertFalse(cap.has_room("c", queue), "a queue just topped up must not read as free")

    def test_release_gives_a_cancelled_slot_back(self) -> None:
        cap = self._cap({"A": 1})
        cap.release("c", "A")
        self.assertTrue(cap.has_room("c", _queue("A", allow_n_pending=1)))

    def test_vacating_discounts_only_the_matching_queue(self) -> None:
        cap = self._cap({"A": 1, "B": 1})
        self.assertTrue(cap.has_room("c", _queue("A", allow_n_pending=1), vacating=("c", "A")))
        self.assertFalse(cap.has_room("c", _queue("B", allow_n_pending=1), vacating=("c", "A")),
                         "leaving A frees a slot on A, not on B")

    def test_counts_are_per_cluster(self) -> None:
        """Two clusters may run partitions of the same name; their queues are unrelated."""
        cap = self._cap({"A": 1})
        self.assertFalse(cap.has_room("c", _queue("A", allow_n_pending=1)))
        self.assertTrue(cap.has_room("other", _queue("A", allow_n_pending=1)))


class AssignedPhysicalTest(unittest.TestCase):
    """Reading a job's queue back out of the ledger, including ledgers written before the split."""

    def test_uses_the_recorded_physical_name(self) -> None:
        a = {"partition": "engaging_h200", "physical": "mit_normal_gpu"}
        self.assertEqual(_assigned_physical(a), "mit_normal_gpu")

    def test_falls_back_to_the_logical_name(self) -> None:
        """A ledger from before logical/physical partitions existed has no `physical` field -- back
        then a partition's name WAS its slurm name, so the logical name is the right answer."""
        self.assertEqual(_assigned_physical({"partition": "debug"}), "debug")


if __name__ == "__main__":
    unittest.main()
