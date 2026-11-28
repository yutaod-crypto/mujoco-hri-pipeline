"""Retention evidence replaces padding without shortening the evidence itself."""
import sys
import pytest
from hri_benchmark.scene import ROOT
sys.path.insert(0,str(ROOT/'scripts'))
from full_fork_policy import FullForkPolicy


def gate():
    policy=FullForkPolicy.__new__(FullForkPolicy)
    policy.since=None
    policy.retention_since=None
    policy.phase_at=20.
    policy.retreat_duration=4.
    return policy


def test_retention_during_opening_carries_into_next_phase():
    policy=gate()
    assert not policy.retention_ready(24.54,True)
    assert not policy.retention_ready(25.12,True)
    assert policy.retention_ready(25.14,True)
    # Entering human_retention resets the phase-local clock only.
    policy.since=None
    assert policy.retention_ready(25.8,True)


def test_lost_support_during_opening_restarts_retention_evidence():
    policy=gate()
    assert not policy.retention_ready(24.54,True)
    assert not policy.retention_ready(25.1,False)
    assert not policy.retention_ready(25.12,True)
    assert not policy.retention_ready(25.7,True)
    assert policy.retention_ready(25.72,True)


def test_retention_counts_during_retreat_but_actual_arrival_still_required():
    policy=gate()
    assert not policy.retreat_ready(22.,True,.16,.08)
    assert not policy.retreat_ready(23.5,True,.19,.001)  # Path clock not complete.
    assert not policy.retreat_ready(24.,True,.20,.01)  # Palm still tracking.
    assert policy.retreat_ready(24.1,True,.20,.002)  # No extra idle second.


@pytest.mark.parametrize('retains,separation',[(False,.2),(True,.13)])
def test_lost_support_or_clearance_restarts_retreat_evidence(retains,separation):
    policy=gate()
    assert not policy.retreat_ready(22.,True,.16,.08)
    assert not policy.retreat_ready(23.9,retains,separation,.001)
    assert not policy.retreat_ready(24.,True,.2,.001)
    assert not policy.retreat_ready(24.98,True,.2,.001)
    assert policy.retreat_ready(25.,True,.2,.001)
