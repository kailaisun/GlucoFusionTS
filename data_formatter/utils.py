"""One fixed participant partition within each cohort, before making windows."""

from itertools import combinations

import numpy as np

SPLITS = ("train", "val", "test")
SPLIT_SEED = 0
# Exact counts in SPLITS order. Broll uses the GLUCOBENCH filename iglu.csv.
SUBJECT_COUNTS = {
    "iglu": (3, 1, 1),
    "colas": (120, 40, 41),
    "dubosson": (5, 1, 1),
    "hall": (33, 12, 11),
    "weinstock": (116, 38, 38),
}


def assert_disjoint(groups):
    if set(groups) != set(SPLITS):
        raise ValueError("Expected train, val and test participant lists")
    for left, right in combinations(SPLITS, 2):
        if set(groups[left]).intersection(groups[right]):
            raise ValueError(f"Participant overlap between {left} and {right}")


def split(subject_ids, cohort, *, linked=()):
    """Assign all records of each eligible participant to a single partition."""
    ids = sorted(set(subject_ids))
    if cohort not in SUBJECT_COUNTS:
        raise ValueError(f"No subject allocation specified for {cohort}")
    counts = SUBJECT_COUNTS[cohort]
    if len(ids) != sum(counts):
        raise ValueError(f"{cohort}: expected {sum(counts)} eligible subjects, found {len(ids)}")
    _, n_val, n_test = counts
    # Reuse the original sorted-ID draw order. Model seeds never enter here.
    rng = np.random.RandomState(SPLIT_SEED)
    test = {ids[i] for i in rng.choice(len(ids), n_test, replace=False)}
    remaining = [person for person in ids if person not in test]
    val = {remaining[i] for i in rng.choice(len(remaining), n_val, replace=False)}
    groups = {"train": set(remaining) - val, "val": val, "test": test}
    # Keep all copies of a recording in one partition. Change only the
    # necessary assignments within the cohort, independent of model scores.
    linked = tuple(linked)
    linked_ids = set().union(*linked)
    if not linked_ids <= set(ids):
        raise ValueError("Unknown participant in linked records")
    cross = set()
    for cluster in linked:
        if sum(bool(group.intersection(cluster)) for group in groups.values()) > 1:
            cross.update(cluster)
    if cross:
        available = sorted(groups["train"] - linked_ids)
        swaps = iter(available[i] for i in rng.permutation(len(available)))
        for pool in ("val", "test"):
            for person in sorted(groups[pool] & cross):
                donor = next(swaps, None)
                if donor is None:
                    raise ValueError("Cannot keep duplicate records together with these quotas")
                groups[pool].remove(person)
                groups[pool].add(donor)
                groups["train"].remove(donor)
                groups["train"].add(person)
    for cluster in linked:
        if not any(set(cluster) <= group for group in groups.values()):
            raise ValueError("A duplicate recording crosses partitions")
    assert_disjoint(groups)
    if tuple(len(groups[k]) for k in SPLITS) != counts or set.union(*groups.values()) != set(ids):
        raise ValueError(f"Invalid subject partition for {cohort}")
    return groups
