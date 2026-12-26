import csv

import pytest

from forceres.eval.verdicts import compare, pooled, widens
from forceres.scripts.report import load, without_seen


def of50(*wins):
    return [(w, 50) for w in wins]


def test_supported_needs_separate_intervals_and_agreeing_seeds():
    assert compare(of50(40, 41, 45), of50(23, 23, 24)) == "supported"
    assert compare(of50(23, 23, 24), of50(40, 41, 45)) == "opposite"
    assert compare(of50(36, 41, 45), of50(36, 35, 35)) == "inconclusive"  # overlap and a tie
    # Clear intervals, but one seed points the other way (E6 on the check episodes in M5a).
    assert pooled(of50(36, 41, 45))[2] > pooled(of50(44, 22, 30))[3]
    assert compare(of50(36, 41, 45), of50(44, 22, 30)) == "inconclusive"
    assert compare(of50(0, 0, 0), of50(0, 0, 0)) == "inconclusive"


def test_the_lead_must_grow_at_every_seed():
    e4, e3 = of50(40, 40, 40), of50(35, 35, 35)
    assert widens(e4, e3, of50(38, 38, 38), of50(20, 20, 20)) == "supported"
    assert widens(e4, e3, of50(38, 38, 25), of50(20, 10, 20)) == "inconclusive"  # seed 2: same lead
    assert widens(e4, e3, of50(38, 38, 38), of50(32, 32, 32)) == "inconclusive"  # overlap


def test_report_wants_every_test_episode_once(tmp_path):
    def write(seeds):
        with (tmp_path / "x_episodes.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed", "success"])
            w.writerows([s, 1] for s in seeds)

    write(reversed(range(30_000, 30_150)))
    blocks = load(tmp_path, "x")
    assert [len(b) for b in blocks] == [50, 50, 50]
    assert {int(r["seed"]) for r in blocks[1]} == set(range(30_050, 30_100))
    kept = without_seen(blocks)
    assert [len(b) for b in kept] == [40, 40, 40]
    assert min(int(r["seed"]) for r in kept[2]) == 30_110
    for wrong in (range(30_000, 30_149), [*range(30_000, 30_149), 30_000], range(10_000, 10_150)):
        write(wrong)
        with pytest.raises(SystemExit):
            load(tmp_path, "x")
