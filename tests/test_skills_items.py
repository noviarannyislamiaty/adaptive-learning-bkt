import numpy as np
import pytest

from adaptive_bkt.bkt import BKTParams
from adaptive_bkt.items import Item, build_item_bank, index_items, item_guess_slip, item_p_correct
from adaptive_bkt.skills import SkillGraph, default_skill_graph


def test_default_graph_has_12_skills(graph):
    assert len(graph.skills) == 12


def test_topological_order_respects_prereqs(graph):
    order = graph.skills
    for s in order:
        for p in graph.prereqs[s]:
            assert order.index(p) < order.index(s)


def test_roots(graph):
    roots = [s for s in graph.skills if not graph.prereqs[s]]
    assert set(roots) == {"frac_meaning", "dec_place_value"}


def test_cycle_detected():
    with pytest.raises(ValueError, match="cycle"):
        SkillGraph({"a": "A", "b": "B"}, {"a": ["b"], "b": ["a"]})


def test_self_loop_rejected():
    with pytest.raises(ValueError):
        SkillGraph({"a": "A"}, {"a": ["a"]})


def test_unknown_prereq_rejected():
    with pytest.raises(ValueError):
        SkillGraph({"a": "A"}, {"a": ["zzz"]})


def test_unknown_skill_in_prereqs_rejected():
    with pytest.raises(ValueError):
        SkillGraph({"a": "A"}, {"q": ["a"]})


def test_ancestors(graph):
    anc = graph.ancestors("pct_change")
    assert {"frac_meaning", "dec_place_value", "pct_meaning", "frac_to_dec"} <= anc
    assert "frac_compare" not in anc


def test_depth(graph):
    assert graph.depth("frac_meaning") == 0
    assert graph.depth("frac_equiv") == 1
    assert graph.depth("pct_change") > graph.depth("pct_meaning")


def test_unlocked_initial(graph):
    assert set(graph.unlocked([])) == {"frac_meaning", "dec_place_value"}


def test_unlocked_after_mastery(graph):
    u = graph.unlocked(["frac_meaning"])
    assert {"frac_equiv", "frac_add_like", "frac_multiply"} <= set(u)
    assert "frac_meaning" not in u


def test_multi_prereq_requires_all(graph):
    assert not graph.is_unlocked("frac_to_dec", ["frac_meaning", "frac_equiv"])
    assert graph.is_unlocked("frac_to_dec", ["frac_equiv", "dec_place_value"])


def test_unlocked_all_mastered_empty(graph):
    assert graph.unlocked(graph.skills) == []


def test_graph_dict_roundtrip(graph):
    g2 = SkillGraph.from_dict(graph.to_dict())
    assert g2.skills == graph.skills
    assert g2.prereqs == graph.prereqs


def test_topo_index(graph):
    assert graph.topo_index(graph.skills[0]) == 0


def test_bank_size(graph, bank):
    assert len(bank) == 12 * len(graph.skills)


def test_item_ids_unique(bank):
    ids = [b.item_id for b in bank]
    assert len(ids) == len(set(ids))


def test_bank_deterministic(graph):
    assert build_item_bank(graph, seed=3) == build_item_bank(graph, seed=3)


def test_difficulty_range(bank):
    assert all(-1.5 <= b.difficulty <= 1.5 for b in bank)


def test_index_items(ibs, graph):
    assert set(ibs) == set(graph.skills)
    assert all(len(v) == 12 for v in ibs.values())


def test_harder_item_lower_success():
    p = BKTParams(0.3, 0.2, 0.2, 0.1)
    assert item_p_correct(p, 0.5, 1.0) < item_p_correct(p, 0.5, 0.0) < item_p_correct(p, 0.5, -1.0)


def test_zero_difficulty_is_plain_bkt():
    p = BKTParams(0.3, 0.2, 0.2, 0.1)
    assert item_guess_slip(p, 0.0) == pytest.approx((0.2, 0.1))


def test_item_guess_slip_clipped():
    g, s = item_guess_slip(BKTParams(0.3, 0.2, 0.3, 0.3), 10.0)
    assert g >= 0.005 and s <= 0.45


def test_item_is_frozen():
    it = Item("x", "s", 0.0)
    with pytest.raises(Exception):
        it.difficulty = 1.0
