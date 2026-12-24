import json

import numpy as np
import pytest

from adaptive_bkt.bkt import BKTParams
from adaptive_bkt.engine import AdaptiveEngine
from adaptive_bkt.items import item_p_correct
from adaptive_bkt.policy import AdaptivePolicy, FixedSequencePolicy, PolicyConfig, StudentState


@pytest.fixture
def fparams(graph):
    return {s: BKTParams(0.2, 0.2, 0.2, 0.1) for s in graph.skills}


@pytest.fixture
def policy(graph, ibs, fparams):
    return AdaptivePolicy(graph, ibs, fparams, PolicyConfig())


@pytest.fixture
def engine(graph, bank, fparams):
    return AdaptiveEngine(graph, bank, fparams)


def test_config_validation():
    with pytest.raises(ValueError):
        PolicyConfig(mastery_threshold=0.3)
    with pytest.raises(ValueError):
        PolicyConfig(target_success=1.0)
    with pytest.raises(ValueError):
        PolicyConfig(review_interval=0)


def test_new_state_uses_prior(fparams):
    st = StudentState.new("s", fparams)
    assert all(v == 0.2 for v in st.p_known.values())


def test_first_item_is_root_skill(policy, fparams, graph):
    sel = policy.select(StudentState.new("s", fparams))
    assert graph.prereqs[sel["skill"]] == []
    assert sel["reason"] == "frontier"


def test_locked_skill_never_selected_before_prereqs(policy, fparams, graph):
    st = StudentState.new("s", fparams)
    for _ in range(30):
        sel = policy.select(st)
        mastered = st.mastered(0.95)
        if sel["reason"] == "frontier":
            assert graph.is_unlocked(sel["skill"], mastered)
        st.record(sel["item"], False, fparams[sel["skill"]])


def test_item_closest_to_target(policy, fparams, ibs):
    st = StudentState.new("s", fparams)
    it = policy.choose_item(st, "frac_meaning")
    gaps = [abs(item_p_correct(fparams["frac_meaning"], 0.2, i.difficulty) - 0.7) for i in ibs["frac_meaning"]]
    assert abs(item_p_correct(fparams["frac_meaning"], 0.2, it.difficulty) - 0.7) == pytest.approx(min(gaps))


def test_higher_mastery_gets_harder_items(policy, fparams):
    lo = StudentState.new("a", fparams)
    hi = StudentState.new("b", fparams)
    hi.p_known["frac_meaning"] = 0.9
    lo.p_known["frac_meaning"] = 0.3
    assert policy.choose_item(hi, "frac_meaning").difficulty >= policy.choose_item(lo, "frac_meaning").difficulty


def test_avoids_recent_items(policy, fparams):
    st = StudentState.new("s", fparams)
    first = policy.choose_item(st, "frac_meaning")
    st.recent_items.append(first.item_id)
    assert policy.choose_item(st, "frac_meaning").item_id != first.item_id


def test_mastered_skill_moves_frontier(policy, fparams):
    st = StudentState.new("s", fparams)
    st.p_known["frac_meaning"] = 0.99
    st.p_known["dec_place_value"] = 0.99
    for s in ("frac_meaning", "dec_place_value"):
        st.last_seen[s] = 0
    sel = policy.select(st)
    assert sel["skill"] not in ("frac_meaning", "dec_place_value")


def test_spaced_review_triggers(policy, fparams):
    st = StudentState.new("s", fparams)
    st.p_known["frac_meaning"] = 0.99
    st.last_seen["frac_meaning"] = 0
    st.step = 40
    sel = policy.select(st)
    assert sel["reason"] == "spaced_review" and sel["skill"] == "frac_meaning"
    assert st.last_review_step == 40


def test_review_rate_limited(policy, fparams):
    st = StudentState.new("s", fparams)
    st.p_known["frac_meaning"] = 0.99
    st.last_seen["frac_meaning"] = 0
    st.step = 40
    st.last_review_step = 38
    assert policy.select(st)["reason"] != "spaced_review"


def test_no_review_when_recent(policy, fparams):
    st = StudentState.new("s", fparams)
    st.p_known["frac_meaning"] = 0.99
    st.last_seen["frac_meaning"] = 35
    st.step = 40
    assert policy.review_candidate(st) is None


def test_rotate_when_stuck(policy, fparams):
    st = StudentState.new("s", fparams)
    st.streak_attempts["frac_meaning"] = 50
    st.streak_attempts["dec_place_value"] = 50
    st.last_seen["frac_meaning"] = 5
    st.last_seen["dec_place_value"] = 3
    choice = policy.choose_skill(st)
    assert choice["reason"] == "rotate_stuck" and choice["skill"] == "dec_place_value"
    assert st.streak_attempts["dec_place_value"] == 0


def test_stuck_skill_skipped_for_fresh(policy, fparams):
    st = StudentState.new("s", fparams)
    st.streak_attempts["frac_meaning"] = 50
    assert policy.choose_skill(st)["skill"] == "dec_place_value"


def test_all_mastered_review(policy, fparams, graph):
    st = StudentState.new("s", fparams)
    for s in graph.skills:
        st.p_known[s] = 0.99
        st.last_seen[s] = 0
    st.step = 3
    assert policy.select(st)["reason"] == "all_mastered_review"


def test_predicted_success_reported(policy, fparams):
    sel = policy.select(StudentState.new("s", fparams))
    assert 0 < sel["predicted_success"] < 1


def test_record_updates_state(fparams, ibs):
    st = StudentState.new("s", fparams)
    it = ibs["frac_meaning"][0]
    st.record(it, True, fparams["frac_meaning"])
    assert st.step == 1 and st.attempts["frac_meaning"] == 1 and st.correct["frac_meaning"] == 1
    assert st.p_known["frac_meaning"] > 0.2
    assert st.history[0]["item_id"] == it.item_id


def test_record_without_item_difficulty_is_plain_bkt(fparams, ibs):
    from adaptive_bkt.bkt import BKTModel
    st = StudentState.new("s", fparams)
    it = ibs["frac_meaning"][-1]
    after = st.record(it, True, fparams["frac_meaning"], use_item_difficulty=False)
    assert after == pytest.approx(BKTModel(fparams["frac_meaning"]).update(0.2, True))


def test_recent_items_capped(fparams, ibs):
    st = StudentState.new("s", fparams)
    for i in range(30):
        st.record(ibs["frac_meaning"][i % 12], True, fparams["frac_meaning"])
    assert len(st.recent_items) == 20


def test_fixed_sequence_order(graph, ibs, fparams):
    pol = FixedSequencePolicy(graph, ibs, block=3)
    st = StudentState.new("s", fparams)
    skills = []
    for _ in range(3 * len(graph.skills)):
        sel = pol.select(st)
        skills.append(sel["skill"])
        st.record(sel["item"], True, fparams[sel["skill"]])
    assert skills[:3] == [graph.skills[0]] * 3
    assert skills[3] == graph.skills[1]


def test_fixed_sequence_cycles(graph, ibs, fparams):
    pol = FixedSequencePolicy(graph, ibs, block=2)
    st = StudentState.new("s", fparams)
    st.step = len(pol.sequence)
    assert pol.select(st)["item"] == pol.sequence[0]


def test_fixed_sequence_bad_block(graph, ibs):
    with pytest.raises(ValueError):
        FixedSequencePolicy(graph, ibs, block=0)


# ---------------- engine -----------------
def test_engine_missing_params(graph, bank):
    with pytest.raises(ValueError):
        AdaptiveEngine(graph, bank, {})


def test_engine_missing_items(graph, bank, fparams):
    with pytest.raises(ValueError):
        AdaptiveEngine(graph, [b for b in bank if b.skill != "pct_change"], fparams)


def test_engine_next_item_fields(engine):
    out = engine.next_item("alice")
    assert {"item_id", "skill", "skill_name", "difficulty", "reason", "predicted_success"} <= set(out)


def test_engine_update_unknown_item(engine):
    with pytest.raises(KeyError):
        engine.update("alice", "nope", True)


def test_engine_update_flags_mastery(engine):
    out = None
    for _ in range(15):
        nx = engine.next_item("bob")
        out = engine.update("bob", nx["item_id"], True)
        if out["newly_mastered"]:
            break
    assert out["newly_mastered"] and out["mastered"]


def test_engine_students_isolated(engine):
    nx = engine.next_item("a")
    engine.update("a", nx["item_id"], True)
    assert engine.state("b").step == 0


def test_engine_report_structure(engine, graph):
    rep = engine.report("carol")
    assert rep["n_skills"] == 12 and rep["items_attempted"] == 0
    statuses = {s["skill"]: s["status"] for s in rep["skills"]}
    assert statuses["frac_meaning"] == "in_progress"
    assert statuses["pct_change"] == "locked"
    assert json.dumps(rep)


def test_engine_report_accuracy(engine):
    nx = engine.next_item("dan")
    engine.update("dan", nx["item_id"], True)
    nx2 = engine.next_item("dan")
    engine.update("dan", nx2["item_id"], False)
    rep = engine.report("dan")
    tried = [s for s in rep["skills"] if s["attempts"]]
    assert sum(s["attempts"] for s in tried) == 2


def test_engine_save_report(engine, tmp_path):
    p = engine.save_report("erin", tmp_path / "r" / "erin.json")
    assert json.loads(p.read_text())["student_id"] == "erin"


def test_engine_full_session_reaches_mastery(engine, graph):
    # an always-correct student should master everything
    for _ in range(300):
        nx = engine.next_item("ace")
        engine.update("ace", nx["item_id"], True)
    assert engine.report("ace")["n_mastered"] == len(graph.skills)


def test_engine_always_wrong_no_mastery(engine):
    for _ in range(60):
        nx = engine.next_item("zed")
        engine.update("zed", nx["item_id"], False)
    assert engine.report("zed")["n_mastered"] == 0
