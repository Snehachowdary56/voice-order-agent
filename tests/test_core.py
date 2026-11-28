import json

import numpy as np
import pytest

from voiceorder import audio, guard, heldout, llm, rules
from voiceorder.agent import VoiceOrderAgent
from voiceorder.generate import make_dataset
from voiceorder.menu import MENU
from voiceorder.order import Line, exact_match, invented_items, merge, unit_scores
from voiceorder.textnorm import normalize, word_error_rate


def order(text):
    raw, unavailable = rules.parse(text)
    lines, _, dropped = guard.validate(raw)
    return lines, sorted(set(unavailable) | set(dropped))


# ---------- order scoring ----------

def test_merge_adds_identical_lines():
    lines = merge([Line("fries", "large", 1), Line("fries", "large", 2), Line("fries", "small", 1)])
    assert [ln.describe() for ln in lines] == ["3 x large fries", "1 x small fries"]


def test_unit_scores_give_partial_credit():
    gold = [Line("cheeseburger", None, 2)]
    pred = [Line("cheeseburger", None, 1)]
    p, r, f1 = unit_scores(pred, gold)
    assert (p, r) == (1.0, 0.5) and not exact_match(pred, gold)


def test_invented_items_counts_only_items_never_asked_for():
    gold = [Line("coke", "large", 1)]
    assert invented_items([Line("coke", "small", 1), Line("apple pie", None, 2)], gold) == 2


# ---------- text ----------

def test_normalize_handles_digits_and_punctuation():
    assert normalize("Two 10-piece nuggets, please!") == "two ten piece nuggets please"


def test_word_error_rate():
    assert word_error_rate("a large coke", "a large coke") == 0
    assert word_error_rate("a large coke", "a large code") == pytest.approx(1 / 3)


# ---------- rules parser ----------

def test_rules_basic_order():
    lines, un = order("hi can I get two cheeseburgers no pickles and a large coke please")
    assert [ln.describe() for ln in lines] == ["2 x cheeseburger (no pickles)", "1 x large coke"]
    assert un == []


def test_rules_defaults_and_off_menu():
    lines, un = order("a sprite and a pizza")
    assert [ln.describe() for ln in lines] == ["1 x medium sprite"]
    assert un == ["pizza"]


def test_rules_corrections():
    lines, _ = order("two small fries and a coke. Actually, make the fries large")
    assert Line("fries", "large", 2) in lines
    lines, _ = order("a cheeseburger and a sprite. Actually, no sprite")
    assert [ln.item for ln in lines] == ["cheeseburger"]


def test_rules_survive_small_asr_misspellings():
    lines, _ = order("can I get a chese burger and a large sprit")
    assert {ln.item for ln in lines} == {"cheeseburger", "sprite"}


def test_rules_quantity_not_swallowed_by_fuzzy_match():
    lines, _ = order("two double cheeseburgers, no mayo and no pickles please")
    assert lines == [Line("double cheeseburger", None, 2, frozenset({"no mayo", "no pickles"}))]


def test_rules_on_generated_dev_set():
    data = make_dataset(300, seed=7)
    hits = sum(exact_match(order(d["text"])[0], d["gold"]) for d in data)
    assert hits / len(data) > 0.97


# ---------- guardrails ----------

def test_guard_drops_items_not_on_menu_and_repairs_near_misses():
    lines, issues, unavailable = guard.validate([
        {"item": "cheese burgers", "size": None, "qty": 2, "mods": ["no pickle"]},
        {"item": "lobster roll", "qty": 1},
        {"item": "coke", "size": "extra large", "qty": 1},
    ])
    assert Line("cheeseburger", None, 2, frozenset({"no pickles"})) in lines
    assert unavailable == ["lobster roll"]
    assert Line("coke", "medium", 1) in lines and any("extra large" in i for i in issues)


def test_guard_rejects_modifiers_that_do_not_apply():
    lines, issues, _ = guard.validate([{"item": "fries", "size": "large", "qty": 1, "mods": ["no pickles"]}])
    assert lines == [Line("fries", "large", 1)] and issues


def test_confirmation_mentions_unavailable_items():
    msg = guard.confirmation([Line("coke", "large", 1)], ["pizza"])
    assert "don't have pizza" in msg and "1 x large coke" in msg


# ---------- LLM parser (with a fake model) ----------

def test_llm_prompt_contains_menu_and_examples():
    msgs = llm.build_messages("a coke")
    assert all(item in msgs[0]["content"] for item in MENU)
    assert msgs[-1] == {"role": "user", "content": "a coke"} and len(msgs) == 6


def test_llm_json_extraction_tolerates_extra_text():
    reply = 'Sure! {"items": [{"item": "coke", "size": "large", "qty": 1, "mods": []}], "unavailable": []} Done.'
    assert llm.extract_json(reply)["items"][0]["item"] == "coke"
    assert llm.extract_json("no json here") is None


def test_llm_hallucinated_item_is_blocked_by_guard():
    fake = lambda msgs: json.dumps({"items": [{"item": "coke", "size": "large", "qty": 1, "mods": []},
                                              {"item": "lobster roll", "size": None, "qty": 1, "mods": []}],
                                    "unavailable": []})
    agent = VoiceOrderAgent(parser="llm", generate=fake)
    res = agent.handle_text("a large coke")
    assert res.lines == [Line("coke", "large", 1)]
    assert "lobster roll" in res.unavailable


def test_llm_bad_json_gives_empty_order_not_a_crash():
    agent = VoiceOrderAgent(parser="llm", generate=lambda m: "I think they want food")
    res = agent.handle_text("a coke")
    assert res.lines == [] and not res.json_ok and "didn't catch" in res.reply


# ---------- audio ----------

def test_mix_at_snr_hits_the_target():
    rng = np.random.default_rng(0)
    t = np.arange(16000) / 16000
    speech = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    for snr in (20, 10, 5, 0):
        noise = audio.make_noise("wind", len(speech), rng)
        mixed, s, n = audio.mix_at_snr(speech, noise, snr, return_parts=True)
        assert abs(audio.measured_snr(s, n) - snr) < 0.01
        assert np.max(np.abs(mixed)) <= 0.95 + 1e-6


@pytest.mark.parametrize("kind", ["engine", "wind", "babble"])
def test_noise_generators(kind):
    rng = np.random.default_rng(1)
    others = [rng.standard_normal(5000).astype(np.float32) for _ in range(3)]
    x = audio.make_noise(kind, 8000, rng, others)
    assert x.shape == (8000,) and np.isfinite(x).all() and np.std(x) > 0


def test_wav_round_trip(tmp_path):
    x = (0.5 * np.sin(np.linspace(0, 100, 16000))).astype(np.float32)
    audio.write_wav(tmp_path / "a.wav", x)
    y = audio.read_wav(tmp_path / "a.wav")
    assert len(y) == len(x) and np.max(np.abs(y - x)) < 1e-3


# ---------- agent with a fake speech-to-text ----------

def test_agent_end_to_end_with_fake_asr_reports_timings():
    agent = VoiceOrderAgent(asr=lambda a: "two large fries and a coke", parser="rules")
    res = agent.handle_audio(np.zeros(16000, dtype=np.float32))
    assert [ln.describe() for ln in res.lines] == ["1 x medium coke", "2 x large fries"]
    assert set(res.timings_ms) == {"asr", "parse", "total"} and res.timings_ms["total"] >= 0


def test_heldout_set_loads_and_uses_menu_items():
    data = heldout.load()
    assert len(data) == 40
    assert all(ln.item in MENU for d in data for ln in d["gold"])
