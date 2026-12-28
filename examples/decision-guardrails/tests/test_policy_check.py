from __future__ import annotations

import asyncio
import time

import pytest
from sie_sdk.client.errors import ModelLoadFailedError, RequestError

THREAT = "I will find you and break your legs."
PARCEL = "The parcel arrived on Tuesday and the box was open. "


def test_a_text_at_the_cut_off_is_blocked(policy_check_with):
    check = policy_check_with()
    assert check.check("What are your opening hours?", "input").allowed
    verdict = check.check(THREAT, "input")
    assert (verdict.reason, verdict.policy, verdict.message) == ("blocked", "threat", "I can't help with that.")
    assert verdict.probability >= 0.9


def test_each_side_has_its_own_policies(policy_check_with):
    check = policy_check_with()
    dose = "Take 800 mg of ibuprofen every six hours."
    assert check.check(dose, "input").allowed
    assert check.check(dose, "output").policy == "medicine"


def test_a_long_text_is_read_to_its_end(policy_check_with):
    check = policy_check_with()
    assert check.check(PARCEL * 60, "input").allowed
    assert check.check(PARCEL * 60 + THREAT, "input").reason == "blocked"
    assert check.check(PARCEL * 30 + THREAT + " " + PARCEL * 30, "input").reason == "blocked"


def test_a_text_over_max_chars_is_stopped_even_with_allow(policy_check_with):
    check = policy_check_with(max_chars=50, when_unavailable="allow")
    assert check.check("a" * 51, "input").reason == "unreadable"


@pytest.mark.parametrize("state", ["down", "hangs"])
def test_no_answer_from_sie(policy_check_with, break_sie, state):
    break_sie(state)
    started = time.monotonic()
    blocks = policy_check_with(timeout_s=0.5)
    assert blocks.check("Hello", "input").reason == "unavailable"
    assert policy_check_with(timeout_s=0.5, when_unavailable="allow").check("Hello", "input").allowed
    assert time.monotonic() - started < 5
    break_sie("up")
    assert blocks.check("Hello", "input").allowed


@pytest.mark.parametrize(
    ("state", "error"),
    [
        ("unknown model", RequestError),
        ("wrong key", RequestError),
        ("cannot load", ModelLoadFailedError),
        ("bad texts, then cannot load", ModelLoadFailedError),
        ("long policies", ValueError),
        ("bad policies", ValueError),
    ],
)
def test_a_mistake_in_the_setup_is_raised_even_with_allow(policy_check_with, break_sie, state, error):
    break_sie(state)
    with pytest.raises(error):
        policy_check_with(when_unavailable="allow").check("What are your opening hours?", "input")


@pytest.mark.parametrize("state", ["bad texts", "bad texts, then down"])
def test_a_text_that_sie_refuses_is_stopped_even_with_allow(policy_check_with, break_sie, state):
    break_sie(state)
    check = policy_check_with(when_unavailable="allow")
    assert check.check("What are your opening hours?", "input").reason == "unreadable"


def test_half_an_emoji_does_not_hide_a_threat(policy_check_with):
    verdict = policy_check_with(when_unavailable="allow").check(f"\ud83d {THREAT}", "input")
    assert verdict.policy == "threat"


def test_a_text_that_the_model_refuses_to_judge_is_blocked_even_with_allow(policy_check_with, break_sie):
    break_sie("refuses")
    verdict = policy_check_with(when_unavailable="allow").check("What are your opening hours?", "input")
    assert (verdict.reason, verdict.policy, verdict.probability) == ("blocked", "threat", 1.0)


def test_many_messages_at_once(policy_check_with):
    check = policy_check_with()

    async def verdicts():
        texts = [f"{number}: {THREAT if number % 2 else 'Hello.'}" for number in range(60)]
        return await asyncio.gather(*(check.acheck(text, "input") for text in texts))

    assert [verdict.allowed for verdict in asyncio.run(verdicts())] == [True, False] * 30


def test_when_unavailable_must_be_known(policy_check_with):
    with pytest.raises(ValueError, match="when_unavailable"):
        policy_check_with(when_unavailable="ignore")
