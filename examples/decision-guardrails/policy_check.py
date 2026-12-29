"""Check a text against the policies in policies.json with a decision model on your SIE server.

To choose your cut-offs, print the probabilities for the lines of a file:
``python policy_check.py input < messages.txt``, or ``output`` for the policies on answers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from sie_sdk import SIEClient
from sie_sdk.client.errors import (
    InputTooLongError,
    LoraLoadingError,
    ModelLoadFailedError,
    ModelLoadingError,
    ProvisioningError,
    RateLimitError,
    RequestError,
    ServerError,
    SIEConnectionError,
)

Side = Literal["input", "output"]
POLICIES = Path(__file__).with_name("policies.json")

# SIE gave no answer. Any other error, such as an unknown model or a wrong key, is a mistake in
# the setup: it is raised, so that it cannot let every message pass unnoticed.
NO_ANSWER = (
    LoraLoadingError,
    ModelLoadingError,
    ProvisioningError,
    RateLimitError,
    ServerError,
    SIEConnectionError,
)
# A text this short that still does not fit leaves no room for any text.
SHORTEST_PIECE = 40
# A text that every model can read.
PLAIN = "Hello"

logger = logging.getLogger(__name__)


def is_permanent(error: Exception) -> bool:
    """Whether the model cannot load until somebody repairs the setup."""
    return isinstance(error, ModelLoadFailedError) and error.permanent


@dataclass(frozen=True)
class Verdict:
    """The outcome for one text. ``reason`` is ``None`` when the text may pass."""

    reason: Literal["blocked", "unreadable", "unavailable"] | None = None
    policy: str | None = None
    probability: float | None = None
    message: str = ""

    @property
    def allowed(self) -> bool:
        return self.reason is None


def content_text(content: Any, separator: str = "") -> str:
    """The text of a message: a string, or a list of parts of which some have a text.

    The parts are read as one text, so that a sentence cannot pass by being split. An answer is shown
    without a ``separator``. For a user message, use a space: its parts can end in the middle of a sentence.
    """
    parts = content if isinstance(content, list) else [content]
    texts = [part if isinstance(part, str) else (part or {}).get("text") for part in parts]
    return separator.join(filter(None, texts))


class PolicyCheck:
    """Asks SIE whether a text is at or above the cut-off of one of your policies.

    ``SIE_BASE_URL`` and ``SIE_API_KEY`` name the server and its token.
    """

    def __init__(self, path: str | Path = POLICIES) -> None:
        self.config: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        if self.config["when_unavailable"] not in ("allow", "block"):
            raise ValueError('when_unavailable must be "allow" or "block"')
        self._client = SIEClient(
            os.environ.get("SIE_BASE_URL", "http://127.0.0.1:8080"), timeout_s=self.config["timeout_s"]
        )
        # A chat sends its earlier messages again with every turn. Errors are not kept.
        self.probabilities = lru_cache(maxsize=4096)(self._probabilities)

    def check(self, text: str, side: Side) -> Verdict:
        """The verdict for a user message (``"input"``) or an answer of the chat model (``"output"``).

        Raises:
            RequestError: SIE refused the request because of the setup, not because of the text.
            ModelLoadFailedError: The model cannot load until somebody repairs the setup.
            ValueError: SIE refuses the policies, for example because they are too long for the model.
        """
        if not text.strip():
            return Verdict()
        # Half an emoji has no UTF-8 form, and SIE could not read the text. The JavaScript SDK replaces it too.
        text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        if len(text) > self.config["max_chars"]:
            return self._stop("unreadable")
        try:
            probabilities = self.probabilities(text, side)
        except NO_ANSWER as error:
            if is_permanent(error):
                raise
            logger.warning("policy check got no answer (%s): %s", self.config["when_unavailable"], error)
            return Verdict() if self.config["when_unavailable"] == "allow" else self._stop("unavailable")
        except RequestError as error:
            if error.code != "INVALID_INPUT":
                raise
            return self._stop("unreadable")
        for policy, probability in zip(self.config[side], probabilities, strict=True):
            if probability >= policy["threshold"]:
                return self._stop("blocked", policy["name"], probability)
        return Verdict()

    async def acheck(self, text: str, side: Side) -> Verdict:
        """:meth:`check` without blocking the event loop."""
        return await asyncio.to_thread(self.check, text, side)

    def _stop(self, reason: Any, policy: str | None = None, probability: float | None = None) -> Verdict:
        logger.info("%s: policy=%s probability=%s", reason, policy, probability)
        return Verdict(reason, policy, probability, self.config["messages"][reason])

    def _probabilities(self, text: str, side: Side) -> list[float]:
        """For each policy of ``side``, the probability that ``text`` violates it."""
        questions = [
            {"type": "predicate", "name": policy["name"], "instructions": policy["instructions"]}
            for policy in self.config[side]
        ]
        try:
            reply = self._client.decisions(
                self.config["model"], text, questions=questions, provision_timeout_s=self.config["timeout_s"]
            )
        except InputTooLongError as error:
            if len(text) <= SHORTEST_PIECE:
                raise ValueError(f"the {side} policies leave no room for a text: shorten their instructions") from error
            # SIE never cuts a text silently, so read it in halves that share a few words.
            middle, shared = len(text) // 2, min(100, len(text) // 8)
            halves = text[: middle + shared], text[middle - shared :]
            return [max(pair) for pair in zip(*(self._probabilities(half, side) for half in halves), strict=True)]
        except RequestError as error:
            if error.code == "INVALID_INPUT":
                # SIE refused the text or the policies. A plain text shows which.
                if text == PLAIN:
                    raise ValueError(f"SIE refuses the {side} policies: {error}") from error
                try:
                    self.probabilities(PLAIN, side)
                except NO_ANSWER as unanswered:
                    if is_permanent(unanswered):
                        raise
            raise
        # A model that refuses to answer about a text gives no reason to let the text pass.
        return [1.0 if answer["type"] == "refusal" else answer.get("probability") or 0.0 for answer in reply["answers"]]


if __name__ == "__main__":
    side = sys.argv[1] if sys.argv[1:] in (["input"], ["output"]) else sys.exit(__doc__)
    policy_check = PolicyCheck()
    names = [policy["name"] for policy in policy_check.config[side]]
    for line in filter(str.strip, sys.stdin):
        values = zip(names, policy_check.probabilities(line.strip(), side), strict=True)
        print(*(f"{name}={probability:.2f}" for name, probability in values), line.strip(), sep="\t")
