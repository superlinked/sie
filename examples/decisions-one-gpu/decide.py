"""Ask one question of one model, set the limits for two models, and decide messages with both.

    uv run decide.py ask "I will find you and break your legs."
    uv run decide.py fit data/earlier.jsonl
    uv run decide.py flag data/new.jsonl
    uv run decide.py check labelled.jsonl

policy.yaml holds the policy and the two models. SIE_API_KEY is the key of both servers.
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import yaml
from sie_sdk import SIEClient, SIEError
from sie_sdk.cascade import cascade_decisions, fit_second_look

HERE = Path(__file__).parent
LIMITS = HERE / "limits.json"
FIRST_START_S = 3600  # The first request to a server downloads the weights and loads them.
# For one attempt, and for all retries together. A message can wait about three times as long.
READER_ANSWER_S = 5


def connect(server: dict[str, str], *, required: bool = True, **limits: float) -> SIEClient:
    if not os.environ.get("SIE_API_KEY"):
        raise SystemExit("Set SIE_API_KEY to the key that the servers were started with.")
    if not server["url"].startswith(("http://", "https://")):
        raise SystemExit(f"The url of {server['model']} in policy.yaml must start with http:// or https://.")
    client = SIEClient(server["url"], api_key=os.environ["SIE_API_KEY"], **limits)
    if required:
        # Stop at once when the server is down or refuses the key. A decision would wait for FIRST_START_S.
        try:
            client.list_models()
        except SIEError as error:
            raise SystemExit(f"No server for {server['model']}: {error}") from None
    return client


def read_policy(*needed: str) -> dict[str, Any]:
    try:
        policy = yaml.safe_load((HERE / "policy.yaml").read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise SystemExit(f"policy.yaml is not valid YAML. A rule with a colon needs quotes.\n{error}") from None
    missing = [key for key in needed if not (policy or {}).get(key)]
    if missing:
        raise SystemExit(f"policy.yaml needs {' and '.join(missing)}.")
    return policy


def ask(policy: dict[str, Any], text: str, rule: str | None) -> None:
    rule = rule or policy["rule"]
    reader = connect(policy["reader"])
    start = time.perf_counter()
    try:
        reply = reader.decisions(
            policy["reader"]["model"],
            text,
            questions=[{"type": "predicate", "instructions": rule}],
            provision_timeout_s=3 * FIRST_START_S,  # The reader's weights are large, and some lines are slow.
        )
    except SIEError as error:
        raise SystemExit(f"No answer: {error}") from None
    [answer] = reply["answers"]
    print(rule)
    print(f"Probability of yes: {answer['probability']:.3f}" if "probability" in answer else "The reader declined.")
    print(f"Answered in {time.perf_counter() - start:.2f} s")


def read(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8-sig").rstrip().split("\n")
    except (OSError, UnicodeError) as error:
        raise SystemExit(f"Cannot read the messages: {error}") from None
    messages = []
    for number, line in enumerate(lines, 1):
        try:
            message = json.loads(line)
            has_text = bool(message["text"].strip())
        except (ValueError, TypeError, KeyError, AttributeError):
            has_text = False
        if not has_text:
            raise SystemExit(f'Line {number} of {path} is not {{"text": "..."}} with a text in it.')
        messages.append(message)
    return messages


def check_can_write(path: Path) -> None:
    """Fail before the models read the messages, not after."""
    if not os.access(path if path.exists() else path.parent, os.W_OK):
        raise SystemExit(f"Cannot write {path}.")


def both(
    policy: dict[str, Any], messages: list[dict[str, Any]], routing: dict[str, Any], reader: SIEClient, **options: Any
) -> list[dict[str, Any]]:
    start = time.perf_counter()
    try:
        outcome = cascade_decisions(
            connect(policy["classifier"]),
            [{"input": message["text"]} for message in messages],
            questions={policy["name"]: {"instructions": policy["rule"], **routing}},
            first_model=policy["classifier"]["model"],
            second_model=policy["reader"]["model"],
            second_client=reader,
            provision_timeout_s=FIRST_START_S,
            max_concurrency=32,
            **options,
        )
    except SIEError as error:
        raise SystemExit(f"No decisions: {error}") from None
    seconds, reads = time.perf_counter() - start, outcome["second"]["calls"]
    print(f"{len(messages)} messages in {seconds:.1f} s, {reads} sent to the reader")
    return [result[policy["name"]] for result in outcome["results"]]


def fit(policy: dict[str, Any], path: Path) -> None:
    messages, reads, flags = read(path), policy.get("read_share"), policy.get("flag_share")
    if not (isinstance(reads, float) and isinstance(flags, float) and 0 < flags < reads < 1):
        raise SystemExit("policy.yaml needs shares between 0 and 1, like 0.08, with read_share above flag_share.")
    if flags * len(messages) < 1:
        raise SystemExit(f"flag_share={flags} of {len(messages)} messages is less than one. Use more messages.")
    check_can_write(LIMITS)
    # This band sends every message to the reader.
    answers = both(policy, messages, {"band": (0, 1)}, connect(policy["reader"]))
    # A message that one of the two could not score sets no limit.
    scored = [
        (answer["first_probability"], answer["answer"]["probability"])
        for answer in answers
        if "first_probability" in answer and "probability" in answer.get("answer", {})
    ]
    first, second = zip(*scored, strict=True) if scored else ((), ())
    try:
        look = fit_second_look(first, second, read_share=reads, flag_share=flags)
    except ValueError as error:
        raise SystemExit(f"No limits from {len(scored)} scored messages: {error}") from None
    LIMITS.write_text(json.dumps({"policy": policy, "look": look}, indent=2) + "\n", encoding="utf-8")
    print(f"Limits from {len(scored)} messages in {LIMITS.name}")


def fitted(policy: dict[str, Any]) -> dict[str, Any]:
    if not LIMITS.exists():
        raise SystemExit(f"There is no {LIMITS.name} yet. Run fit first.")
    limits = json.loads(LIMITS.read_text(encoding="utf-8"))
    if limits["policy"] != policy:
        raise SystemExit(f"policy.yaml changed after {LIMITS.name} was written. Run fit again.")
    return limits["look"]


def on_lines(rows: list[bool]) -> str:
    lines = [str(line) for line, row in enumerate(rows, 1) if row]
    return f"{len(lines)}, on line {', '.join(lines[:10] + ['…'] * (len(lines) > 10)) or '-'}"


def no_second_look(answer: dict[str, Any]) -> str | None:
    """Why the reader did not score a message that was sent to it."""
    if "second_error" in answer:
        return answer["second_error"]["code"]
    kind = answer["answer"]["type"]
    return None if kind == "predicate" else kind


def flag(policy: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    look, messages, decisions = fitted(policy), read(path), path.with_suffix(".decisions.jsonl")
    check_can_write(decisions)
    logging.getLogger("sie_sdk").setLevel(logging.ERROR)  # One line at the end replaces a warning per retry.
    answers = both(
        policy,
        messages,
        look,
        connect(policy["reader"], required=False, timeout_s=READER_ANSWER_S),
        on_second_error="first",
        second_options={"provision_timeout_s": READER_ANSWER_S},
    )
    decisions.write_text("".join(json.dumps(answer) + "\n" for answer in answers), encoding="utf-8")
    print(f"Flagged {on_lines([answer.get('flagged', False) for answer in answers])}")
    alone = [why for answer in answers if "flagged" in answer and (why := no_second_look(answer))]
    if alone:
        print(f"No second look for {len(alone)} ({', '.join(sorted(set(alone)))}): the classifier decided them alone")
    undecided = ["flagged" not in answer for answer in answers]
    if any(undecided):
        print(f"Not decided, because neither model scored them: {on_lines(undecided)}")
    print(f"Every decision in {decisions}")
    return answers


def check(policy: dict[str, Any], path: Path) -> None:
    """Decide labelled messages, and compare both scores with the classifier on its own."""
    messages, limit = read(path), fitted(policy)["combine"]["first_limit"]
    if not all("label" in message for message in messages):
        raise SystemExit(f"Every message in {path} needs a label.")
    labels = [message["label"] == policy["name"] for message in messages]
    answers = flag(policy, path)
    print(f"{sum(labels)} of {len(labels)} messages are labelled {policy['name']}")
    for way, flags in (
        ("Both scores", [answer.get("flagged", False) for answer in answers]),
        ("Classifier alone", [answer.get("first_probability", 0) > limit for answer in answers]),
    ):
        right = sum(label and flagged for label, flagged in zip(labels, flags, strict=True))
        print(f"{way}: {sum(flags)} flagged, {right} of them right")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    asking = commands.add_parser("ask", help="ask the reader about one message")
    asking.add_argument("text")
    asking.add_argument("--rule", help="a yes-or-no question instead of the rule in policy.yaml")
    for name, text in (
        ("fit", "set the limits on earlier messages"),
        ("flag", "decide new messages"),
        ("check", "decide labelled messages and compare with the classifier alone"),
    ):
        commands.add_parser(name, help=text).add_argument("messages", type=Path, help='JSON lines of {"text": "..."}')
    args = parser.parse_args()
    if args.command == "ask":
        ask(read_policy("reader", *([] if args.rule else ["rule"])), args.text, args.rule)
    else:
        policy = read_policy("name", "rule", "classifier", "reader")
        {"fit": fit, "flag": flag, "check": check}[args.command](policy, args.messages)


if __name__ == "__main__":
    main()
