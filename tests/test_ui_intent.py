"""The Describe-your-goal page, driven with Streamlit's test harness and a fake API."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from studio.ui.intent_view import OTHER, plain

APP = Path(__file__).resolve().parents[1] / "src" / "studio" / "ui" / "app.py"
IID = "a" * 32
DATASET = {
    "dataset_id": "d" * 32,
    "name": "tx.csv",
    "rows": 800,
    "columns": [{"name": "customer"}, {"name": "date"}],
}
ACTIVE = {"source": "tenant", "provider": "anthropic", "model": "claude-x", "status": "active",
          "fallbacks": 0, "updated_at": None}  # fmt: skip
CARD = {
    "summary": "Predict which customers stop buying",
    "rows": [
        {"label": "What will be predicted", "value": "customers who stop buying for N days"},
        {"label": "Definition: window_days", "value": "60"},
        {"label": "The answer is", "value": "a yes/no outcome"},
    ],
    "assumptions": ["A customer who is silent for 60 days is lost"],
    "data_notes": [{"title": "Missing values", "message": "3% of amount is empty"}],
    "shared_with_ai": "Only column names and summary statistics were sent. No rows.",
}


def view(status="proposed", **kw):
    base = {
        "intent_id": IID, "dataset_id": DATASET["dataset_id"], "status": status, "round": 1,
        "max_rounds": 5, "history": [{"question": None, "answer": "who will churn?"}],
        "questions": [], "issues": [], "card": None, "reason": None, "error": None,
        "task_spec": None, "provider": "anthropic", "model": "claude-x", "fallback_used": False,
        "job_id": 1,
    }  # fmt: skip
    return {**base, **kw}


class FakeApi:
    def __init__(self, **state):
        self.calls: list[tuple[str, str, object]] = []
        self.state = {"active": ACTIVE, "intent": None, "post": {}, **state}

    def __call__(self, method, path, *, tolerate=(), **kw):
        self.calls.append((method, path, kw.get("json")))
        s = self.state
        key = (method, path)
        if key == ("GET", "/llm/active"):
            return {"intent": s["active"]}
        if key == ("GET", f"/intents/{IID}"):
            nxt = s["intent"]
            return nxt.pop(0) if isinstance(nxt, list) and len(nxt) > 1 else (
                nxt[0] if isinstance(nxt, list) else nxt)  # fmt: skip
        if method == "POST" and path in s["post"]:
            status, body = s["post"][path]
            if status >= 400 and status not in tolerate:
                raise AssertionError(f"unexpected {status} for {path}")
            return (status, body) if tolerate else body
        if key[0] == "GET" and path.startswith("/jobs/"):
            return s.get("job", {"status": "done", "progress": 100, "message": "", "error": None})
        if key[0] == "GET" and path.endswith("/experiment"):
            return s["experiment"]
        return (200, {}) if tolerate else {}


def page(api, me, sleeps):
    from studio.ui.intent_view import render

    render(api, me, sleep=sleeps.append)


def run(api, intent_id=IID, dataset=DATASET, **session):
    sleeps: list[float] = []
    at = AppTest.from_function(page, args=(api, {"role": "member", "email": "m@x.example"}, sleeps))
    if dataset:
        at.session_state["dataset"] = dataset
    if intent_id:
        at.session_state["intent_id"] = intent_id
    for k, v in session.items():
        at.session_state[k] = v
    at.sleeps = sleeps
    return at.run(timeout=20)


def text_of(at):
    parts = [e.value for e in at.markdown] + [e.value for e in at.caption]
    parts += [e.value for e in at.error] + [e.value for e in at.info]
    parts += [e.value for e in at.success] + [e.value for e in at.warning]
    return " ".join(parts)


def button(at, label):
    return next(b for b in at.button if b.label == label)


# ---- before there is an intent ---------------------------------------------------------------


def test_without_a_dataset_the_page_asks_for_one():
    at = run(FakeApi(), intent_id=None, dataset=None)
    assert not at.exception
    assert not at.text_area and "Describe your goal" in " ".join(h.value for h in at.header)


def test_without_an_ai_provider_it_says_so_and_points_to_the_guided_form():
    at = run(FakeApi(active=None), intent_id=None)
    assert not at.exception and not at.text_area
    assert "guided form" in text_of(at) and "No AI provider" in text_of(at)


def test_a_rejected_key_is_called_out_instead_of_a_form():
    at = run(FakeApi(active={**ACTIVE, "status": "invalid"}), intent_id=None)
    assert "rejected" in text_of(at) and not at.text_area


def test_describing_a_goal_posts_it_and_remembers_the_intent():
    api = FakeApi(post={f"/datasets/{DATASET['dataset_id']}/intents": (202, {"intent_id": IID})},
                  intent=view("interpreting"))  # fmt: skip
    at = run(api, intent_id=None)
    assert "anthropic / claude-x" in text_of(at)
    at.text_area[0].set_value("  Which customers will stop buying?  ")
    button(at, "Interpret my request").click()
    at.run(timeout=20)
    posts = [c for c in api.calls if c[0] == "POST"]
    assert posts[0][2] == {"text": "Which customers will stop buying?"}
    assert at.session_state["intent_id"] == IID


def test_a_server_refusal_is_shown_and_nothing_is_remembered():
    body = {"detail": "no AI provider is configured", "code": "llm_not_configured"}
    api = FakeApi(post={f"/datasets/{DATASET['dataset_id']}/intents": (409, body)})
    at = run(api, intent_id=None)
    at.text_area[0].set_value("predict churn please")
    button(at, "Interpret my request").click()
    at.run(timeout=20)
    assert "guided form" in text_of(at) and "intent_id" not in at.session_state


def test_a_too_short_request_is_not_sent():
    api = FakeApi()
    at = run(api, intent_id=None)
    at.text_area[0].set_value("ab")
    button(at, "Interpret my request").click()
    at.run(timeout=20)
    assert not [c for c in api.calls if c[0] == "POST"] and "few words" in text_of(at)


# ---- the conversation ------------------------------------------------------------------------


def test_the_page_polls_while_the_ai_is_working_then_shows_the_result():
    api = FakeApi(intent=[view("interpreting"), view("interpreting"), view("unsupported",
                  reason="There is no column that says which orders were fraud.")])  # fmt: skip
    at = run(api)
    assert len(at.sleeps) == 2 and "no column" in text_of(at)


def test_a_slow_provider_leaves_a_check_again_button_not_a_hang(monkeypatch):
    monkeypatch.setattr("studio.ui.intent_view.POLL_LIMIT", 3)
    at = run(FakeApi(intent=view("interpreting")))
    assert len(at.sleeps) == 3 and "Still working" in text_of(at)
    assert any(b.label == "Check again" for b in at.button)


def questions():
    return view(
        "needs_clarification",
        questions=[
            {"id": "def:inactivity_churn", "text": "What counts as a customer who has stopped "
             "buying?", "options": ["No purchase for 60 days", "No purchase for 90 days"],
             "source": "validator", "field": "definition"},
            {"id": "l1.1", "text": "Which region?", "options": [], "source": "llm",
             "field": None},
        ],
    )  # fmt: skip


def test_questions_show_their_options_and_post_the_chosen_answers():
    api = FakeApi(intent=questions(), post={f"/intents/{IID}/answers": (202, {})})
    at = run(api)
    assert "stopped buying" in text_of(at) and "Which region?" in text_of(at)
    radio = at.radio[0]
    assert radio.options == ["No purchase for 60 days", "No purchase for 90 days", OTHER]
    radio.set_value("No purchase for 90 days")
    at.text_input(key="text-l1.1").set_value("Europe")
    button(at, "Continue").click()
    at.run(timeout=20)
    (post,) = [c for c in api.calls if c[0] == "POST"]
    assert post[1] == f"/intents/{IID}/answers"
    assert post[2] == {"answers": [
        {"question_id": "def:inactivity_churn", "answer": "No purchase for 90 days"},
        {"question_id": "l1.1", "answer": "Europe"}]}  # fmt: skip


def test_typed_text_wins_over_a_chosen_option_and_an_empty_form_is_not_sent():
    api = FakeApi(intent=questions(), post={f"/intents/{IID}/answers": (202, {})})
    at = run(api)
    at.radio[0].set_value(OTHER)
    button(at, "Continue").click()
    at.run(timeout=20)
    assert not [c for c in api.calls if c[0] == "POST"] and "at least one" in text_of(at)
    at.text_input(key="text-def:inactivity_churn").set_value("45 days")
    button(at, "Continue").click()
    at.run(timeout=20)
    sent = [c for c in api.calls if c[0] == "POST"][0][2]["answers"]
    assert sent == [{"question_id": "def:inactivity_churn", "answer": "45 days"}]


def test_the_card_shows_what_will_happen_and_ai_text_cannot_inject_links_or_formatting():
    evil = view("proposed", card={**CARD, "summary": "[click](http://evil.example) **now**",
                                  "assumptions": ["# Heading <b>x</b>"]})  # fmt: skip
    at = run(FakeApi(intent=evil))
    text = text_of(at)
    assert "customers who stop buying for N days" in text and "Definition: window\\_days" in text
    assert "3% of amount is empty" in text and "No rows" in text and "anthropic" in text
    assert "[click](" not in text and "\\[click\\]\\(" in text  # escaped, so shown literally
    assert "\\# Heading" in text and "\\<b\\>" in text


def test_confirming_posts_and_changing_sends_free_text_without_a_question_id():
    api = FakeApi(intent=view("proposed", card=CARD), post={
        f"/intents/{IID}/confirm": (200, {}), f"/intents/{IID}/answers": (202, {})})  # fmt: skip
    at = run(api)
    button(at, "Yes, this is right").click()
    at.run(timeout=20)
    assert ("POST", f"/intents/{IID}/confirm", None) in api.calls
    at = run(api)
    change = next(t for t in at.text_input if t.label == "What should be different?")
    change.set_value("make it 90 days")
    button(at, "Update").click()
    at.run(timeout=20)
    assert ("POST", f"/intents/{IID}/answers", {"answers": [{"answer": "make it 90 days"}]}) in (
        api.calls
    )


def test_a_confirm_that_the_validator_now_refuses_shows_why():
    body = {"detail": [{"message": "the quality report failed 'row_count'", "code": "x"}]}
    api = FakeApi(intent=view("proposed", card=CARD), post={f"/intents/{IID}/confirm": (422, body)})
    at = run(api)
    button(at, "Yes, this is right").click()
    at.run(timeout=20)
    assert "quality report failed" in text_of(at)


def test_unsupported_gives_the_reason_and_the_way_out():
    at = run(FakeApi(intent=view("unsupported", reason="Nothing says which orders were fraud.")))
    assert "Nothing says" in text_of(at) and "guided form" in text_of(at)


def test_a_failed_round_explains_and_can_be_retried():
    err = {"code": "provider_unavailable", "message": "x"}
    api = FakeApi(intent=view("failed", error=err), post={f"/intents/{IID}/retry": (202, {})})
    at = run(api)
    assert "seems to be down" in text_of(at)
    button(at, "Try again").click()
    at.run(timeout=20)
    assert ("POST", f"/intents/{IID}/retry", None) in api.calls


def test_start_over_cancels_and_forgets_the_intent():
    api = FakeApi(
        intent=view("unsupported", reason="no"), post={f"/intents/{IID}/cancel": (200, {})}
    )
    at = run(api)
    button(at, "Start over").click()
    at.run(timeout=20)
    assert ("POST", f"/intents/{IID}/cancel", None) in api.calls
    assert "intent_id" not in at.session_state


def test_an_intent_from_another_dataset_is_dropped():
    other = view("proposed", card=CARD, dataset_id="e" * 32)
    at = run(FakeApi(intent=other))
    assert "intent_id" not in at.session_state


# ---- after confirmation -------------------------------------------------------------------------


EXPERIMENT = {
    "winner": "lightgbm",
    "candidates": [{}, {}, {}],
    "test_metrics": {"f1": 0.81, "n": 90},
    "baseline_test_metrics": {"f1": 0.52, "n": 90},
    "gate": {"passed": True, "checks": [
        {"id": "beats_baseline", "status": "pass", "reason": "Test f1 is 0.810 against 0.520."},
        {"id": "segments", "status": "warn", "reason": "1 segment does worse."}]},
}  # fmt: skip


def test_training_from_a_confirmed_goal_shows_the_gate_result():
    api = FakeApi(intent=view("confirmed", card=CARD, task_spec={"task": "binary"}),
                  post={"/models/train": (202, {"job_id": 7, "model_id": "m" * 32})},
                  experiment=EXPERIMENT)  # fmt: skip
    at = run(api)
    assert "Goal confirmed" in text_of(at)
    button(at, "Train a model for this goal").click()
    at.run(timeout=20)
    assert ("POST", "/models/train", {"intent_id": IID}) in api.calls
    text = text_of(at)
    assert "lightgbm" in text and "3 candidates" in text and "reliably better" in text
    assert "Test f1 is 0.810" in text and "1 segment does worse" in text
    assert at.session_state["intent_model_id"] == "m" * 32
    assert at.dataframe  # the measure table against the baseline


def test_a_model_that_fails_the_gate_is_called_out_plainly():
    exp = {**EXPERIMENT, "gate": {"passed": False, "checks": [
        {"id": "beats_baseline", "status": "fail", "reason": "No better than a guess."}
    ]}}  # fmt: skip
    api = FakeApi(intent=view("confirmed", card=CARD, task_spec={"task": "binary"}),
                  experiment=exp)  # fmt: skip
    at = run(api, intent_model_id="m" * 32)
    assert "NOT reliably better" in text_of(at) and "No better than a guess" in text_of(at)


def test_a_failed_training_job_shows_its_error():
    api = FakeApi(intent=view("confirmed", card=CARD, task_spec={"task": "binary"}),
                  post={"/models/train": (202, {"job_id": 7, "model_id": "m" * 32})},
                  job={"status": "failed", "progress": 5, "message": "",
                       "error": "too few rows"})  # fmt: skip
    at = run(api)
    button(at, "Train a model for this goal").click()
    at.run(timeout=20)
    assert "too few rows" in text_of(at) and "intent_model_id" not in at.session_state


# ---- helpers ------------------------------------------------------------------------------------


def test_plain_neutralises_markdown_and_collapses_whitespace():
    assert (
        plain("a\n\n b  [x](y) `z` **w** # t <i>")
        == "a b \\[x\\]\\(y\\) \\`z\\` \\*\\*w\\*\\* \\# t \\<i\\>"
    )
    assert plain(None) == "None" and plain(3) == "3"


def test_the_real_app_lists_the_page_and_it_renders_against_the_real_api(
    monkeypatch, clean_db, storage_root, auth
):
    import httpx
    from fastapi.testclient import TestClient

    from studio.api.main import create_app
    from tests.conftest import make_tenant

    tenant = make_tenant(auth, "acme")
    client = TestClient(create_app(storage_root, clean_db))
    monkeypatch.setattr(
        httpx,
        "request",
        lambda method, url, **kw: client.request(method, url.split("8000")[-1], **kw),
    )
    monkeypatch.setenv("STUDIO_API_KEY", tenant.owner_key)
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    at.session_state["dataset"] = DATASET
    at.switch_page("intent_page.py").run()
    assert not at.exception, at.exception
    assert "Describe your goal" in " ".join(h.value for h in at.header)
    assert any("No AI provider" in i.value for i in at.info)
