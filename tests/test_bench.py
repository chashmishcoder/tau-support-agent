import pytest

from tau_support.bench import PENDING, QUOTA_EXIT_CODE, with_retries
from tau_support.judge import apply_verdicts
from tau_support.metrics import summarize


class ApiError(Exception):
    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code


def flaky(*errors):
    remaining = list(errors)

    def call():
        if remaining:
            raise remaining.pop(0)
        return "reply"

    return call


def test_busy_server_is_retried():
    waits = []
    call = with_retries(flaky(ApiError("busy", 503), ApiError("slow down", 429)), waits.append)
    assert call() == "reply"
    assert waits == [5, 15]


@pytest.mark.parametrize("message", ["GenerateRequestsPerDayPerProject", "requests_per_day"])
def test_daily_limit_ends_the_run_without_waiting(message):
    waits, stops = [], []
    with_retries(flaky(ApiError(message, 429)), waits.append, stops.append)()
    assert (waits, stops) == ([], [QUOTA_EXIT_CODE])


def test_real_errors_are_not_hidden():
    with pytest.raises(ApiError):
        with_retries(flaky(ApiError("bad key", 400)), lambda _: None)()


def pending_simulation():
    return {
        "task_id": "0",
        "messages": [],
        "reward_info": {
            "reward": 0.0,
            "reward_basis": ["DB", "NL_ASSERTION"],
            "reward_breakdown": {"DB": 1.0, "NL_ASSERTION": 0.0},
            "nl_assertions": [{"nl_assertion": "says 10", "met": False, "justification": PENDING}],
        },
    }


def test_report_refuses_pending_checks_until_judged():
    simulation = pending_simulation()
    results = {"tasks": [{"id": "0"}], "simulations": [simulation]}
    with pytest.raises(ValueError, match="not judged"):
        summarize(results)
    apply_verdicts(simulation, [{"nl_assertion": "x", "met": True, "justification": "yes"}])
    assert summarize(results)["pass^1"] == 1


def test_missing_verdict_is_an_error_not_a_pass():
    with pytest.raises(ValueError, match="0 verdicts"):
        apply_verdicts(pending_simulation(), [])
