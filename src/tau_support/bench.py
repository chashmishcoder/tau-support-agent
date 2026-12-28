"""Changes we make to the benchmark at run time. Its own files stay untouched."""

import os
import re
import sys
import time

PENDING = "PENDING: not judged yet"
QUOTA_EXIT_CODE = 75
RETRY_WAITS = (5, 15, 30, 60, 60, 60, 60, 60)


def defer_judge() -> None:
    """Skip the judge during a run, so its large model never competes for memory.

    Skipped checks are saved as pending. Reports refuse them until judge.py has run.
    """
    from tau2.data_model.simulation import NLAssertionCheck
    from tau2.evaluator.evaluator_nl_assertions import NLAssertionsEvaluator

    def pending(cls, trajectory, nl_assertions):
        return [
            NLAssertionCheck(nl_assertion=a, met=False, justification=PENDING)
            for a in nl_assertions
        ]

    NLAssertionsEvaluator.evaluate_nl_assertions = classmethod(pending)


def add_customer_rule(rule: str) -> None:
    """Append one rule to the simulated customer's general guidelines."""
    from tau2.user import user_simulator

    original = user_simulator.get_global_user_sim_guidelines

    def with_rule(use_tools: bool = False) -> str:
        return f"{original(use_tools=use_tools).rstrip()}\n\n## Additional rule\n{rule.strip()}\n"

    user_simulator.get_global_user_sim_guidelines = with_rule


def is_daily_limit(error: Exception) -> bool:
    return bool(re.search(r"per[_ ]?day|daily", str(error), re.IGNORECASE))


def is_temporary(error: Exception) -> bool:
    return getattr(error, "status_code", None) in {408, 429, 500, 502, 503, 504}


def with_retries(call, sleep=time.sleep, stop=os._exit):
    """Wait out short limits and busy servers. End the run on a daily limit.

    Ending the process leaves the unfinished conversation unsaved, so it is run
    again later instead of being scored as a failure.
    """

    def wrapped(*args, **kwargs):
        for wait in (*RETRY_WAITS, None):
            try:
                return call(*args, **kwargs)
            except Exception as error:
                if is_daily_limit(error):
                    reason = "Daily limit reached"
                elif not is_temporary(error):
                    raise
                elif wait is None:
                    reason = "The customer model stayed unavailable"
                else:
                    print(f"Customer model busy, waiting {wait} s", file=sys.stderr, flush=True)
                    sleep(wait)
                    continue
                print(f"{reason}. Run the same command later to resume.", file=sys.stderr)
                sys.stderr.flush()
                return stop(QUOTA_EXIT_CODE)

    return wrapped


def protect_customer_calls() -> None:
    from tau2.user import user_simulator

    user_simulator.generate = with_retries(user_simulator.generate)
