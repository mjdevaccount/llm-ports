"""The session, the prompt link and the caller hint: what a generation belongs to and who made it."""

from __future__ import annotations

import asyncio
import inspect

from llm_ports import observability as obs
from llm_ports.observability import _context


def _a_caller(skip: tuple[str, ...] = ()) -> str:
    return obs.caller_hint(skip)


class TestSession:
    def test_a_block_has_one_id_and_two_runs_have_two(self) -> None:
        assert obs.current_session() is None
        with obs.llm_session("enrich") as first:
            assert obs.current_session() == first
            assert first.startswith("enrich-") and len(first) == len("enrich-") + 8
        with obs.llm_session("enrich") as second:
            assert second != first
        assert obs.current_session() is None

    def test_the_inner_block_wins_and_the_outer_returns(self) -> None:
        with obs.llm_session("outer") as outer:
            with obs.llm_session("inner") as inner:
                assert obs.current_session() == inner
            assert obs.current_session() == outer

    def test_it_reaches_an_awaited_call(self) -> None:
        async def read() -> str | None:
            await asyncio.sleep(0)
            return obs.current_session()

        async def run() -> tuple[str, str | None]:
            with obs.llm_session("batch") as sid:
                return sid, await read()

        sid, seen = asyncio.run(run())
        assert seen == sid

    def test_leaving_in_another_context_clears_it(self) -> None:
        """A generator closed outside the task that entered the block: the token does not reset."""

        def block():
            with obs.llm_session("stream"):
                yield

        gen = block()
        asyncio.run(_enter_in_task(gen))
        gen.close()  # torn down here, not in the task: reset raises, the variable is cleared
        assert obs.current_session() is None


async def _enter_in_task(gen) -> None:
    next(gen)


class TestPrompt:
    def test_the_name_and_version_are_read_back(self) -> None:
        assert obs.current_prompt() is None
        with obs.llm_prompt("macro_classify", 3):
            assert obs.current_prompt() == ("macro_classify", 3)
        assert obs.current_prompt() is None

    def test_a_version_is_optional(self) -> None:
        with obs.llm_prompt("narrator"):
            assert obs.current_prompt() == ("narrator", None)


class TestCallerHint:
    def test_it_names_the_calling_file_and_function(self) -> None:
        assert _a_caller() == "observability/test_context.py:_a_caller"

    def test_a_skipped_file_is_passed_over_for_its_caller(self) -> None:
        got = _a_caller(("observability/test_context",))
        assert "test_context" not in got and got != obs.UNKNOWN_CALLER

    def test_a_frame_of_this_package_is_never_the_answer(self) -> None:
        """Called from inside the package, the hint is the first frame outside it."""
        code = compile("got = hint()", "/site/llm_ports/observability/_fake.py", "exec")
        scope: dict[str, object] = {"hint": obs.caller_hint}
        exec(code, scope)  # a frame whose file sits under the package path
        assert scope["got"] == "observability/test_context.py:test_a_frame_of_this_package_is_never_the_answer"

    def test_no_frame_left_is_unknown(self) -> None:
        assert obs.caller_hint(("/", chr(92))) == obs.UNKNOWN_CALLER
        assert obs.caller_hint(limit=0) == obs.UNKNOWN_CALLER

    def test_an_unreadable_stack_is_unknown_not_a_raise(self, monkeypatch) -> None:
        def boom() -> None:
            raise RuntimeError("no frames")

        monkeypatch.setattr(inspect, "currentframe", boom)
        assert obs.caller_hint() == obs.UNKNOWN_CALLER

    def test_no_current_frame_is_unknown(self, monkeypatch) -> None:
        monkeypatch.setattr(_context.inspect, "currentframe", lambda: None)
        assert obs.caller_hint() == obs.UNKNOWN_CALLER
