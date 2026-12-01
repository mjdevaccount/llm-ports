"""Templates render sandboxed (assessment 2.7): `render_source` renders candidate text a model may have
written, so a template must reach no Python internal and mutate no context value. Both directions:
the unsafe forms raise, and an ordinary template renders byte-equal to the plain environment it
replaced, so no content sha or identity moves."""

from __future__ import annotations

import jinja2
import pytest
from jinja2.exceptions import SecurityError
from jinja2.sandbox import ImmutableSandboxedEnvironment

from llm_ports import prompts
from tests.conftest import PACKS

ORDINARY = (
    "{% for row in rows %}\n  - {{ row.name | upper }}: {{ '%.2f' | format(row.v) }}\n{% endfor %}\n"
    "{% if note %}{{ note | trim }}{% else %}none{% endif %}\n{{ items | join(', ') }} ({{ items | length }})"
)
CTX = {"rows": [{"name": "a", "v": 1.5}, {"name": "b", "v": 2}], "note": "  kept  ", "items": ["x", "y"]}


def _plain() -> jinja2.Environment:
    return jinja2.Environment(
        autoescape=False,
        undefined=jinja2.StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=False,
    )


def test_an_ordinary_template_renders_byte_equal_to_the_plain_environment() -> None:
    sandboxed = prompts.template_environment().from_string(ORDINARY).render(**CTX)
    assert sandboxed == _plain().from_string(ORDINARY).render(**CTX)


def test_a_pack_renders_in_the_sandbox() -> None:
    pack = prompts.load("demo.one", PACKS)
    assert isinstance(pack._env, ImmutableSandboxedEnvironment)


@pytest.mark.parametrize(
    "source",
    [
        "{{ ''.__class__.__mro__ }}",
        "{{ ''.__class__.__mro__[1].__subclasses__() }}",
        "{{ cycler.__init__.__globals__ }}",
    ],
)
def test_a_candidate_reaching_python_internals_is_refused(source: str) -> None:
    pack = prompts.load("demo.one", PACKS)
    with pytest.raises(SecurityError):
        pack.render_source(source)


@pytest.mark.parametrize("source", ["{{ items.append(3) }}", "{{ d.update(k=1) }}", "{{ items.pop() }}"])
def test_a_candidate_mutating_a_context_value_is_refused_and_the_value_is_untouched(source: str) -> None:
    pack = prompts.load("demo.one", PACKS)
    items, d = [1, 2], {"a": 1}
    with pytest.raises(SecurityError):
        pack.render_source(source, items=items, d=d)
    assert items == [1, 2] and d == {"a": 1}


def test_the_environment_takes_any_loader_and_keeps_strict_undefined() -> None:
    env = prompts.template_environment(jinja2.DictLoader({"t.j2": "hi {{ who }}\n"}))
    assert env.get_template("t.j2").render(who="there") == "hi there"
    with pytest.raises(jinja2.UndefinedError):
        env.get_template("t.j2").render()


def test_each_call_builds_a_new_environment() -> None:
    assert prompts.template_environment() is not prompts.template_environment()
