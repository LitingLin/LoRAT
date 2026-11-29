from typing import Any, Callable, Sequence


def call_all_as_nested_finally(functions: Sequence[Callable[[], Any]]) -> None:
    """Calls the functions in order. After one raises, the rest still run while its exception is handled, as in
    nested finally blocks: the next exception raised has it in its __context__ chain (as __context__ when raised
    directly), and the last exception propagates."""
    for index, function in enumerate(functions):
        try:
            function()
        except BaseException:
            call_all_as_nested_finally(functions[index + 1:])
            raise
