"""Dump every `write_text` result of the rag path, one per call.

`write_text` is a closure, so the harness reloads the module source with a
print injected just before its return.

Usage: python3 rag_calls.py input.pdf
"""

import sys


def main() -> int:
    import pymupdf4llm
    import pymupdf4llm.helpers.pymupdf_rag as rag

    pymupdf4llm.use_layout(False)
    source = open(rag.__file__, encoding="utf-8").read()
    marker = '        return (\n            out_string.replace(" \\n", "\\n")'
    if marker not in source:
        raise SystemExit("marker not found")
    source = source.replace(
        marker,
        '        print("CALL", repr(out_string[:24]), repr(out_string[-24:]))\n' + marker,
        1,
    )
    namespace = {"__name__": "rag_calls", "__file__": rag.__file__}
    exec(compile(source, rag.__file__, "exec"), namespace)
    namespace["to_markdown"](sys.argv[1], page_separators=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())