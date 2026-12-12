"""The quickstart may name only flags the scripts actually parse.

Each ``--flag`` on a ``python <script>.py`` line must be an option string of
that script. A flag named anywhere else, outside a ``pip install`` line, must
be an option string of ``train.py``, ``evaluate.py``, ``predict.py``, or
``severity.py``. ``pip install`` lines are skipped because those flags belong
to pip.
"""

import argparse
import re
from pathlib import Path

import evaluate
import predict
import severity
import train

REPO_ROOT = Path(__file__).resolve().parents[1]
QUICKSTART = REPO_ROOT / "docs" / "quickstart.md"

FLAG_RE = re.compile(r"(?<![\w-])--[A-Za-z0-9][A-Za-z0-9-]*")
PYTHON_SCRIPT_RE = re.compile(r"\bpython(?:3)?\s+(\S+\.py)\b")
PIP_INSTALL_RE = re.compile(r"(?:^|\s)(?:python(?:3)?\s+-m\s+)?pip(?:3)?\s+install\b")

SCRIPTS = {
    "train.py": train.parse_args,
    "evaluate.py": evaluate.parse_args,
    "predict.py": predict.parse_args,
    "severity.py": severity.parse_args,
}


def option_strings(parse_args):
    """Return every option string ``parse_args`` registers, including ``--help``.

    The parser object is captured from the ``ArgumentParser`` call inside
    ``parse_args``. Help text is not scraped: a flag named only inside another
    flag's help string, such as ``train.py --output`` in ``evaluate.py``'s
    ``--checkpoint`` help, is not treated as an option of that script.
    """
    captured = {}
    real_parser = argparse.ArgumentParser

    def factory(*args, **kwargs):
        # ArgumentParser.__init__ looks up the global name ArgumentParser.
        # Restore the real class for that call, then keep capturing.
        argparse.ArgumentParser = real_parser
        try:
            parser = real_parser(*args, **kwargs)
        finally:
            argparse.ArgumentParser = factory
        captured["parser"] = parser
        return parser

    argparse.ArgumentParser = factory
    try:
        try:
            parse_args([])
        except SystemExit:
            pass
    finally:
        argparse.ArgumentParser = real_parser

    parser = captured["parser"]
    found = set()
    for action in parser._actions:
        found.update(action.option_strings)
    return found


SCRIPT_OPTIONS = {
    name: option_strings(parse_args) for name, parse_args in SCRIPTS.items()
}
ALL_OPTIONS = set().union(*SCRIPT_OPTIONS.values())


def test_parser_capture_sees_boolean_optional_and_help():
    assert "--no-pretrained" in SCRIPT_OPTIONS["train.py"]
    assert "--pretrained" in SCRIPT_OPTIONS["train.py"]
    assert "--help" in ALL_OPTIONS
    assert "--augment" in SCRIPT_OPTIONS["train.py"]
    assert "--augment" not in SCRIPT_OPTIONS["predict.py"]
    assert "--model" in SCRIPT_OPTIONS["train.py"]
    assert "--model" in SCRIPT_OPTIONS["evaluate.py"]
    assert "--model" in SCRIPT_OPTIONS["predict.py"]
    assert "--diseased-channel" in SCRIPT_OPTIONS["severity.py"]
    assert "--masks" in SCRIPT_OPTIONS["severity.py"]


def unknown_flags(text):
    """Return ``(flags_seen, problems)`` for one quickstart document."""
    missing = []
    seen = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        flags = FLAG_RE.findall(line)
        script_match = PYTHON_SCRIPT_RE.search(line)
        if script_match:
            script = Path(script_match.group(1)).name
            known = SCRIPT_OPTIONS.get(script)
            if known is None:
                missing.append(f"{lineno}: {script} has no argparse parser in this check")
                continue
            for flag in flags:
                seen.append(flag)
                if flag not in known:
                    missing.append(f"{lineno}: {flag} is not a {script} option")
            continue
        if PIP_INSTALL_RE.search(line):
            continue
        for flag in flags:
            seen.append(flag)
            if flag not in ALL_OPTIONS:
                missing.append(
                    f"{lineno}: {flag} is not an option on "
                    "train.py, evaluate.py, predict.py, or severity.py"
                )
    return seen, missing


def test_quickstart_flags_exist_in_argparse():
    seen, missing = unknown_flags(QUICKSTART.read_text(encoding="utf-8"))
    assert seen, "docs/quickstart.md mentions no command-line flags"
    assert not missing, "quickstart mentions flags the scripts do not define:\n" + "\n".join(
        missing
    )


def test_unknown_flags_rejects_a_flag_the_script_does_not_define():
    seen, missing = unknown_flags(
        "\n".join(
            [
                "python predict.py --augment",
                "Use `--not-a-real-flag` here.",
                "pip install torch --index-url https://download.pytorch.org/whl/cpu",
                "python train.py --epochs 1 --no-pretrained",
            ]
        )
    )
    assert "--epochs" in seen
    assert "--no-pretrained" in seen
    assert "--index-url" not in seen
    assert any("--augment" in item and "predict.py" in item for item in missing)
    assert any("--not-a-real-flag" in item for item in missing)
    assert not any("--epochs" in item or "--no-pretrained" in item or "--index-url" in item for item in missing)


def test_quickstart_documents_model_augment_and_severity_options():
    text = QUICKSTART.read_text(encoding="utf-8")
    for flag in ("--model", "--augment", "--no-pretrained", "--masks", "--diseased-channel"):
        assert flag in text
    assert "resnet18" in text
    assert "resnet34" in text
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/quickstart.md" in readme
