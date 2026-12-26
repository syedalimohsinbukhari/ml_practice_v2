#!/usr/bin/env python
"""Write the Markdown version of the thesis chapter from its LaTeX source.

The chapter is one document in two formats.  The LaTeX file is the one to edit; this script
makes the Markdown from it, so the two cannot disagree.  It resolves the generated tables,
section, table and figure numbers, citations and the chapter's own macros, and it stops on
any LaTeX command it does not know instead of dropping it.

    python experiments/phic_psi_poc-redo/scripts/chapter_tex_to_md.py          # write the .md
    python experiments/phic_psi_poc-redo/scripts/chapter_tex_to_md.py --check  # exit 1 if out of date

Standard library only.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

THESIS = Path(__file__).resolve().parents[1] / "thesis"
TEX = THESIS / "chapter_phic_psi_degeneracy.tex"
MD = TEX.with_suffix(".md")

MACROS = {
    r"\comboAFull": "combo_A (2φ_c + 2ψ)", r"\comboBFull": "combo_B (2φ_c − 2ψ)", r"\comboA": "combo_A",
    r"\comboB": "combo_B", r"\circr": "circ_r", r"\stdratio": "STD_ratio", r"\MAEang": "MAE_ang", r"\Lcirc": "L_circ",
    r"\Lmag": "L_mag", r"\pocA": "`poc_a`", r"\pocB": "`poc_b`", r"\Tcn": "`tcn`", r"\cnnAttn": "`cnn_attention`",
    r"\cnnBaseline": "`cnn_baseline`", r"\inceptionTime": "`inception_time`", r"\resnetOneD": "`resnet1d`",
}
SYMBOLS = {
    r"\varphi": "φ", r"\psi": "ψ", r"\iota": "ι", r"\theta": "θ", r"\lambda": "λ", r"\Delta": "Δ", r"\delta": "δ",
    r"\varepsilon": "ε", r"\alpha": "α", r"\sigma": "σ", r"\pi": "π", r"\ell": "ℓ", r"\cos": "cos ", r"\sin": "sin ",
    r"\times": "×", r"\cdot": "·", r"\pm": "±", r"\approx": "≈", r"\leq": "≤", r"\geq": "≥", r"\propto": "∝",
    r"\otimes": "⊗", r"\in": "∈", r"\to": "→", r"\sim": "~", r"\circ": "°", r"\dagger": "†", r"\sum": "Σ",
    r"\langle": "⟨", r"\rangle": "⟩", r"\infty": "∞", r"\odot": "⊙", r"\|": "‖", r"\max": "max", r"\quad": " ",
    r"\left": "", r"\right": "", r"\allowbreak": "", r"\newline": " ", r"\itshape": "", r"\footnotesize": "",
    r"\raggedright": "", r"\par": "", r"\small": "", r"\S": "§", r"\centering": "", r"\smallskip": "", r"\log": "log ", r"\exp": "exp",
}
SUPER = str.maketrans("0123456789−+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")


def group(text: str, start: int) -> tuple[str, int]:
    """Content of the brace group opening at ``start`` and the index after it."""
    assert text[start] == "{", text[start:start + 40]
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "\\":
            continue
        if text[i] in "{}" and text[i - 1] != "\\":
            depth += 1 if text[i] == "{" else -1
            if depth == 0:
                return text[start + 1:i], i + 1
    raise ValueError(f"unclosed group: {text[start:start + 60]}")


def command(text: str, name: str, build, args: int = 1) -> str:
    """Replace every ``\\name{..}`` (with ``args`` groups) by ``build(*groups)``."""
    pattern = re.compile(re.escape("\\" + name) + r"\*?(?:\[[^]]*\])?(?=\{)")
    while match := pattern.search(text):
        parts, end = [], match.end()
        for _ in range(args):
            part, end = group(text, end)
            parts.append(part)
        text = text[:match.start()] + build(*parts) + text[end:]
    return text


def numbering(tex: str) -> dict[str, str]:
    """Section, table and figure numbers by label, in document order."""
    numbers, sec, sub, tables, figures, current, env = {}, 0, 0, 0, 0, "", None
    token = re.compile(r"\\(section|subsection)(\*?)\{|\\begin\{(table|figure)\*?\}|\\end\{(?:table|figure)\*?\}|\\label\{([^}]*)\}")
    for m in token.finditer(tex):
        if m[1] == "section":
            env = None
            if m[2]:
                current = "Appendix"
            else:
                sec, sub = sec + 1, 0
                current = str(sec)
        elif m[1]:
            sub += 1
            current = f"{sec}.{sub}"
        elif m[3] == "table":
            tables += 1
            env = str(tables)
        elif m[3] == "figure":
            figures += 1
            env = str(figures)
        elif m[4] is not None:
            if m[4] in numbers:
                raise ValueError(f"duplicate label {m[4]}")
            numbers[m[4]] = env or current
        else:
            env = None
    return numbers


def inline(text: str, refs: dict[str, str]) -> str:
    code: list[str] = []

    def keep(body: str) -> str:
        body = re.sub(r"\\allowbreak\s*", "", body)
        code.append("`" + re.sub(r"\\([_{}&%#])", r"\1", body) + "`")
        return f"\x00{len(code) - 1}\x00"

    text = command(text, "texttt", keep)
    for name, value in MACROS.items():
        text = re.sub(re.escape(name) + r"(?![A-Za-z])(\\ )?", lambda m, v=value: v + (" " if m[1] else ""), text)
    text = command(text, "ref", lambda k: refs[k])
    text = command(text, "cite", lambda k: "[" + "; ".join("@" + c.strip() for c in k.split(",")) + "]")
    text = re.sub(r"(?<!\\)\$([^$]*)\$", lambda m: "$" + m[1].replace("-", "−") + "$", text).replace("~", " ")
    for name in sorted(SYMBOLS, key=len, reverse=True):
        text = re.sub(re.escape(name) + ("(?![A-Za-z])" if name[-1].isalpha() else ""), lambda _, v=SYMBOLS[name]: v, text)
    text = command(text, "textbf", lambda b: f"**{b}**")
    text = command(text, "emph", lambda b: f"*{b}*")
    text = command(text, "num", lambda n: f"{int(n):,}")
    text = command(text, "SI", lambda n, u: f"{n} {u.replace(chr(92) + 'hertz', 'Hz')}", 2)
    for name in ("mathbf", "boldsymbol", "mathcal", "mathrm", "mathbb", "text", "hat", "bar", "overline"):
        mark = {"hat": "\u0302", "bar": "\u0304", "overline": "\u0304"}.get(name, "")
        text = command(text, name, lambda b, m=mark: b + m)
    text = command(text, "sqrt", lambda b: f"sqrt({b})")
    text = command(text, "frac", lambda a, b: f"({a})/({b})", 2)
    text = text.replace(r"\"u", "ü").replace("{,}", ",").replace("``", "“").replace("''", "”")
    text = re.sub(r"\\[,!;]", " ", text).replace("\\ ", " ").replace("---", "—").replace("--", "–")
    text = re.sub(r"\^\{?°\}?", "°", text)
    text = re.sub(r"\^\{?†\}?", "†", text)
    text = re.sub(r"\^\{?([−+]?\d+)\}?", lambda m: m[1].translate(SUPER), text)
    text = re.sub(r"_\{([^{}]*)\}", r"_\1", text)
    text = re.sub(r"\\([%&_#{}])", lambda m: {"{": "\x01", "}": "\x02"}.get(m[1], m[1]), text)
    text = text.replace("$", "").replace("{", "").replace("}", "")
    text = text.replace("\x01", "{").replace("\x02", "}")
    if left := re.search(r"\\[A-Za-z]+|\\.", text):
        raise ValueError(f"unknown LaTeX {left[0]!r} in: {text[max(0, left.start() - 60):left.end() + 40]!r}")
    text = re.sub(r"(cos|sin|log) (?=[(²])", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text).replace("( ", "(").strip()
    return re.sub("\x00(\\d+)\x00", lambda m: code[int(m[1])], text)


def table(body: str, number: str, refs: dict[str, str]) -> list[str]:
    caption = re.search(r"\\caption(?=\{)", body)  # the appendix table has none
    head = [f"**Table {number}.** {inline(group(body, caption.end())[0], refs)}", ""] if caption else []
    inner = re.search(r"\\begin\{tabular\}", body)
    _, start = group(body, inner.end())
    end = body.index(r"\end{tabular}")
    text = re.sub(r"\\(?:toprule|bottomrule)", "", body[start:end])
    text = text.replace(r"\midrule", "", 1).replace(r"\midrule", r"\relax \\")  # an inner rule becomes an empty row
    rows = []
    for raw in re.split(r"\\\\", text):
        if not raw.strip():
            continue
        if raw.strip() == r"\relax":
            rows.append([""] * len(rows[0]))
            continue
        cells = [re.sub(r"\\multirow\{\d+\}\{\*\}|\\mrows\{\d+\}", "", c) for c in re.split(r"(?<!\\)&", raw)]
        rows.append([inline(c, refs).replace("|", "\\|") for c in cells])
    out = head + ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    out += ["| " + " | ".join(row) + " |" for row in rows[1:]]
    if note := re.search(r"\{\\footnotesize\\raggedright (.*?)\\par\}", body[end:], re.S):
        out += ["", inline(note[1], refs)]
    return out


def figure(body: str, number: str, refs: dict[str, str]) -> list[str]:
    caption = group(body, re.search(r"\\caption(?:\[[^]]*\])?(?=\{)", body).end())[0]
    name = re.search(r"\\includegraphics\[[^]]*\]\{([^}]*)\}", body)[1]
    return [f"> **Figure {number}.** {inline(caption, refs)}", f"> File: `{name}`."]


def convert() -> str:
    tex = TEX.read_text()
    tex = re.sub(r"\\input\{([^}]*)\}", lambda m: (THESIS / f"{m[1]}.tex").read_text(), tex)
    tex = "\n".join(line for line in tex.splitlines() if not line.lstrip().startswith("%"))
    tex = tex[tex.index(r"\chapter{"):]
    tex = re.sub(r"\\newcommand\{\\mrows\}.*", "", tex)
    refs = numbering(tex)
    title, end = group(tex, len(r"\chapter"))
    out = [f"# {title}", "",
           "<!-- GENERATED from chapter_phic_psi_degeneracy.tex by scripts/chapter_tex_to_md.py. Edit the .tex and rerun. -->", ""]
    tex, sec, sub, counts = tex[end:], 0, 0, {"table": 0, "figure": 0}
    block = re.compile(r"\\begin\{(table|figure|equation|itemize|enumerate|quote)(\*?)\}(?:\[[^]]*\])?(.*?)\\end\{\1\2\}", re.S)

    def prose(chunk: str) -> None:
        nonlocal sec, sub
        for line in chunk.splitlines():
            line = re.sub(r"\\label\{[^}]*\}", "", line).strip()
            if m := re.match(r"\\(section|subsection)(\*?)\{", line):
                name = inline(group(line, m.end() - 1)[0], refs)
                if m[1] == "section":
                    sec, sub = (sec if m[2] else sec + 1), 0
                    line = f"## {name}" if m[2] else f"## {sec}. {name}"
                else:
                    sub += 0 if m[2] else 1
                    line = f"### {name}" if m[2] else f"### {sec}.{sub} {name}"
                out.extend(["", line, ""])
            else:
                out.append(inline(line, refs))

    position = 0
    for m in block.finditer(tex):
        prose(tex[position:m.start()])
        position, kind, body = m.end(), m[1], m[3]
        out.append("")
        if kind in counts:
            counts[kind] += 1
            out.extend((table if kind == "table" else figure)(body, str(counts[kind]), refs))
        elif kind == "equation":
            body = re.sub(r"\\(?:begin|end)\{aligned\}", "", body).replace("&", "")
            out.extend(inline(part, refs) for part in body.split(r"\\") if part.strip())
        elif kind == "quote":
            out.extend("> " + inline(line, refs) for line in body.splitlines() if line.strip())
        else:
            for item in body.split(r"\item")[1:]:
                out.extend(("- " if i == 0 else "  ") + inline(line, refs)
                           for i, line in enumerate(item.strip().splitlines()))
        out.append("")
    prose(tex[position:])
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


def main() -> int:
    text = convert()
    if "--check" in sys.argv[1:]:
        current = MD.exists() and MD.read_text() == text
        print(f"{'ok   ' if current else 'STALE'} {MD}")
        return 0 if current else 1
    MD.write_text(text)
    print(f"written {MD} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
