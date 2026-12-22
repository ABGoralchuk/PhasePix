"""
Pure-Python Markdown + LaTeX to Microsoft Word OpenXML (OMML) generator.

Converts Markdown documents containing inline (``$...$``) and display
(``$$...$$``) LaTeX equations into native, editable Office Math Markup
Language (``<m:oMath>`` / ``<m:oMathPara>``) elements using only the Python
standard library. Works identically on macOS, Windows, and Linux without
requiring ``pandoc`` or ``python-docx``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as _xml_escape

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
OMML_GENERATOR_ID = "phasepix-omml/2.0"

_MATH_FONT_RPR = (
    '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'
)

_DOC_TABLE_SEPARATOR_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")

_GREEK_AND_SYMBOLS: Dict[str, str] = {
    # Lowercase Greek
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ϵ",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "vartheta": "ϑ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "varpi": "ϖ",
    "rho": "ρ",
    "varrho": "ϱ",
    "sigma": "σ",
    "varsigma": "ς",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "ϕ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    # Uppercase Greek
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Upsilon": "Υ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    # Operators, relations, arrows, set & logic symbols
    "times": "×",
    "cdot": "⋅",
    "div": "÷",
    "pm": "±",
    "mp": "∓",
    "le": "≤",
    "leq": "≤",
    "ge": "≥",
    "geq": "≥",
    "neq": "≠",
    "ne": "≠",
    "approx": "≈",
    "equiv": "≡",
    "sim": "∼",
    "simeq": "≃",
    "propto": "∝",
    "in": "∈",
    "notin": "∉",
    "subset": "⊂",
    "subseteq": "⊆",
    "supset": "⊃",
    "supseteq": "⊇",
    "cup": "∪",
    "cap": "∩",
    "setminus": "∖",
    "wedge": "∧",
    "land": "∧",
    "lor": "∨",
    "vee": "∨",
    "neg": "¬",
    "forall": "∀",
    "exists": "∃",
    "emptyset": "∅",
    "varnothing": "∅",
    "to": "→",
    "rightarrow": "→",
    "leftarrow": "←",
    "leftrightarrow": "↔",
    "Rightarrow": "⇒",
    "Longrightarrow": "⟹",
    "implies": "⟹",
    "Leftarrow": "⇐",
    "Leftrightarrow": "⇔",
    "iff": "⟺",
    "downarrow": "↓",
    "uparrow": "↑",
    "partial": "∂",
    "nabla": "∇",
    "infty": "∞",
    "mid": "∣",
    "parallel": "∥",
    "perp": "⊥",
    "deg": "°",
    "dots": "…",
    "ldots": "…",
    "cdots": "⋯",
    "lVert": "∥",
    "rVert": "∥",
    "lvert": "|",
    "rvert": "|",
    "langle": "⟨",
    "rangle": "⟩",
    "lfloor": "⌊",
    "rfloor": "⌋",
    "lceil": "⌈",
    "rceil": "⌉",
}

_ESCAPED_SYMBOLS: Dict[str, str] = {
    "{": "{",
    "}": "}",
    "|": "∥",
    "%": "%",
    "_": "_",
    "&": "&",
    "#": "#",
    "$": "$",
    ",": "\u2009",
    ";": "\u2005",
    ":": "\u2005",
    "!": "",
    " ": " ",
}

_SPACING_COMMANDS: Dict[str, str] = {
    "quad": "\u2003",
    "qquad": "\u2003\u2003",
    "enskip": "\u2002",
    "enspace": "\u2002",
    "thinspace": "\u2009",
}

_UPRIGHT_FUNCTIONS = frozenset(
    {
        "max",
        "min",
        "arg",
        "arccos",
        "arcsin",
        "arctan",
        "sin",
        "cos",
        "tan",
        "cot",
        "sec",
        "csc",
        "sinh",
        "cosh",
        "tanh",
        "log",
        "ln",
        "exp",
        "lim",
        "det",
        "sup",
        "inf",
        "sgn",
        "median",
        "mean",
        "std",
        "mod",
        "dim",
        "Pr",
    }
)

_NARY_OPERATORS: Dict[str, str] = {
    "sum": "∑",
    "prod": "∏",
    "bigcup": "⋃",
    "bigcap": "⋂",
    "int": "∫",
    "iint": "∬",
    "oint": "∮",
}

_ACCENT_CHARS: Dict[str, str] = {
    "hat": "̂",
    "widehat": "̂",
    "tilde": "̃",
    "widetilde": "̃",
    "vec": "⃗",
    "dot": "̇",
    "ddot": "̈",
    "acute": "́",
    "grave": "̀",
    "breve": "̆",
}

_SIZING_COMMANDS = frozenset(
    {
        "big",
        "Big",
        "bigg",
        "Bigg",
        "bigl",
        "bigr",
        "Bigl",
        "Bigr",
        "biggl",
        "biggr",
        "Biggl",
        "Biggr",
        "bigm",
        "Bigm",
        "biggm",
        "Biggm",
    }
)

_MATHCAL_MAP: Dict[str, str] = {
    "A": "𝒜",
    "B": "ℬ",
    "C": "𝒞",
    "D": "𝒟",
    "E": "ℰ",
    "F": "ℱ",
    "G": "𝒢",
    "H": "ℋ",
    "I": "ℐ",
    "J": "𝒥",
    "K": "𝒦",
    "L": "ℒ",
    "M": "ℳ",
    "N": "𝒩",
    "O": "𝒪",
    "P": "𝒫",
    "Q": "𝒬",
    "R": "ℛ",
    "S": "𝒮",
    "T": "𝒯",
    "U": "𝒰",
    "V": "𝒱",
    "W": "𝒲",
    "X": "𝒳",
    "Y": "𝒴",
    "Z": "𝒵",
}


def _xe(text: str) -> str:
    """XML-escape text content safely."""
    return _xml_escape(text)


def _xa(text: str) -> str:
    """XML-escape attribute value safely."""
    return _xml_escape(text, {'"': "&quot;"})


def _m_run(
    text: str,
    *,
    normal: bool = False,
    style: Optional[str] = None,
) -> str:
    """Emit one ``<m:r>`` run with Cambria Math font metadata."""
    if not text:
        return ""
    rpr_parts: List[str] = []
    if normal:
        rpr_parts.append("<m:nor/>")
    if style:
        rpr_parts.append(f'<m:sty m:val="{_xa(style)}"/>')
    m_rpr = f"<m:rPr>{''.join(rpr_parts)}</m:rPr>" if rpr_parts else ""
    return (
        f"<m:r>{m_rpr}{_MATH_FONT_RPR}"
        f'<m:t xml:space="preserve">{_xe(text)}</m:t></m:r>'
    )


def _wrap_delim(inner_xml: str, beg: str, end: str) -> str:
    """Wrap ``inner_xml`` in an ``<m:d>`` delimiter group."""
    return (
        "<m:d><m:dPr>"
        f'<m:begChr m:val="{_xa(beg)}"/>'
        f'<m:endChr m:val="{_xa(end)}"/>'
        f"</m:dPr><m:e>{inner_xml}</m:e></m:d>"
    )


def _wrap_bar(inner_xml: str, pos: str = "top") -> str:
    """Wrap ``inner_xml`` in an ``<m:bar>`` overbar/underbar."""
    return (
        f'<m:bar><m:barPr><m:pos m:val="{_xa(pos)}"/></m:barPr>'
        f"<m:e>{inner_xml}</m:e></m:bar>"
    )


def _wrap_acc(inner_xml: str, chr_val: str) -> str:
    """Wrap ``inner_xml`` in an ``<m:acc>`` accent."""
    return (
        f'<m:acc><m:accPr><m:chr m:val="{_xa(chr_val)}"/></m:accPr>'
        f"<m:e>{inner_xml}</m:e></m:acc>"
    )


def _wrap_scripts(
    base_xml: str,
    sub_xml: Optional[str],
    sup_xml: Optional[str],
) -> str:
    """Attach subscript/superscript XML to ``base_xml``."""
    if sub_xml is not None and sup_xml is not None:
        return (
            f"<m:sSubSup><m:e>{base_xml}</m:e>"
            f"<m:sub>{sub_xml}</m:sub><m:sup>{sup_xml}</m:sup></m:sSubSup>"
        )
    if sub_xml is not None:
        return f"<m:sSub><m:e>{base_xml}</m:e><m:sub>{sub_xml}</m:sub></m:sSub>"
    if sup_xml is not None:
        return f"<m:sSup><m:e>{base_xml}</m:e><m:sup>{sup_xml}</m:sup></m:sSup>"
    return base_xml


def _split_top_level_rows(body: str) -> List[str]:
    """Split a LaTeX environment body on top-level ``\\\\`` (stripping ``[opt]``)."""
    rows: List[str] = []
    depth = 0
    buf: List[str] = []
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == "{":
            depth += 1
            buf.append(ch)
            i += 1
        elif ch == "}":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
        elif ch == "\\" and i + 1 < n and body[i + 1] == "\\" and depth == 0:
            rows.append("".join(buf).strip())
            buf = []
            i += 2
            # Skip optional spacing like [2pt], [4pt]
            j = i
            while j < n and body[j].isspace():
                j += 1
            if j < n and body[j] == "[":
                end_br = body.find("]", j + 1)
                if end_br != -1:
                    i = end_br + 1
        else:
            buf.append(ch)
            i += 1
    tail = "".join(buf).strip()
    if tail:
        rows.append(tail)
    return rows


def _split_top_level_cells(row: str) -> List[str]:
    """Split a LaTeX matrix/cases row on top-level ``&``."""
    cells: List[str] = []
    depth = 0
    buf: List[str] = []
    i = 0
    n = len(row)
    while i < n:
        ch = row[i]
        if ch == "{":
            depth += 1
            buf.append(ch)
            i += 1
        elif ch == "}":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
        elif ch == "\\" and i + 1 < n and row[i + 1] == "&":
            buf.append("\\&")
            i += 2
        elif ch == "&" and depth == 0:
            cells.append("".join(buf).strip())
            buf = []
            i += 1
        else:
            buf.append(ch)
            i += 1
    cells.append("".join(buf).strip())
    return cells


class _LatexToOmmlParser:
    """Recursive-descent LaTeX math parser emitting valid Word OMML XML."""

    def __init__(self, src: str) -> None:
        self.src = src
        self.n = len(src)
        self.pos = 0

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.src[self.pos].isspace():
            self.pos += 1

    def _peek_char(self) -> str:
        return self.src[self.pos] if self.pos < self.n else ""

    def _read_command_name(self) -> str:
        """Assuming current char is ``\\``, consume and return the command name."""
        self.pos += 1  # skip backslash
        if self.pos >= self.n:
            return ""
        ch = self.src[self.pos]
        if ch.isalpha():
            start = self.pos
            while self.pos < self.n and self.src[self.pos].isalpha():
                self.pos += 1
            return self.src[start : self.pos]
        self.pos += 1
        return ch

    def _read_raw_braced(self) -> str:
        """Read a balanced ``{...}`` group verbatim without parsing internals."""
        self._skip_ws()
        if self._peek_char() != "{":
            if self.pos < self.n:
                if self.src[self.pos] == "\\":
                    return "\\" + self._read_command_name()
                ch = self.src[self.pos]
                self.pos += 1
                return ch
            return ""
        self.pos += 1  # skip '{'
        depth = 1
        start = self.pos
        while self.pos < self.n and depth > 0:
            ch = self.src[self.pos]
            if ch == "\\" and self.pos + 1 < self.n:
                self.pos += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    content = self.src[start : self.pos]
                    self.pos += 1
                    return content
            self.pos += 1
        return self.src[start : self.pos]

    def _read_optional_bracket(self) -> Optional[str]:
        """Read an optional ``[...]`` argument if present."""
        saved = self.pos
        self._skip_ws()
        if self._peek_char() != "[":
            self.pos = saved
            return None
        self.pos += 1
        depth = 1
        start = self.pos
        while self.pos < self.n and depth > 0:
            ch = self.src[self.pos]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    content = self.src[start : self.pos]
                    self.pos += 1
                    return content
            self.pos += 1
        self.pos = saved
        return None

    def _read_delim_char(self) -> str:
        """Read the delimiter symbol immediately following ``\\left`` or ``\\right``."""
        self._skip_ws()
        if self.pos >= self.n:
            return ""
        ch = self.src[self.pos]
        if ch == "\\":
            cmd = self._read_command_name()
            if cmd in {"{", "}"}:
                return cmd
            if cmd in {"|", "lVert", "rVert", "parallel"}:
                return "∥"
            if cmd in {"lvert", "rvert"}:
                return "|"
            if cmd == "langle":
                return "⟨"
            if cmd == "rangle":
                return "⟩"
            if cmd == "lfloor":
                return "⌊"
            if cmd == "rfloor":
                return "⌋"
            if cmd == "lceil":
                return "⌈"
            if cmd == "rceil":
                return "⌉"
            if cmd == ".":
                return ""
            return _GREEK_AND_SYMBOLS.get(cmd, "")
        self.pos += 1
        return "" if ch == "." else ch

    def _read_left_right_body(self) -> Tuple[str, str]:
        """Consume tokens until the matching top-level ``\\right`` and return ``(body, end_delim)``."""
        depth = 1
        start = self.pos
        while self.pos < self.n:
            ch = self.src[self.pos]
            if ch == "\\":
                cmd_start = self.pos
                cmd = self._read_command_name()
                if cmd == "left":
                    depth += 1
                elif cmd == "right":
                    depth -= 1
                    if depth == 0:
                        body = self.src[start:cmd_start]
                        end_delim = self._read_delim_char()
                        return body, end_delim
            else:
                self.pos += 1
        return self.src[start : self.pos], ""

    def _read_env_body(self, env_name: str) -> str:
        """Consume tokens until the matching ``\\end{env_name}``."""
        end_marker = f"\\end{{{env_name}}}"
        begin_marker = f"\\begin{{{env_name}}}"
        depth = 1
        start = self.pos
        while self.pos < self.n:
            if self.src.startswith(begin_marker, self.pos):
                depth += 1
                self.pos += len(begin_marker)
            elif self.src.startswith(end_marker, self.pos):
                depth -= 1
                if depth == 0:
                    body = self.src[start : self.pos]
                    self.pos += len(end_marker)
                    return body
                self.pos += len(end_marker)
            else:
                self.pos += 1
        return self.src[start : self.pos]

    def _parse_arg_xml(self) -> str:
        """Parse one braced group or single atom into OMML XML."""
        self._skip_ws()
        if self._peek_char() == "{":
            raw = self._read_raw_braced()
            return _parse_fragment(raw)
        atom = self._parse_atom()
        return atom if atom is not None else ""

    def _parse_scripts(self) -> Tuple[Optional[str], Optional[str]]:
        """Parse any trailing ``_...`` and/or ``^...`` in either order."""
        sub_xml: Optional[str] = None
        sup_xml: Optional[str] = None
        while True:
            saved = self.pos
            self._skip_ws()
            ch = self._peek_char()
            if ch == "_" and sub_xml is None:
                self.pos += 1
                sub_xml = self._parse_arg_xml()
            elif ch == "^" and sup_xml is None:
                self.pos += 1
                sup_xml = self._parse_arg_xml()
            else:
                self.pos = saved
                break
        return sub_xml, sup_xml

    def _parse_nary(self, sym_chr: str) -> str:
        """Parse an n-ary operator (``\\sum``, ``\\prod``, ``\\bigcup``, etc.)."""
        sub_xml, sup_xml = self._parse_scripts()
        sub_hide = "0" if sub_xml is not None else "1"
        sup_hide = "0" if sup_xml is not None else "1"
        # Consume the operand term following the n-ary operator (stops before
        # top-level binary relation/separator operators like +, -, =, ,).
        term_parts: List[str] = []
        while self.pos < self.n:
            saved = self.pos
            self._skip_ws()
            if self.pos >= self.n:
                break
            ch = self.src[self.pos]
            if ch in {"+", "-", "=", "<", ">", ",", ";", ")", "]", "}"}:
                self.pos = saved
                break
            if ch == "\\":
                probe_pos = self.pos
                probe_cmd = self._read_command_name()
                self.pos = probe_pos
                if probe_cmd in {
                    "right",
                    "end",
                    "qquad",
                    "quad",
                    "le",
                    "leq",
                    "ge",
                    "geq",
                    "neq",
                    "ne",
                    "approx",
                    "equiv",
                    "in",
                    "wedge",
                    "land",
                    "lor",
                    "vee",
                    "to",
                    "rightarrow",
                    "Rightarrow",
                    "Longrightarrow",
                    "implies",
                    "cdot",
                    "times",
                }:
                    break
            atom = self._parse_atom_with_scripts()
            if atom is None:
                break
            term_parts.append(atom)
        e_xml = "".join(term_parts)
        return (
            "<m:nary><m:naryPr>"
            f'<m:chr m:val="{_xa(sym_chr)}"/>'
            '<m:limLoc m:val="undOvr"/>'
            f'<m:subHide m:val="{sub_hide}"/>'
            f'<m:supHide m:val="{sup_hide}"/>'
            "</m:naryPr>"
            f"<m:sub>{sub_xml or ''}</m:sub>"
            f"<m:sup>{sup_xml or ''}</m:sup>"
            f"<m:e>{e_xml}</m:e>"
            "</m:nary>"
        )

    def _parse_environment(self, env_name: str) -> str:
        """Parse ``\\begin{cases}...\\end{cases}`` or matrix environments."""
        body = self._read_env_body(env_name)
        rows_raw = _split_top_level_rows(body)
        parsed_rows = [_split_top_level_cells(r) for r in rows_raw]
        max_cols = max((len(r) for r in parsed_rows), default=1)
        m_rows: List[str] = []
        for r in parsed_rows:
            padded = r + [""] * (max_cols - len(r))
            cells_xml = "".join(f"<m:e>{_parse_fragment(c)}</m:e>" for c in padded)
            m_rows.append(f"<m:mr>{cells_xml}</m:mr>")
        mc_xml = (
            f'<m:mcs><m:mc><m:mcPr><m:count m:val="{max_cols}"/>'
            '<m:mcJc m:val="left"/></m:mcPr></m:mc></m:mcs>'
        )
        matrix_xml = f"<m:m><m:mPr>{mc_xml}</m:mPr>{''.join(m_rows)}</m:m>"
        if env_name == "cases":
            return _wrap_delim(matrix_xml, "{", "")
        if env_name == "pmatrix":
            return _wrap_delim(matrix_xml, "(", ")")
        if env_name == "bmatrix":
            return _wrap_delim(matrix_xml, "[", "]")
        if env_name == "vmatrix":
            return _wrap_delim(matrix_xml, "|", "|")
        return matrix_xml

    def _parse_text_content(self, raw: str) -> str:
        """Convert plain text inside ``\\text{...}`` cleanly (handling basic escapes)."""
        out = raw
        out = out.replace(r"\%", "%").replace(r"\_", "_").replace(r"\&", "&")
        out = out.replace(r"\,", "\u2009").replace(r"\;", "\u2005").replace(r"\ ", " ")
        out = out.replace(r"\mu", "μ").replace(r"\times", "×").replace(r"\cdot", "·")
        out = out.replace(r"\pm", "±").replace(r"\le", "≤").replace(r"\ge", "≥")
        out = out.replace(r"\approx", "≈").replace(r"\Delta", "Δ").replace(r"\Omega", "Ω")
        out = re.sub(r"\\text\{([^{}]*)\}", r"\1", out)
        out = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", out)
        out = out.replace("{", "").replace("}", "")
        return out

    def _parse_atom(self) -> Optional[str]:
        """Parse a single LaTeX atom (before any attached ``_`` / ``^`` scripts)."""
        self._skip_ws()
        if self.pos >= self.n:
            return None
        ch = self.src[self.pos]

        if ch == "{":
            raw = self._read_raw_braced()
            return _parse_fragment(raw)

        if ch == "\\":
            cmd = self._read_command_name()
            if not cmd:
                return None

            if cmd in _ESCAPED_SYMBOLS:
                return _m_run(_ESCAPED_SYMBOLS[cmd])

            if cmd in _SPACING_COMMANDS:
                return _m_run(_SPACING_COMMANDS[cmd])

            if cmd in _SIZING_COMMANDS:
                # Emit the following delimiter token cleanly without scaling macro.
                self._skip_ws()
                return self._parse_atom()

            if cmd == "left":
                beg = self._read_delim_char()
                body, end = self._read_left_right_body()
                return _wrap_delim(_parse_fragment(body), beg, end)

            if cmd == "right":
                # Unmatched \right: skip delimiter gracefully.
                _ = self._read_delim_char()
                return ""

            if cmd == "begin":
                env_name = self._read_raw_braced().strip()
                return self._parse_environment(env_name)

            if cmd == "frac" or cmd == "dfrac" or cmd == "tfrac":
                num_xml = self._parse_arg_xml()
                den_xml = self._parse_arg_xml()
                return f"<m:f><m:num>{num_xml}</m:num><m:den>{den_xml}</m:den></m:f>"

            if cmd == "sqrt":
                deg_raw = self._read_optional_bracket()
                rad_xml = self._parse_arg_xml()
                if deg_raw is not None:
                    deg_xml = _parse_fragment(deg_raw)
                    return (
                        "<m:rad><m:radPr><m:degHide m:val=\"0\"/></m:radPr>"
                        f"<m:deg>{deg_xml}</m:deg><m:e>{rad_xml}</m:e></m:rad>"
                    )
                return (
                    '<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr>'
                    f"<m:deg/><m:e>{rad_xml}</m:e></m:rad>"
                )

            if cmd in {"bar", "overline"}:
                return _wrap_bar(self._parse_arg_xml(), pos="top")

            if cmd == "underline":
                return _wrap_bar(self._parse_arg_xml(), pos="bot")

            if cmd in _ACCENT_CHARS:
                return _wrap_acc(self._parse_arg_xml(), _ACCENT_CHARS[cmd])

            if cmd == "text" or cmd == "textrm":
                raw_txt = self._read_raw_braced()
                return _m_run(self._parse_text_content(raw_txt), normal=True)

            if cmd == "mathrm" or cmd == "operatorname":
                raw_txt = self._read_raw_braced()
                return _m_run(self._parse_text_content(raw_txt), style="p")

            if cmd == "mathbf" or cmd == "boldsymbol":
                raw_txt = self._read_raw_braced()
                if "\\" in raw_txt or "_" in raw_txt or "^" in raw_txt:
                    inner = _parse_fragment(raw_txt)
                    return inner
                return _m_run(raw_txt, style="b")

            if cmd == "mathit":
                raw_txt = self._read_raw_braced()
                return _m_run(raw_txt, style="i")

            if cmd == "mathcal":
                raw_txt = self._read_raw_braced().strip()
                mapped = "".join(_MATHCAL_MAP.get(c, c) for c in raw_txt)
                return _m_run(mapped, style="p")

            if cmd in _NARY_OPERATORS:
                return self._parse_nary(_NARY_OPERATORS[cmd])

            if cmd in _UPRIGHT_FUNCTIONS:
                return _m_run(cmd, style="p")

            if cmd in _GREEK_AND_SYMBOLS:
                return _m_run(_GREEK_AND_SYMBOLS[cmd])

            if cmd == "limits" or cmd == "nolimits":
                return ""

            # Unknown command fallback: emit plain identifier text (no raw backslash)
            return _m_run(cmd, style="p")

        if ch in {"_", "^"}:
            # Stray script without explicit base — attach to empty base
            return ""

        # Plain character (digit, letter, operator, punctuation)
        self.pos += 1
        if ch == "-":
            return _m_run("−")
        if ch == "'":
            return _m_run("′")
        return _m_run(ch)

    def _parse_atom_with_scripts(self) -> Optional[str]:
        atom = self._parse_atom()
        if atom is None:
            return None
        # n-ary operators already consume their own sub/sup scripts internally.
        if atom.startswith("<m:nary>"):
            return atom
        sub_xml, sup_xml = self._parse_scripts()
        if sub_xml is not None or sup_xml is not None:
            return _wrap_scripts(atom, sub_xml, sup_xml)
        return atom

    def parse(self) -> str:
        parts: List[str] = []
        while self.pos < self.n:
            atom = self._parse_atom_with_scripts()
            if atom is None:
                break
            if atom:
                parts.append(atom)
        return "".join(parts)


def _parse_fragment(latex: str) -> str:
    """Convert a LaTeX math fragment into inner OMML XML."""
    cleaned = str(latex or "").strip()
    if not cleaned:
        return ""
    return _LatexToOmmlParser(cleaned).parse()


def latex_to_omml(latex: str, display: bool = False) -> str:
    """Convert a LaTeX equation string into Word OMML XML.

    Args:
        latex: LaTeX source (without surrounding ``$`` / ``$$`` delimiters).
        display: When ``True``, wraps ``<m:oMath>`` in ``<m:oMathPara>`` for
            centered display equations.

    Returns:
        Valid OMML XML snippet ready to place inside ``<w:p>``.
    """
    inner = _parse_fragment(latex)
    omath = f"<m:oMath>{inner}</m:oMath>"
    if display:
        return f"<m:oMathPara>{omath}</m:oMathPara>"
    return omath


def _split_inline_math(text: str) -> List[Tuple[str, str]]:
    """Split text into ``("text" | "math", segment)`` tuples on inline ``$...$``.

    Guards against currency amounts (e.g. ``$100`` or ``$5 to $10``), lone ``$``,
    escaped ``\\$``, and inline code spans containing backticks.
    """
    s = str(text or "")
    out: List[Tuple[str, str]] = []
    n = len(s)
    i = 0
    buf: List[str] = []

    def flush_text() -> None:
        if buf:
            out.append(("text", "".join(buf)))
            buf.clear()

    while i < n:
        ch = s[i]
        # Preserve inline code spans verbatim so `$var` inside code is untouched.
        if ch == "`":
            end_bt = s.find("`", i + 1)
            if end_bt != -1:
                buf.append(s[i : end_bt + 1])
                i = end_bt + 1
                continue
        if ch == "\\" and i + 1 < n and s[i + 1] == "$":
            buf.append("$")
            i += 2
            continue
        if ch == "$":
            # Skip double-dollar if encountered inline
            if i + 1 < n and s[i + 1] == "$":
                buf.append("$$")
                i += 2
                continue
            # Must not start with whitespace (currency/lone `$` guard)
            if i + 1 >= n or s[i + 1].isspace():
                buf.append("$")
                i += 1
                continue
            # Find matching closing `$`
            j = i + 1
            found = -1
            while j < n:
                if s[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if s[j] == "$":
                    found = j
                    break
                if s[j] == "\n":
                    break
                j += 1
            if found != -1:
                candidate = s[i + 1 : found]
                # Reject empty spans, trailing space before closing `$`, or
                # pure currency patterns like "$100 to $200" where candidate ends
                # with space or starts with digits followed by space/words.
                is_currency = bool(re.match(r"^\d[\d,.]*\s+[A-Za-z]", candidate))
                if (
                    candidate
                    and not candidate[-1].isspace()
                    and not is_currency
                ):
                    flush_text()
                    out.append(("math", candidate))
                    i = found + 1
                    continue
            buf.append("$")
            i += 1
            continue
        buf.append(ch)
        i += 1

    flush_text()
    return out


_INLINE_MD_TOKEN_RE = re.compile(
    r"(`[^`]+`|\*\*[^*]+\*\*|__[^_]+__|\[[^\]]+\]\([^)]+\)|(?<!\*)\*(?!\s)[^*]+(?<!\s)\*(?!\*)|<br\s*/?>)",
    flags=re.IGNORECASE,
)


def _w_run(
    text: str,
    *,
    bold: bool = False,
    italic: bool = False,
    code: bool = False,
) -> str:
    """Build one WordprocessingML ``<w:r>`` run preserving whitespace and UTF-8."""
    if not text:
        return ""
    rpr_parts: List[str] = []
    if code:
        rpr_parts.append('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/>')
        rpr_parts.append('<w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>')
    if bold:
        rpr_parts.append("<w:b/><w:bCs/>")
    if italic:
        rpr_parts.append("<w:i/><w:iCs/>")
    rpr = f"<w:rPr>{''.join(rpr_parts)}</w:rPr>" if rpr_parts else ""
    return f'<w:r>{rpr}<w:t xml:space="preserve">{_xe(text)}</w:t></w:r>'


def _render_prose_to_w_runs(text: str, base_bold: bool = False) -> str:
    """Render inline Markdown prose (bold, italic, code, links) into ``<w:r>`` runs."""
    parts: List[str] = []
    pos = 0
    for m in _INLINE_MD_TOKEN_RE.finditer(text):
        if m.start() > pos:
            parts.append(_w_run(text[pos : m.start()], bold=base_bold))
        tok = m.group(0)
        if tok.lower().startswith("<br"):
            parts.append("<w:r><w:br/></w:r>")
        elif tok.startswith("`") and tok.endswith("`"):
            parts.append(_w_run(tok[1:-1], bold=base_bold, code=True))
        elif (tok.startswith("**") and tok.endswith("**")) or (
            tok.startswith("__") and tok.endswith("__")
        ):
            parts.append(_w_run(tok[2:-2], bold=True))
        elif tok.startswith("["):
            lm = re.match(r"^\[([^\]]+)\]\(([^)]+)\)$", tok)
            if lm:
                parts.append(_w_run(f"{lm.group(1)} ({lm.group(2)})", bold=base_bold))
            else:
                parts.append(_w_run(tok, bold=base_bold))
        elif tok.startswith("*") and tok.endswith("*"):
            parts.append(_w_run(tok[1:-1], bold=base_bold, italic=True))
        else:
            parts.append(_w_run(tok, bold=base_bold))
        pos = m.end()
    if pos < len(text):
        parts.append(_w_run(text[pos:], bold=base_bold))
    return "".join(parts)


def render_inline_markdown_to_ooxml(text: str, base_bold: bool = False) -> str:
    """Render inline Markdown with embedded ``$...$`` equations to OOXML + OMML."""
    out: List[str] = []
    for kind, seg in _split_inline_math(text):
        if kind == "math":
            out.append(latex_to_omml(seg, display=False))
        else:
            out.append(_render_prose_to_w_runs(seg, base_bold=base_bold))
    return "".join(out)


def parse_markdown_blocks_with_math(markdown_text: str) -> List[Dict[str, Any]]:
    """Parse Markdown into Word-writable blocks, extracting ``$$...$$`` display math."""
    blocks: List[Dict[str, Any]] = []
    table_rows: List[List[str]] = []
    para_lines: List[str] = []
    in_fence = False
    in_math = False
    math_lines: List[str] = []

    def flush_table() -> None:
        if table_rows:
            blocks.append({"type": "table", "rows": [list(row) for row in table_rows]})
            table_rows.clear()

    def flush_para() -> None:
        if para_lines:
            blocks.append({"type": "paragraph", "text": " ".join(para_lines)})
            para_lines.clear()

    for raw_line in str(markdown_text or "").replace("\r\n", "\n").split("\n"):
        line = raw_line.rstrip()
        stripped = line.strip()

        if in_math:
            if stripped.endswith("$$"):
                before = stripped[:-2].strip()
                if before:
                    math_lines.append(before)
                latex = "\n".join(math_lines).strip()
                math_lines.clear()
                in_math = False
                if latex:
                    blocks.append({"type": "math_display", "latex": latex})
            else:
                math_lines.append(stripped)
            continue

        if stripped.startswith("```"):
            flush_para()
            flush_table()
            in_fence = not in_fence
            continue
        if in_fence:
            blocks.append({"type": "code", "text": stripped})
            continue

        # Single-line or multi-line display equation block $$ ... $$
        if stripped.startswith("$$"):
            flush_para()
            flush_table()
            rest = stripped[2:].strip()
            if rest.endswith("$$") and len(rest) >= 2:
                latex = rest[:-2].strip()
                if latex:
                    blocks.append({"type": "math_display", "latex": latex})
            else:
                in_math = True
                if rest:
                    math_lines.append(rest)
            continue

        if stripped.startswith("|"):
            flush_para()
            if _DOC_TABLE_SEPARATOR_RE.match(stripped):
                continue
            table_rows.append([cell.strip() for cell in stripped.strip("|").split("|")])
            continue
        flush_table()
        if not stripped:
            flush_para()
            continue
        if len(stripped) >= 3 and set(stripped) <= {"-", "*", "_"}:
            flush_para()
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            flush_para()
            blocks.append(
                {
                    "type": "heading",
                    "level": len(heading.group(1)),
                    "text": heading.group(2).strip(),
                }
            )
            continue
        if stripped.startswith(">"):
            flush_para()
            blocks.append({"type": "paragraph", "text": stripped.lstrip("> ").strip()})
            continue
        bullet = re.match(r"^([-*+])\s+(.*)$", stripped)
        if bullet:
            flush_para()
            indent = len(line) - len(line.lstrip(" "))
            blocks.append(
                {
                    "type": "bullet",
                    "level": min(indent // 2, 3),
                    "text": bullet.group(2).strip(),
                }
            )
            continue
        numbered = re.match(r"^(\d+)[.)]\s+(.*)$", stripped)
        if numbered:
            flush_para()
            indent = len(line) - len(line.lstrip(" "))
            blocks.append(
                {
                    "type": "bullet",
                    "level": min(indent // 2, 3),
                    "text": f"{numbered.group(1)}. {numbered.group(2).strip()}",
                }
            )
            continue
        para_lines.append(stripped)

    if in_math and math_lines:
        blocks.append({"type": "math_display", "latex": "\n".join(math_lines).strip()})
    flush_para()
    flush_table()
    return blocks


def _paragraph_xml_omml(
    text: str,
    *,
    style: Optional[str] = None,
    bold: bool = False,
    indent_twips: int = 0,
    plain_code: bool = False,
) -> str:
    """Build one ``<w:p>`` element with inline Markdown and native OMML math."""
    properties: List[str] = []
    if style:
        properties.append(f'<w:pStyle w:val="{style}"/>')
    if indent_twips > 0:
        properties.append(f'<w:ind w:left="{int(indent_twips)}"/>')
    ppr = f"<w:pPr>{''.join(properties)}</w:pPr>" if properties else ""
    if not text:
        return f"<w:p>{ppr}</w:p>"
    if plain_code:
        return f"<w:p>{ppr}{_w_run(text, bold=bold, code=False)}</w:p>"
    inner = render_inline_markdown_to_ooxml(text, base_bold=bold)
    return f"<w:p>{ppr}{inner}</w:p>"


def _display_math_paragraph_xml(latex: str) -> str:
    """Build a centered display-equation paragraph containing ``<m:oMathPara>``."""
    ppr = (
        '<w:pPr><w:spacing w:before="80" w:after="80"/>'
        '<w:jc w:val="center"/></w:pPr>'
    )
    return f"<w:p>{ppr}{latex_to_omml(latex, display=True)}</w:p>"


def _table_xml_omml(rows: List[List[str]], header_bold: bool = True) -> str:
    """Build a bordered ``<w:tbl>`` supporting inline OMML inside cells."""
    if not rows:
        return ""
    columns = max(len(row) for row in rows) or 1
    borders = "".join(
        f'<w:{edge} w:val="single" w:sz="6" w:space="0" w:color="BFBFBF"/>'
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV")
    )
    parts: List[str] = [
        '<w:tbl><w:tblPr><w:tblW w:w="5000" w:type="pct"/>'
        f"<w:tblBorders>{borders}</w:tblBorders></w:tblPr>"
    ]
    for row_index, row in enumerate(rows):
        cells = list(row) + [""] * (columns - len(row))
        parts.append("<w:tr>")
        for cell in cells:
            parts.append(
                '<w:tc><w:tcPr><w:tcW w:w="0" w:type="auto"/></w:tcPr>'
                + _paragraph_xml_omml(
                    cell,
                    style="TableText",
                    bold=bool(header_bold and row_index == 0),
                )
                + "</w:tc>"
            )
        parts.append("</w:tr>")
    parts.append("</w:tbl>")
    return "".join(parts)


def build_omml_document_xml(blocks: List[Dict[str, Any]], title: str = "") -> str:
    """Render parsed Markdown blocks into ``word/document.xml`` with OMML math."""
    body: List[str] = []
    leading_heading = ""
    if blocks:
        first_block = blocks[0]
        if first_block.get("type") == "heading" and int(first_block.get("level") or 0) == 1:
            leading_heading = str(first_block.get("text", "")).strip()
    if title and title.strip() != leading_heading:
        body.append(_paragraph_xml_omml(title, style="Title"))
    for block in blocks:
        btype = block.get("type")
        if btype == "heading":
            level = min(max(int(block.get("level") or 1), 1), 4)
            body.append(
                _paragraph_xml_omml(str(block.get("text", "")), style=f"Heading{level}")
            )
        elif btype == "bullet":
            level = int(block.get("level") or 0)
            marker = "•" if level == 0 else "◦"
            body.append(
                _paragraph_xml_omml(
                    f"{marker} {block.get('text', '')}",
                    style="ListParagraph",
                    indent_twips=360 + 360 * level,
                )
            )
        elif btype == "math_display":
            body.append(_display_math_paragraph_xml(str(block.get("latex", ""))))
        elif btype == "table":
            table_xml = _table_xml_omml(block.get("rows") or [])
            if table_xml:
                body.append(table_xml)
                # Word merges two adjacent tables; spacer keeps them apart.
                body.append("<w:p/>")
        elif btype == "code":
            body.append(
                _paragraph_xml_omml(
                    str(block.get("text", "")), style="CodeBlock", plain_code=True
                )
            )
        else:
            body.append(_paragraph_xml_omml(str(block.get("text", ""))))

    section_properties = (
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" '
        'w:header="709" w:footer="709" w:gutter="0"/></w:sectPr>'
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{W_NS}" xmlns:m="{M_NS}">'
        f"<w:body>{''.join(body)}{section_properties}</w:body></w:document>"
    )
