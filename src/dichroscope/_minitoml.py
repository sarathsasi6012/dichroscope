"""Minimal TOML reader used only when neither tomllib (Python >= 3.11) nor tomli is installed.
Supports what the dichroscope files use: [tables], [a.b] tables, key = value with strings ("..." / '...'),
multi-line \"\"\" strings (with line-ending backslashes), numbers, booleans, arrays and inline tables, comments."""
import re


def _strip_comment(line):
    out, q = [], None
    for ch in line:
        if q:
            out.append(ch)
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch
            out.append(ch)
        elif ch == "#":
            break
        else:
            out.append(ch)
    return "".join(out).strip()


def _value(s):
    s = s.strip()
    v, rest = _parse(s, 0)
    return v


def _parse(s, i):
    while s[i] in " \t":
        i += 1
    c = s[i]
    if c == '"':
        j = i + 1
        buf = []
        while s[j] != '"':
            if s[j] == "\\":
                buf.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(s[j + 1], s[j + 1]))
                j += 2
            else:
                buf.append(s[j])
                j += 1
        return "".join(buf), j + 1
    if c == "'":
        j = s.index("'", i + 1)
        return s[i + 1:j], j + 1
    if c == "[":
        arr, i = [], i + 1
        while True:
            while s[i] in " \t,\n":
                i += 1
            if s[i] == "]":
                return arr, i + 1
            v, i = _parse(s, i)
            arr.append(v)
    if c == "{":
        d, i = {}, i + 1
        while True:
            while s[i] in " \t,":
                i += 1
            if s[i] == "}":
                return d, i + 1
            m = re.match(r'\s*("[^"]*"|\'[^\']*\'|[\w\-+]+)\s*=', s[i:])
            k = m.group(1).strip("\"'")
            v, i = _parse(s, i + m.end())
            d[k] = v
    m = re.match(r"[^,\]\}\s]+", s[i:])
    tok = m.group(0)
    if tok in ("true", "false"):
        return tok == "true", i + len(tok)
    t = tok.replace("_", "")
    for conv in (int, lambda x: int(x, 0), float):        # 12, 0x10 / 0o7 / 0b1, 1.5e3, inf, nan
        try:
            return conv(t), i + len(tok)
        except ValueError:
            pass
    raise ValueError(f"unsupported TOML value {tok!r} (dates are not supported by this minimal reader)")


def _depth(val):
    """Open [ and { outside strings (a bracket inside "a[b" does not count)."""
    d, q = 0, None
    for ch in val:
        if q:
            q = None if ch == q else q
        elif ch in "\"'":
            q = ch
        elif ch in "[{":
            d += 1
        elif ch in "]}":
            d -= 1
    return d


def _keys(s):
    """Dotted key -> parts, dots inside quotes kept: beamtimes."BT1.a" -> ['beamtimes', 'BT1.a']."""
    return [x.strip().strip("\"'") for x in re.findall(r"\"[^\"]*\"|'[^']*'|[^.]+", s) if x.strip()]


def loads(text):
    try:
        return _loads(text)
    except (IndexError, AttributeError, ValueError) as e:
        raise ValueError(f"TOML not understood by the minimal reader ({e}); install tomli "
                         "(pip install tomli) or use Python >= 3.11") from None


def _loads(text):
    root, cur = {}, None
    cur = root
    lines = text.splitlines()
    k = 0
    while k < len(lines):
        raw = lines[k]
        k += 1
        if raw.strip().startswith("#"):
            continue
        line = raw.strip() if re.match(r'^[^#]*=\s*"""', raw) else _strip_comment(raw)
        if not line:
            continue
        if line.startswith("[["):
            raise ValueError("arrays of tables [[...]] are not supported")
        m = re.match(r"^\[(.+)\]$", line)
        if m:
            cur = root
            for part in _keys(m.group(1)):
                cur = cur.setdefault(part, {})
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        if val.startswith("\'\'\'"):
            raise ValueError("multi-line literal strings \'\'\' are not supported")
        if val.startswith('"""'):
            body = val[3:]
            while '"""' not in body:
                body += "\n" + lines[k]
                k += 1
            body = body[:body.index('"""')]
            body = re.sub(r"\\n\s*", "", body)
            cur[key.strip("\"'")] = body.lstrip("\n")
            continue
        while _depth(val) > 0:
            val += " " + _strip_comment(lines[k])
            k += 1
        target = cur
        parts = _keys(key)
        for p in parts[:-1]:
            target = target.setdefault(p, {})
        target[parts[-1]] = _value(val)
    return root


def load(f):
    return loads(f.read().decode("utf-8"))
