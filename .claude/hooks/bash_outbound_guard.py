#!/usr/bin/env python3
"""PreToolUse hook for Bash: block shell commands that would move private research off the machine.

Defence in depth, not a sandbox: a determined program can always reach the network some other
way (see "Known limits" below). The structural controls are described in
docs/infra/outbound_threat_model.md (separate private repository, git hooks and CI, no-network
sandbox for untrusted code). This hook catches the common accidental paths:

  1. a network-capable command line that also names a path inside private/ (curl -d @private/x,
     cat private/x | gh ..., scp private/x host:, git -C private push, sh -c '... private ...');
  2. a network-capable command run with its working directory inside private/;
  3. a network-capable command line whose text, or a file it uploads, contains a private
     denylist term;
  4. staging private/ into the public repository (git add private, git add -f private/x,
     git add -f . / -A / -fA / ./ / :/);
  5. git push to an explicit URL (pushes go to the configured origin only);
  6. publishing commands (hf upload, gh gist create, gh release create/upload, gh repo create
     without --private): publication needs the owner's approval (publication-prep skill);
  7. piping downloaded content into a shell or interpreter (curl ... | sh).

How "names a path inside private/" is decided. Two independent checks; either one blocks:
  * Text check (conservative, a superset of the previous regex): the word "private" (any case)
    followed by a path separator, or standing alone as a word, anywhere in the command line,
    including inside quotes, sh -c / eval strings and inline Python. The only text removed first
    is the value of a commit or PR message option (git commit/tag -m, gh pr|issue --title/--body),
    and only when the whole command line contains nothing that could execute or that the small
    bash lexer here does not model: no $( or backticks, no ${, no $'..', no comments, no
    unquoted < > ( ) (redirections, subshells, function definitions), no heredoc other than the
    exact "$(cat <<'EOF' ... EOF)" message form (whose body must not contain the delimiter line),
    balanced quotes, under 32 KB, and every command on the line starts with git, gh or cd (so
    nothing earlier can redefine them). Command heads are found by that quote-aware lexer, not
    by splitting inside quotes. Such text cannot execute or read files, so prose like
    "fix private sync" in a commit message no longer blocks a push.
  * Fail closed: any internal error blocks the command; network-capable command lines over
    32 KB are refused.
  * Path check: every token (quote-aware, split at shell operators) is resolved after expanding
    ~ and $VARS and following symlinks; a token inside <project>/private blocks (absolute paths,
    symlinks, ../ forms, $HOME/... forms). Globs are expanded in network-capable segments.

There is no exemption for scripts/private_sync.py: its invocation names no private path, and
its own git subprocesses are not Bash tool calls. Exit 2 blocks the call and returns the reason
to Claude. Stdlib only.

Known limits (shared with the previous version; covered by the other controls): runtime string
construction ($'\\x70rivate', ${X:-private}, D=priv; ${D}ate, p{rivate,}, Python string
concatenation), copies or links made by an earlier command, and programs that open the network
without a recognisable tool name.
"""

import glob
import itertools
import json
import os
import re
import shlex
import sys
from pathlib import Path

_GIT_OPTS = r"(?:\s+(?:-[Cc]\s+\S+|--?[\w-]+(?:=\S+)?))*"
NET_TOOLS = re.compile(
    r"(?<![\w/.-])(curl|wget|nc|ncat|netcat|socat|ssh|scp|sftp|rsync|ftp|telnet|gh|hf|"
    r"huggingface-cli|edgecoder-mcp|aws|gsutil|gcloud|bq|az|rclone|colab|ngrok|"
    r"git" + _GIT_OPTS + r"\s+(?:push|send-email|fetch|pull|clone|ls-remote|"
    r"remote\s+(?:add|set-url)))(?![\w-])"
)
NET_CODE = re.compile(
    r"(urllib|requests\.|httpx|aiohttp|http\.client|socket\.|fetch\(|/dev/tcp/|"
    r"smtplib|ftplib|paramiko|litsearch|mcp_client)"
)
# "private" as a path component or a bare word. Not matched: private_sync, Edgecoder-Private,
# .private (jq), private=true (gh api -F), privately. A short option glued to it (-Tprivate/x)
# is matched.
PRIVATE_TEXT = re.compile(
    r"(?:(?<![\w.=-])|(?<=\s-[A-Za-z]))private"
    r"(?=[/\\\s'\"`)\]};:,|&<>*?]|$)",
    re.IGNORECASE,
)
PUBLISH = re.compile(
    r"(?<![\w-])(hf\s+upload|huggingface-cli\s+upload|hf\s+repo\s+create|gh\s+gist\s+create|"
    r"gh\s+release\s+(?:create|upload)|twine\s+upload|npm\s+publish)"
)
GH_REPO_CREATE = re.compile(r"gh\s+repo\s+create(?![^|;&]*--private)")
PIPE_TO_SHELL = re.compile(r"(curl|wget)[^|;&]*\|\s*(?:sudo\s+)?(sh|bash|zsh|python3?|perl)\b")
FILE_ARG = re.compile(
    r"(?:=@|=<|\s@|--input\s+|--data-binary\s+@|-T\s*|--upload-file\s+|<\s*)([^\s;&|<>]+)"
)
SEGMENT_SPLIT = re.compile(r"\|\||&&|\$\(|[;&|\n()`]")
URL_PREFIX = re.compile(r"^(?:https?://|git@|ssh://|[\w.-]+@[\w.-]+:)")
GLOB_CHARS = re.compile(r"[*?\[]")
FORCED_ADD_SUBST = re.compile(
    r"git\b[^;&|\n]*?\sadd\b(?=[^;&|\n]*\s(?:--force|-[A-Za-z]*f[A-Za-z]*)\b)[^;&|\n]*(?:\$\(|`)"
)

# Literal message values of commit / PR commands (see module docstring).
MAX_GLOB_MATCHES = 2_000  # bounds hook time on patterns like /*/*/*/*/*
MAX_CHECKED = 32_768  # longer network-capable command lines are refused rather than half-checked
HEREDOC_MSG = re.compile(r"\"\$\(cat <<'(\w+)'\n(.*?)\n\1\n\)\"", re.DOTALL)
MSG_OPTS = ("-m", "--message", "--body", "-b", "--title", "-t")
_PH = "\x00MSGHEREDOC\x00"


class _Refuse(Exception):
    pass


def denylist(root: Path) -> list[str]:
    path = Path(os.environ.get("EDGECODER_MCP_DENYLIST", root / "private/mcp_denylist.txt"))
    if not path.exists():
        return []
    terms = (ln.split("#", 1)[0].strip().lower() for ln in path.read_text().splitlines())
    return [t for t in terms if t]


def _lex(s: str) -> list[tuple[int, int, int]] | None:
    """Split s into words as bash would, as (start, end, segment) spans. Returns None if s uses
    anything this lexer does not model outside single quotes: command substitution ($( or
    backticks), $'..', comments, heredocs, or unbalanced quotes. Single pass, linear time."""
    words: list[tuple[int, int, int]] = []
    i, n, seg, start, quote = 0, len(s), 0, None, None
    while i < n:
        c = s[i]
        if quote == "'":
            quote = None if c == "'" else quote
            i += 1
            continue
        if quote == '"':
            if c == "\\":
                i += 2
                continue
            if c == "`" or (c == "$" and s[i + 1:i + 2] in ("(", "{")):
                return None
            quote = None if c == '"' else quote
            i += 1
            continue
        if c == "\\":
            start = i if start is None else start
            i += 2
            continue
        if c in "<>()":
            return None
        if c in " \t;&|\n":
            if start is not None:
                words.append((start, i, seg))
                start = None
            if c in ";&|\n":
                seg += 1
            i += 1
            continue
        if c == "`" or (c == "#" and start is None) or (c == "$" and s[i + 1:i + 2] in ("(", "'", "{")):
            return None
        start = i if start is None else start
        if c in "'\"":
            quote = c
        i += 1
    if quote:
        return None
    if start is not None:
        words.append((start, n, seg))
    return words


def _word(text: str) -> str:
    try:
        parts = shlex.split(text, posix=True)
    except ValueError:
        return text
    return parts[0] if len(parts) == 1 else text


def _is_message_cmd(ws: list[str]) -> bool:
    if ws[:1] == ["gh"]:
        return len(ws) > 2 and ws[1] in ("pr", "issue") and \
            ws[2] in ("create", "comment", "edit", "review")
    if ws[:1] != ["git"]:
        return False
    i = 1
    while i < len(ws) and ws[i].startswith("-"):
        i += 2 if ws[i] in ("-C", "-c") else 1
    return i < len(ws) and ws[i] in ("commit", "tag")


def redact_messages(cmd: str) -> str:
    """Replace literal commit/PR message values with MSG. Done only when the whole command line
    is free of constructs that could execute (see _lex), the message belongs to a git commit/tag
    or gh pr|issue command, and every recognised heredoc message is consumed as such a value.
    Otherwise the command is returned unchanged and checked in full."""
    if len(cmd) > MAX_CHECKED or _PH in cmd:
        return cmd

    def sub(m: re.Match) -> str:
        if m.group(1) in m.group(2).split("\n"):
            raise _Refuse  # bash would end the heredoc early; the rest would execute
        return _PH

    try:
        text = HEREDOC_MSG.sub(sub, cmd)
    except _Refuse:
        return cmd
    spans = _lex(text)
    if spans is None:
        return cmd
    by_seg: dict[int, list[tuple[int, int]]] = {}
    for a, b, g in spans:
        by_seg.setdefault(g, []).append((a, b))
    marked: list[tuple[int, int, str]] = []
    if any(_word(text[sp[0][0]:sp[0][1]]) not in ("git", "gh", "cd") for sp in by_seg.values()):
        return cmd  # something on the line could redefine git or gh (function, alias, source, X=)
    for seg_spans in by_seg.values():
        ws = [_word(text[a:b]) for a, b in seg_spans]
        if not _is_message_cmd(ws):
            continue
        for j, w in enumerate(ws):
            a, b = seg_spans[j]
            if w in MSG_OPTS and j + 1 < len(ws):
                marked.append((*seg_spans[j + 1], "MSG"))
            elif w.startswith(("--message=", "--body=", "--title=")):
                marked.append((a, b, w.split("=", 1)[0] + "=MSG"))
    out, pos = [], 0
    for a, b, rep in sorted(set(marked)):
        if a < pos:
            continue
        out.append(text[pos:a])
        out.append(rep)
        pos = b
    out.append(text[pos:])
    result = "".join(out)
    return cmd if _PH in result else result


def segments(cmd: str) -> list[str]:
    """Segments split at shell operators. Two splitters, unioned: a quote-aware shlex pass and a
    regex pass (which also splits inside quotes, so sh -c '...' contents become segments)."""
    segs = [s for s in SEGMENT_SPLIT.split(cmd) if s.strip()]
    try:
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=";&|()<>")
        lex.whitespace_split = True
        lex.commenters = ""
        cur: list[str] = []
        for tok in lex:
            if tok and all(ch in ";&|()" for ch in tok):
                if cur:
                    segs.append(shlex.join(cur))
                cur = []
            else:
                cur.append(tok)
        if cur:
            segs.append(shlex.join(cur))
    except ValueError:
        pass
    return segs


def tokens(segment: str) -> list[str]:
    try:
        toks = shlex.split(segment, comments=False, posix=True)
    except ValueError:  # unbalanced quotes: fall back to whitespace split (errs towards matching)
        toks = segment.split()
    out = []
    for t in toks:  # also split glued redirections (<file, 0<file, >file)
        out.extend(p for p in re.split(r"\d*[<>]+", t) if p)
    return out


def _candidate(token: str) -> str:
    """The path-like part of an argument: strip key=, @ and < prefixes (body=@x, -d@x, a=<x)."""
    t = token.strip("'\"")
    if "=" in t and not t.startswith(("/", ".", "~", "$")):
        t = t.split("=", 1)[1]
    if t.startswith("-") and "@" in t:
        t = t.split("@", 1)[1]
    return t.lstrip("@<")


def _under(path: str, priv: Path) -> bool:
    """True if path resolves to priv or inside it. Compares by inode as well as by name, so a
    case-insensitive file system (Private/ on macOS) is handled."""
    try:
        real = Path(os.path.realpath(path))
    except (OSError, ValueError):
        return False
    if real == priv or priv in real.parents:
        return True
    try:
        pst = os.stat(priv)
    except (OSError, ValueError):
        return False
    for p in (real, *real.parents):
        try:
            st = os.stat(p)
        except (OSError, ValueError):
            continue
        if (st.st_ino, st.st_dev) == (pst.st_ino, pst.st_dev):
            return True
    return False


def is_private_path(token: str, root: Path, cwd: Path, expand_glob: bool = True) -> bool:
    t = _candidate(token)
    if not t or URL_PREFIX.match(t):
        return False
    if PRIVATE_TEXT.search(t):
        return True
    priv = Path(os.path.realpath(root / "private"))
    expanded = os.path.expanduser(os.path.expandvars(t))
    if PRIVATE_TEXT.search(expanded):
        return True
    full = expanded if os.path.isabs(expanded) else str(cwd / expanded)
    if GLOB_CHARS.search(expanded):
        if not expand_glob or token.startswith("-"):
            return False
        matches = itertools.islice(glob.iglob(full), MAX_GLOB_MATCHES)
        return any(_under(m, priv) for m in matches)
    return os.path.lexists(full) and _under(full, priv)


def _is_net(text: str) -> bool:
    return bool(NET_TOOLS.search(text) or NET_CODE.search(text))


def _git_args(toks: list[str]) -> tuple[str | None, str | None, list[str]]:
    """(effective git -C dir or None, subcommand, args) for a git invocation."""
    if not toks or os.path.basename(toks[0]) != "git":
        return None, None, []
    i, cdir = 1, None
    while i < len(toks) and toks[i].startswith("-"):
        if toks[i] in ("-C", "-c") and i + 1 < len(toks):
            if toks[i] == "-C":
                nxt = toks[i + 1]
                cdir = nxt if cdir is None or os.path.isabs(nxt) else os.path.join(cdir, nxt)
            i += 2
            continue
        i += 1
    if i >= len(toks):
        return cdir, None, []
    return cdir, toks[i], toks[i + 1:]


def _is_private_repo_dir(cdir: str, root: Path, cwd: Path) -> bool:
    """True only if cdir is exactly the private checkout (not private/.. or a subfolder)."""
    d = os.path.expanduser(os.path.expandvars(cdir))
    d = d if os.path.isabs(d) else str(cwd / d)
    try:
        return os.path.samefile(d, root / "private")
    except (OSError, ValueError):
        return False


_PATHSPEC_MAGIC = re.compile(r"^:(?:\([^)]*\)|[/!^]*)")


def _staging_reason(args: list[str], root: Path, cwd: Path) -> str | None:
    paths = [a for a in args if not a.startswith("-")]
    for a in paths:
        bare = _PATHSPEC_MAGIC.sub("", a)
        if is_private_path(a, root, cwd) or (bare and is_private_path(bare, root, cwd)):
            return ("staging private/ into the PUBLIC repository. private/ is a separate "
                    "repository: use scripts/private_sync.py")
    short = [a[1:] for a in args if re.fullmatch(r"-[A-Za-z]+", a)]
    forced = "--force" in args or any("f" in s for s in short)
    priv = root / "private"

    def contains_private(a: str) -> bool:  # a directory that contains private/ (e.g. $PWD)
        d = os.path.expanduser(os.path.expandvars(_PATHSPEC_MAGIC.sub("", a) or "."))
        d = d if os.path.isabs(d) else str(cwd / d)
        return os.path.isdir(d) and _under(str(priv), Path(os.path.realpath(d))) and \
            os.path.exists(priv)

    everything = (
        "--all" in args or any("A" in s for s in short)
        or any(a.startswith("--pathspec-from-file") for a in args)
        or any(a in (".", "./", "*") or _PATHSPEC_MAGIC.sub("", a) in ("", ".", "./")
               or contains_private(a) for a in paths)
    )
    if forced and everything:
        return ("force-staging everything would include ignored private/ content; "
                "stage explicit paths")
    return None


def verdict(cmd: str, root: Path, cwd: Path | None = None) -> str | None:
    """Return a reason to block, or None."""
    cwd = cwd or root
    if PIPE_TO_SHELL.search(cmd):
        return ("piping downloaded content into a shell or interpreter. Download to a file, "
                "review it, pin it, then run it (CLAUDE.md rule 8)")
    if PUBLISH.search(cmd) or GH_REPO_CREATE.search(cmd):
        return ("publishing to an external service needs the owner's explicit approval "
                "(publication-prep skill)")
    if len(cmd) > MAX_CHECKED and (_is_net(cmd) or re.search(r"\bgit\b", cmd)):
        return ("a network-capable or git command line longer than 32 KB cannot be checked; "
                "split it or put the data in a reviewed file")
    text = redact_messages(cmd)
    segs = segments(text)
    networked = _is_net(cmd)
    for seg in segs:
        cdir, sub, args = _git_args(tokens(seg))
        if sub in ("push", "send-email", "fetch", "pull", "clone", "ls-remote", "remote"):
            networked = True
        if sub == "push" and any(URL_PREFIX.match(a.split("=", 1)[-1]) for a in args):
            return "git push to an explicit URL; push only to the configured origin remote"
        if sub == "add":
            in_private_repo = _is_private_repo_dir(cdir or ".", root, cwd)
            if not in_private_repo:
                reason = _staging_reason(args, root, cwd)
                if reason:
                    return reason
    # Force-staging with arguments computed at run time ($(...), backticks) cannot be checked.
    if FORCED_ADD_SUBST.search(cmd):
        return ("force-staging with a command substitution cannot be checked; stage explicit "
                "paths")
    if not networked:
        return None
    if len(cmd) > MAX_CHECKED:
        return ("a network-capable command line longer than 32 KB cannot be checked; split it or "
                "put the data in a reviewed file")
    priv_reason = ("a network-capable command references private/. Private research leaves the "
                   "machine only through scripts/private_sync.py (verified private remote)")
    if _under(str(cwd), Path(os.path.realpath(root / "private"))):
        return ("a network-capable command run from inside private/. Use "
                "scripts/private_sync.py from the project root")
    if PRIVATE_TEXT.search(text):
        return priv_reason
    for seg in segs:
        seg_net = _is_net(seg) or seg.lstrip().startswith(("git", "cd ", "pushd "))
        if any(is_private_path(t, root, cwd, expand_glob=seg_net) for t in tokens(seg)):
            return priv_reason
    # Files the command uploads (curl -d @f, gh -F body=@f, -F a=<f, --input f, <f) are checked.
    extra = []
    for ref in FILE_ARG.findall(text):
        ref = ref.strip("'\"")
        if is_private_path(ref, root, cwd):
            return ("a network-capable command uploads a file from private/; use "
                    "scripts/private_sync.py")
        f = Path(os.path.expanduser(os.path.expandvars(ref)))
        f = f if f.is_absolute() else cwd / f
        try:
            if f.is_file() and f.stat().st_size < 2_000_000:
                extra.append(f.read_text(errors="ignore"))
        except OSError:
            pass
    low = "\n".join([cmd, *extra]).lower()
    for term in denylist(root):
        if term in low:
            return ("a network-capable command contains a private denylisted term. External "
                    "services get public identifiers only (CLAUDE.md rule 9)")
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    if payload.get("tool_name") != "Bash":
        return 0
    cmd = (payload.get("tool_input") or {}).get("command", "")
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", "."))
    cwd = Path(payload.get("cwd") or os.getcwd())
    try:
        reason = verdict(cmd, root, cwd)
    except Exception as exc:  # fail closed: an error must not let a command run
        reason = f"the outbound guard could not check this command ({type(exc).__name__})"
    if reason:
        print(f"Blocked Bash: {reason}. See docs/infra/outbound_threat_model.md.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
