"""Read a research index from the working tree without importing experiment code."""

import ast
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sqlite3
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
SERIES = {"F": "llm-fundamentals", "C": "column", "S": "thalamus-sorter", "V": "visual-motor-agent"}
REF = r"[FCSV]\d+(?:-CUDA|-GPU)?"
LINK = re.compile(r"\]\(([^)\s]+)\)")
CODE = {".py", ".c", ".h", ".cu", ".cuh", ".cpp", ".sh", ".js", ".rs", ".cc"}
SOURCE_NAME = re.compile(r"(?<![\w./-])([\w-]+(?:/[\w-]+)*\.(?:py|cu|cpp|sh|rs))\b")
MEMORY = ("REUSABLE_PREDICTORS.md", "OPEN_QUESTIONS.md", "DECISIONS.md")
TOOLBOX = "TOOLBOX.md"
BRIEF = "research_tools/BRIEF.md"


def slug(title):
    return re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")


def words(text):
    return " ".join(re.findall(r"\w+", text.lower().replace("_", " ")))


# Use only for partial matches. Keep identifiers and literal searches intact.
QUESTION_WORDS = set("""a an and are after at be been by before can did do does for from has have how i
if in into is it its more new of on or our should than that the these this to us was we what when where
which who why will with would just while already one out all so also only both get even still some them
much their""".split())


def search_hit(kind, key, item):
    summary = item.get("evidence") or item.get("excerpt") or item.get("text", "")
    return dict(kind=kind, key=key, title=item["title"], location=item["location"], text=excerpt(summary))


def all_words_match(term, names, body):
    """A long question needs one nearby match, even in a growing method catalog."""
    parts = set(term.split())
    required = parts.difference(" ".join(names).split())
    tokens = body.split()
    if not required.issubset(tokens):
        return False
    # Titles and aliases apply throughout the entry. A question assembled from
    # unrelated reports must not suppress full-text suggestions for that topic.
    if len(parts - QUESTION_WORDS) < 4 or len(tokens) <= 128 or not required:
        return True
    seen = {}
    width = max(128, len(term.split()))
    for position, token in enumerate(tokens):
        if token in required:
            seen[token] = position
            if len(seen) == len(required) and position - min(seen.values()) < width:
                return True
    return False


def suggestions(root, term, candidates):
    """Offer a few leads from full reports only after the normal lookup has failed."""
    terms = list(dict.fromkeys(w for w in term.split() if w not in QUESTION_WORDS and len(w) > 1))
    if len(terms) < 3:
        return []
    with closing(sqlite3.connect(":memory:")) as db:
        if not db.execute("SELECT sqlite_compileoption_used('ENABLE_FTS5')").fetchone()[0]:
            return []
        db.execute("CREATE VIRTUAL TABLE docs USING fts5(title, body, tokenize='porter unicode61')")
        for kind, _, item, names, body in candidates:
            if kind == "report":
                body = (root / item["location"]).read_text()
            db.execute("INSERT INTO docs VALUES (?,?)", (" ".join(names), body))

        # Abstain if a significant word is unknown. Never interpret user input as FTS syntax.
        matched = defaultdict(list)
        phrases = [f'"{w}"' for w in terms]
        for word, phrase in zip(terms, phrases):
            rows = db.execute("SELECT rowid FROM docs WHERE docs MATCH ?", (phrase,)).fetchall()
            if not rows:
                return []
            for (row,) in rows:
                matched[row].append(word)

        ranked = []
        query = """SELECT rowid FROM docs WHERE docs MATCH ?
                   ORDER BY bm25(docs, 4, 1), rowid"""
        for (row,) in db.execute(query, (" OR ".join(phrases),)):
            if len(matched[row]) < max(2, 0.35 * len(terms)):
                continue
            kind, key, item, _, _ = candidates[row - 1]
            hit = search_hit(kind, key, item)
            hit.update(partial=True, matched_terms=matched[row])
            ranked.append(hit)
    # Preserve the best two leads and include a method alongside individual reports.
    if not any(h["kind"] == "tool" for h in ranked[:3]):
        for i, hit in enumerate(ranked[3:], 3):
            if hit["kind"] == "tool":
                ranked.insert(2, ranked.pop(i))
                break
    return ranked


def report_id(value):
    """Accept short labels and the repository's padded series names."""
    m = re.fullmatch(r"(VM|TS|[FCSV])[-/]?(\d+)(-GPU|-CUDA)?", value.strip().upper())
    if m:
        prefix, number, suffix = m.groups()
        return {"VM": "V", "TS": "S"}.get(prefix, prefix) + str(int(number)) + (suffix or "")


def excerpt(text, size=215):
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = " ".join(text.replace("**", "").split())
    return text if len(text) <= size else text[:size].rsplit(" ", 1)[0] + "…"


def opening(text):
    for paragraph in re.split(r"\n\s*\n", text):
        line = paragraph.strip()
        if (len(line) >= 45 and not line.startswith(("#", "|", "!", "[", ">", chr(96) * 3))
                and not re.match(r"\*\*(Date|Status|Complete|Source|Plan|Setup|Results|In Progress)\b", line)):
            return excerpt(line)
    return ""


def local_links(source, text):
    for url in LINK.findall(text):
        path = unquote(url.split("#")[0])
        if not path or ":" in path or path.startswith("/"):
            continue
        name = os.path.normpath(os.path.join(os.path.dirname(source), path))
        if not name.startswith(("../", "data/")):
            yield name


def source_mentions(root, report, raw):
    """Older reports use filenames in command examples instead of Markdown links."""
    topic = report.parent.parent
    result = set()
    for token in set(SOURCE_NAME.findall(raw)):
        if "data" in Path(token).parts:
            continue
        bases = (root,) if token.startswith(topic.name + "/") else (
            report.parent, topic, topic / "dev", topic / "dev/src")
        matches = [base / token for base in bases if (base / token).is_file()]
        if len(matches) == 1:
            result.add(matches[0].relative_to(root).as_posix())
    return sorted(result)


def sections(text, level):
    headings = list(re.finditer(rf"^{'#' * level} (.+)$", text, re.M))
    for i, match in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        yield match.group(1), text[match.end():end], text.count("\n", 0, match.start()) + 1


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Repeated key in methods.json: {key}")
        result[key] = value
    return result


def validate_records(records):
    """Reject malformed records before using them to expand aliases or relationships."""
    def nonblank(value):
        return isinstance(value, str) and value.strip()

    if not isinstance(records, dict):
        raise ValueError("methods.json must map method slugs to records")
    for key, item in records.items():
        if not isinstance(item, dict):
            raise ValueError(f"{key} needs a method record")
        for field in ("inputs", "outputs", "evidence", "limits", "next"):
            if not nonblank(item.get(field)):
                raise ValueError(f"{key}.{field} needs text")
        for field in ("aliases", "code"):
            data = item.get(field)
            if not isinstance(data, list) or not data or not all(map(nonblank, data)):
                raise ValueError(f"{key}.{field} needs a nonempty list of strings")
        for field in ("negative", "related"):
            data = item.get(field)
            if (not isinstance(data, dict) or (field == "related" and not data)
                    or not all(map(nonblank, data.values()))):
                raise ValueError(f"{key}.{field} needs an object with a reason for each entry")


@lru_cache(maxsize=64)
def python_symbols(path):
    nodes = ast.parse(path.read_text(), filename=str(path)).body
    return {n.name: n.lineno for n in nodes if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))}


class Catalog:
    def __init__(self, root=ROOT):
        self.root = root
        self.issues = []
        self.tools = {}
        self.reports = {}
        self.notes = {}
        self.aliases = defaultdict(set)
        self.by_report = defaultdict(list)
        self.metadata = json.loads((root / "research_tools/methods.json").read_text(),
                                   object_pairs_hook=no_duplicates)
        validate_records(self.metadata)
        source = (root / TOOLBOX).read_text()
        paths = {}
        for label, path in re.findall(rf"^\[({REF})\]: (\S+)$", source, re.M):
            if path in paths or label in paths.values():
                self.issues.append(f"Repeated report definition: {label} {path}")
            paths[path] = label
        self._tools(source)
        self._reports(paths)
        self._notes(paths)
        self.issues.extend(self._inventory_errors(source))

    def _inventory_errors(self, source):
        """Check the totals advertised in the toolbox against the indexed working tree."""
        categories = {t["category"] for t in self.tools.values()}
        heading = f"{len(self.tools)} entries in {len(categories)} categories."
        if not any(line.startswith(heading) for line in source.splitlines()):
            yield f"{TOOLBOX}: update the method count to {heading}"
        coverage = source.partition("\n## Coverage\n")[2]
        total = f"**{len(self.reports)} numbered reports**"
        if total not in coverage:
            yield f"{TOOLBOX}: expected {total} in Coverage"
        for prefix, title in zip("SCFV", ("Sorting", "Columns", "LLM fundamentals", "Visual motor")):
            count = sum(label.startswith(prefix) for label in self.reports)
            if f"| {title} | {count} |" not in coverage:
                yield f"{TOOLBOX}: expected {count} reports for {title} in Coverage"

    def _tools(self, source):
        catalog = False
        for category, block, offset in sections(source, 2):
            if category == "How the tools fit together":
                catalog = True
                continue
            if category == "Research priorities":
                break
            if not catalog:
                continue
            for title, body, line in sections(block, 3):
                key = slug(title)
                if key in self.tools:
                    self.issues.append(f"Duplicate toolbox heading: {title}")
                body = body.split("[Back to the problem list]")[0].strip()
                labels = list(dict.fromkeys(re.findall(rf"\[({REF})\]", body)))
                for label in labels:
                    self.by_report[label].append(key)
                record = self.metadata.get(key, {})
                self.tools[key] = dict(title=title, category=category, text=body,
                                       location=f"{TOOLBOX}:{offset + line - 1}", reports=labels, **record)
                for name in [title, *record.get("aliases", [])]:
                    self.aliases[words(name)].add(key)

    def _reports(self, paths):
        for prefix, folder in SERIES.items():
            for path in sorted((self.root / folder).glob("[0-9]*/README.md")):
                name = path.relative_to(self.root).as_posix()
                number = int(path.parent.name[:5])
                label = paths.get(name)
                if not label or label.split("-")[0] != prefix + str(number):
                    self.issues.append(f"Missing or incorrect report definition: {name}")
                    continue
                raw = path.read_text()
                heading = re.search(r"^# (.+)$", raw, re.M)
                title = heading.group(1) if heading else path.parent.name
                links = set(local_links(name, raw))
                code = sorted(p for p in links if Path(p).suffix in CODE and (self.root / p).is_file())
                mentions = [] if code else source_mentions(self.root, path, raw)
                plans = sorted(p for p in links if "/tasks/" in p and (self.root / p).is_file())
                citations = sorted(paths[p] for p in links if p in paths and p != name)
                makefile = path.with_name("Makefile")
                if not code and not mentions and makefile.is_file():
                    mentions = source_mentions(self.root, path, makefile.read_text())
                self.reports[label] = dict(title=title, location=name, excerpt=opening(raw), code=code,
                                           plans=plans, mentions=mentions, cites=citations, tools=self.by_report[label],
                                           makefile=makefile.relative_to(self.root).as_posix() if makefile.is_file() else None)
        for label in (set(paths.values()) | self.by_report.keys()) - self.reports.keys():
            self.issues.append(f"Unresolved report: {label}")

    def _notes(self, paths):
        for name in MEMORY:
            for title, body, line in sections((self.root / name).read_text(), 2):
                labels = sorted({paths[p] for p in local_links(name, body) if p in paths})
                self.notes[f"{name}#{slug(title)}"] = dict(title=title, location=f"{name}:{line}",
                                                          reports=labels, text=body.strip())

    def entrypoint(self, code):
        file, _, symbol = code.partition(":")
        if Path(file).is_absolute() or ".." in Path(file).parts or not (self.root / file).is_file():
            raise ValueError(f"Missing code file: {file}")
        if not symbol:
            return file
        line = python_symbols(self.root / file).get(symbol)
        if not line:
            raise ValueError(f"Missing symbol: {code}")
        return f"{file}:{line} ({symbol})"

    def brief(self, short=False):
        """Combine one reviewed lesson per category with the live toolbox headings."""
        methods = defaultdict(list)
        evidence = defaultdict(set)
        for tool in self.tools.values():
            category = tool["category"]
            methods[category].append(tool["title"])
            evidence[category].update(tool["reports"])
        source = (self.root / BRIEF).read_text()
        intro, body = source.split("\n- **", 1)
        body, end = body.split("\n\n## ", 1)
        rows = {}
        for line in ("- **" + body).splitlines():
            match = re.fullmatch(r"- \*\*(.+?)\*\* (.+) \(([^()]+)\)\.", line)
            if not match:
                raise ValueError(f"Malformed brief entry: {line}")
            category, rule, labels = match.groups()
            if category not in methods or category in rows:
                raise ValueError(f"Unknown or repeated brief category: {category}")
            for label in labels.split():
                if label not in evidence[category] or label not in self.reports:
                    raise ValueError(f"{category} has no evidence for {label}")
            rows[category] = dict(rule=rule, reports=labels.split())
            if not short:
                rows[category]["methods"] = methods[category]
        missing = methods.keys() - rows.keys()
        if missing:
            raise ValueError("Missing brief categories: " + ", ".join(sorted(missing)))
        return dict(intro=intro.rstrip(), categories=rows, combine="## " + end.rstrip())

    def check(self):
        errors = list(self.issues)
        errors.extend(self._guide_errors())
        try:
            self.brief()
        except (OSError, ValueError) as exc:
            errors.append(f"{BRIEF}: {exc}")
        for label, report in self.reports.items():
            if not report["tools"]:
                errors.append(f"No toolbox method cites {label}")
        for key, tool in self.tools.items():
            if not tool["reports"]:
                errors.append(f"{key} needs at least one report")
        for key, item in self.metadata.items():
            if key not in self.tools:
                errors.append(f"Unknown method: {key}")
                continue
            for code in item.get("code", []):
                try:
                    self.entrypoint(code)
                except (ValueError, SyntaxError) as exc:
                    errors.append(f"{key}: {exc}")
            for label in item.get("negative", {}):
                if label not in self.tools[key]["reports"]:
                    errors.append(f"{key} does not cite {label}")
            for label in re.findall(rf"\b({REF})\b", item.get("evidence", "")):
                if label not in self.reports:
                    errors.append(f"{key} names an unknown report: {label}")
            for dest in item.get("related", {}):
                if dest not in self.tools or dest == key:
                    errors.append(f"{key} has invalid relation: {dest}")
        return sorted(errors)

    def _guide_errors(self):
        """Check local links in the research guides. Leave external URLs and NAS paths alone."""
        anchors = {}
        for name in (*MEMORY, TOOLBOX, "AGENTS.md", "research_tools/README.md"):
            for url in LINK.findall((self.root / name).read_text()):
                path, _, target = unquote(url).partition("#")
                if path.startswith("/") or ":" in path:
                    continue
                dest = Path(os.path.normpath((self.root / name).parent / path)) if path else self.root / name
                if not dest.is_relative_to(self.root) or not dest.exists():
                    yield f"{name} has a broken link: {url}"
                elif target and dest.suffix == ".md":
                    if dest not in anchors:
                        anchors[dest] = {slug(h) for h in re.findall(r"^#+ (.+)$", dest.read_text(), re.M)}
                    if target not in anchors[dest]:
                        yield f"{name} has a broken heading link: {url}"

    def tool_key(self, name):
        if name in self.tools:
            return name
        term = words(name)
        choices = sorted(self.aliases.get(term, [])) or [
            key for key, t in self.tools.items() if term and term in words(t["title"])]
        if len(choices) == 1:
            return choices[0]
        hint = ", ".join(choices[:5]) or "use ./research find to search"
        raise ValueError(f"Expected a unique method for {name!r}. Try {hint}")

    def require_report(self, name):
        label = report_id(name)
        if label not in self.reports:
            if label == "F5":
                raise ValueError("F5 is ambiguous. Choose F5-CUDA or F5-GPU.")
            raise ValueError(f"Unknown experiment: {name}")
        return label

    def report_passages(self, query):
        """Locate literal phrases anywhere in the reports, including wrapped paragraphs."""
        phrase = " ".join(query.split())
        if not phrase:
            raise ValueError("Enter a phrase.")
        pattern = re.compile(r"\s+".join(map(re.escape, phrase.split())), re.I)
        for label, report in self.reports.items():
            path = report["location"]
            raw = (self.root / path).read_text()
            match = pattern.search(raw)
            if match:
                line = raw.count("\n", 0, match.start()) + 1
                snippet = raw[max(0, match.start()-80):match.end()+110]
                yield dict(kind="passage", key=label, title=report["title"],
                           location=f"{path}:{line}", text=excerpt(snippet, len(phrase)+200))

    def find(self, query, negative=False, *, strict=False):
        """Rank exact names and aliases above all-word matches. Keep weak evidence labeled."""
        term = words(query)
        if not term and (query or not negative):
            raise ValueError("Enter a search term.")
        label = self.require_report(query) if report_id(query) else None
        hits = []
        candidates = []
        for kind, records in (("tool", self.tools), ("report", self.reports), ("note", self.notes)):
            if negative and kind != "tool":
                continue
            for key, item in records.items():
                title = words(item["title"])
                names = [title, *(words(a) for a in item.get("aliases", []))]
                description = " ".join([item.get(field, "") for field in
                                        ("category", "text", "excerpt", "inputs", "outputs", "evidence", "limits", "next")]
                                       + item.get("code", []) + list(item.get("negative", {}).values()))
                if label:
                    score = 150 if key == label else 80 if label in item.get("reports", []) else 0
                elif term in names:
                    score = 110
                elif term and any(term in name for name in names):
                    score = 90
                else:
                    body = words(description)
                    if not all_words_match(term, names, body):
                        if not strict and not negative:
                            candidates.append((kind, key, item, names, body))
                        continue
                    score = 50 if term in body else 25
                if not score:
                    continue
                score += {"tool": 8, "note": 3, "report": 0}[kind]
                if negative:
                    for ref, caveat in item.get("negative", {}).items():
                        if not label or label == ref:
                            hits.append((score, dict(kind="caveat", key=ref, title=item["title"],
                                                     method=key, location=self.reports[ref]["location"], text=caveat)))
                else:
                    hits.append((score, search_hit(kind, key, item)))
        # A single hyphenated slug or filename should never turn into a question.
        if not hits and candidates and len(query.split()) >= 3:
            return suggestions(self.root, term, candidates)
        return [hit for _, hit in sorted(hits, key=lambda row: -row[0])]

    def related(self, name):
        label = self.require_report(name) if report_id(name) else None
        keys = self.reports[label]["tools"] if label else [self.tool_key(name)]
        linked = {}
        for key in keys:
            item = self.tools[key]
            for target, why in item.get("related", {}).items():
                linked[target] = why
            for target, other in self.metadata.items():
                if key in other["related"]:
                    linked.setdefault(target, other["related"][key])
        refs = {r for key in keys for r in self.tools[key]["reports"]}
        notes = [v["location"] for v in self.notes.values() if refs.intersection(v["reports"])]
        direct = self.reports[label]["cites"] if label else []
        targets = {k: dict(reason=v, reports=self.tools[k]["reports"]) for k, v in linked.items()}
        return dict(methods=keys, related=targets, cites=direct,
                    same_method=sorted(refs - {label} - set(direct)), notes=notes)

    def code(self, query):
        """Keep inspected symbols separate from files merely linked in a report."""
        seen = set()
        if report_id(query):
            hits = [dict(kind="report", key=self.require_report(query))]
        elif words(query) in self.aliases:
            hits = [dict(kind="tool", key=key) for key in sorted(self.aliases[words(query)])]
        else:
            hits = self.find(query, strict=True)
        for hit in hits:
            kind, key = hit["kind"], hit["key"]
            if kind == "note":
                continue
            if kind == "tool":
                tool = self.tools[key]
                for code in tool.get("code", []):
                    if code not in seen:
                        seen.add(code)
                        seen.add(code.partition(":")[0])
                        yield dict(source=key, location=self.entrypoint(code), kind="curated", limits=tool["limits"])
                labels = tool["reports"]
            else:
                labels = [key]
            for label in labels:
                report = self.reports[label]
                for source, files in (("report link", report["code"]), ("filename mention", report["mentions"]),
                                      ("build file", [] if report["code"] else [report["makefile"]])):
                    for path in files:
                        if path and path not in seen:
                            seen.add(path)
                            yield dict(source=label, location=path, kind=source)
