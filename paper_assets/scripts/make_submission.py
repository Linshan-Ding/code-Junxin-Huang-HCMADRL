#!/usr/bin/env python3
"""Render Title_Page.tex and Cover_Letter.tex from the paper's submission.yaml, compile, clean.

    cd paper_assets
    python3 scripts/make_submission.py            # renders + compiles
    python3 scripts/make_submission.py --no-pdf   # renders only

Single source of truth: submission.yaml at the root of the paper repository holds
every author fact; the title comes from main.tex; the numbers in the letter come
from macros/results.tex; the journal-fit citations come from cas-refs.bib. Nothing
about the authors is typed twice. The author block of main.tex is written to
frontmatter-authors.tex in the CAS syntax, or left empty when `anonymous: true`
(the manuscript then also carries the class's doubleblind option, which check.py
verifies). An anonymous title page also carries what the manuscript then
withholds: the CRediT roles, the repository address (`repository:`) and the
competing-interest declaration. The rendered files carry no comments, as
nothing in the paper repository does.

The paper repository is the sibling checkout by default, or $HCMAGRL_PAPER.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent                                   # paper_assets/
PAPER = Path(os.environ.get("HCMAGRL_PAPER",
                            ASSETS.parents[1] / "Junxin_Huang_HCMAGRL_RMS_FRT")).resolve()
OUT = PAPER / "submission"
TPL = ASSETS / "templates"
BIB = PAPER / "cas-refs.bib"
COMPILER = "pdflatex"

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--no-pdf", action="store_true", help="render .tex only")
args = ap.parse_args()

# ---------------------------------------------------------------- helpers
ESC = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
       "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def plain(s: str) -> str:
    return "".join(ESC.get(c, c) for c in s)


def esc(s: str) -> str:
    """Escape LaTeX specials in plain text.

    A macro passes through: \\GapMsEDQN{} and \\HC{} as they are, and a macro
    with one brace-group argument such as \\textit{...} or \\journalname{...}
    keeps its argument, whose own text is escaped.
    """
    out, i = [], 0
    for m in re.finditer(r"\\([A-Za-z]+)(\{([^{}]*)\})?", s):
        out.append(plain(s[i:m.start()]))
        if m.group(2) is None:
            out.append(m.group(0))
        else:
            out.append("\\" + m.group(1) + "{" + plain(m.group(3)) + "}")
        i = m.end()
    out.append(plain(s[i:]))
    return "".join(out)


def fill(template: str, mapping: dict) -> str:
    for k, v in mapping.items():
        template = template.replace(f"<<{k}>>", v)
    left = re.findall(r"<<[a-z_]+>>", template)
    if left:
        sys.exit(f"[FAIL] unfilled slots {sorted(set(left))}")
    return template


def strip_comments(tex: str) -> str:
    """Drop the comments of a rendered file, because the paper repository carries none.

    A whole-line comment goes. An inline comment loses its text, and its % stays
    where it directly follows text, because there it suppresses the line-end
    space. The typeset page does not change.
    """
    out = []
    for line in tex.split("\n"):
        m = re.search(r"(?<!\\)(?:\\\\)*%", line)
        if not m:
            out.append(line)
            continue
        before = line[:m.end() - 1]
        if before.strip():
            out.append(before + "%" if before[-1] not in " \t" else before.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).lstrip("\n")


def title_from_main() -> str:
    main = (PAPER / "main.tex").read_text(encoding="utf-8")
    m = re.search(r"\\title(?:\[[^\]]*\])?\{(.*?)\}\s*\n", main, re.S)
    if not m:
        sys.exit("[FAIL] no \\title{...} in main.tex")
    return re.sub(r"\s+", " ", m.group(1)).strip()


def bib_entries(keys: list[str]) -> list[dict]:
    """Minimal .bib reader for the journal-fit citations: author, year, title, journal, volume, pages."""
    bib = BIB.read_text(encoding="utf-8")
    found = []
    for key in keys:
        m = re.search(r"@\w+\{" + re.escape(key) + r",(.*?)\n\}", bib, re.S)
        if not m:
            sys.exit(f"[FAIL] citekey {key} not in {BIB.name} (journal-fit citations must be real)")
        f = {k.lower(): re.sub(r"\s+", " ", v.strip("{} ")) for k, v in
             re.findall(r"(\w+)\s*=\s*[{\"](.*?)[}\"]\s*,?\s*\n", m.group(1) + "\n", re.S)}
        f["key"] = key
        found.append(f)
    return found


def surname(a: str) -> str:
    a = a.strip()
    return a.split(",")[0].strip() if "," in a else a.split()[-1]


def harvard_inline(e: dict) -> str:
    names = [x for x in e["author"].split(" and ")]
    if len(names) == 1:
        return f"{surname(names[0])}, {e['year']}"
    if len(names) == 2:
        return f"{surname(names[0])} and {surname(names[1])}, {e['year']}"
    return f"{surname(names[0])} et al., {e['year']}"


def harvard_ref(e: dict) -> str:
    names = []
    for a in e["author"].split(" and "):
        a = a.strip()
        if "," in a:
            sur, given = [x.strip() for x in a.split(",", 1)]
        else:
            parts = a.split()
            sur, given = parts[-1], " ".join(parts[:-1])
        initials = "".join(g[0] + "." for g in given.replace("-", " ").split())
        names.append(f"{sur}, {initials}")
    vol = e.get("volume", "")
    # a page range prints with an en dash whichever way the .bib writes it, as BibTeX does
    pages = re.sub(r"(?<=\d)\s*-+\s*(?=\d)", "--", e.get("pages", ""))
    tail = ", ".join(x for x in (vol, pages) if x)
    # bib fields are LaTeX already (accents, protected braces), so they are not escaped
    return f"{', '.join(names)}, {e['year']}. {e['title']}. {e.get('journal', e.get('booktitle', ''))} {tail}.".replace(" ,", ",").replace(" .", ".")


def join_and(items: list[str]) -> str:
    return ", ".join(items[:-1]) + (" and " if len(items) > 1 else "") + items[-1] if items else ""


# ---------------------------------------------------------------- load
cfg = yaml.safe_load((PAPER / "submission.yaml").read_text(encoding="utf-8"))
title = title_from_main()
if cfg.get("title") and re.sub(r"\s+", " ", cfg["title"]).strip() != title:
    sys.exit(f"[FAIL] submission.yaml title differs from main.tex:\n  yaml: {cfg['title']}\n  main: {title}")
aff = cfg["affiliations"]
authors = cfg["authors"]
corr = [a for a in authors if a.get("corresponding")]
if not corr:
    sys.exit("[FAIL] no corresponding author flagged")
signatory = next((a for a in authors if a["name"] == cfg.get("signatory")), corr[0])
elsevier = cfg.get("venue_family", "elsevier") == "elsevier"
anonymous = bool(cfg.get("anonymous"))
date = cfg.get("date") or dt.date.today().isoformat()
journal = esc(cfg["journal"])
article_type = esc(cfg.get("article_type", "research article"))


def aff_of(a: dict) -> dict:
    return aff[a["affiliations"][0]]


def place(f: dict) -> str:
    """'<institution>, <address>, <city> <postcode>, <country>' with empty parts dropped."""
    head = ", ".join(esc(x) for x in (f["institution"], f.get("address", "")) if x)
    city = " ".join(esc(str(x)) for x in (f.get("city", ""), f.get("postcode", "")) if x)
    return ", ".join(x for x in (head, city, esc(f.get("country", ""))) if x)


def aff_line(f: dict) -> str:
    """One affiliation on the title page: department first when there is one."""
    dept = esc(f["department"]) + ",\\\\\n" if f.get("department") else ""
    return dept + place(f) + ".\\\\\n"


# ---------------------------------------------------------------- title page
# The page carries what identifies the authors: by-line blocks (every
# affiliation of an author, in order), the biographies and the
# acknowledgments. CRediT, the competing-interest declaration and the data
# availability statement are sections of the manuscript. Under
# double-anonymized review the manuscript withholds the roles and the
# repository address, and this page carries them (see `withheld` below).
blocks = []
for a in authors:
    orcid_line = f"ORCID: {esc(a['orcid'])}\\par\n" if a.get("orcid") else "\\par\n"
    blocks.append(
        f"{{\\bfseries {esc(a['name'])}{'$^{*}$' if a.get('corresponding') else ''}\\par}}\n"
        + "".join(aff_line(aff[t]) for t in a["affiliations"])
        + (f"Tel: {esc(a['tel'])}\\\\\n" if a.get("tel") else "")
        + f"E-mail: \\href{{mailto:{esc(a['email'])}}}{{{esc(a['email'])}}}\\\\\n"
        + orcid_line + "\\vspace{1.0em}\n")
funding = cfg.get("funding") or []
ack = ("\\section*{Acknowledgments}\nThis work was supported by " + esc(join_and(funding)) + ".\n") if funding else ""
d = cfg.get("declarations", {})
bios = [a for a in authors if a.get("bio")] if elsevier else []
# The biographies follow the by-line blocks on the same page run.
bio_page = ("\\vspace{1.4em}\n" + "".join(f"{{\\bfseries {esc(a['name'])}}} {esc(a['bio'])}\\par\n\\vspace{{0.6em}}\n" for a in bios)) if bios else ""
# Under double-anonymized review the \ifnum\theblind>0 branches of main.tex
# withhold the CRediT roles, the repository address and the acknowledgments,
# and the reviewer copy says that the repository address is on the title page.
# This page therefore carries them, in the order of the manuscript's back
# matter, with the competing-interest declaration that the title page holds
# when no separate declaration file is uploaded.
withheld = ""
if anonymous:
    if not cfg.get("repository"):
        sys.exit("[FAIL] anonymous: true needs repository: in submission.yaml -- the reviewer copy of "
                 "main.tex says that the repository address is on the title page")
    roles = [a for a in authors if a.get("credit")]
    if roles:
        withheld += ("\\section*{CRediT authorship contribution statement}\n"
                     + "".join(f"{esc(a['name'])}: {esc(a['credit'])}.\\par\n" for a in roles))
    if d.get("competing_interests"):
        withheld += "\\section*{Declaration of competing interest}\n" + esc(d["competing_interests"]) + "\n"
    # ragged right, so that the address can break after a slash instead of
    # running into the margin
    withheld += ("\\section*{Data availability}\n{\\raggedright The data and code are available at "
                 f"\\url{{{cfg['repository']}}}.\\par}}\n")
title_tex = fill((TPL / "Title_Page.tpl.tex").read_text(encoding="utf-8"), dict(
    title=esc(title), author_blocks="".join(blocks), corr_plural="s" if len(corr) > 1 else "",
    withheld=withheld, acknowledgments=ack, bio_page=bio_page))

# ---------------------------------------------------------------- cover letter
cl = cfg["cover_letter"]
decl = []
# declarations.title_page_sentence: false drops the sentence on the separate title page,
# also under double-anonymized review, where the title page is uploaded as its own file anyway.
if d.get("title_page_sentence", True):
    decl.append("A separate title page carries the author details, as the double-anonymized review requires."
                if anonymous else "A separate title page carries the author details and biographies.")
# originality and all_authors_approved: true prints the standard sentence, and a
# string prints the authors' own sentence in its place.
for k, standard in (("originality", "We confirm that this work is original, has not been published elsewhere "
                                    "and is not under consideration by another journal."),
                    ("all_authors_approved", "All authors have approved the manuscript and agree with its "
                                             f"submission to \\journalname{{{journal}}}.")):
    v = d.get(k, True)
    if v:
        decl.append(esc(v) if isinstance(v, str) else standard)
for k in ("competing_interests", "data_availability", "ai_use", "ethics"):
    if d.get(k):
        decl.append(esc(d[k]))
entries = bib_entries(cl.get("fit_citekeys") or [])
by_key = {e["key"]: e for e in entries}
# The journal-fit paragraph follows the method and its results: the journal's
# recent papers, how this study builds on them (fit_gap) and why it suits the
# readership (significance). fit_statement, when given, is its opening in the
# authors' own words, with \cite{key} where a paper is cited. Otherwise the
# opening is generated from fit_topic. Either way the reference list after the
# signature holds the fit_citekeys papers, so the two must name the same ones.
statement = cl.get("fit_statement") or ""
if statement:
    cited = [k.strip() for grp in re.findall(r"\\cite\{([^}]*)\}", statement) for k in grp.split(",")]
    if set(cited) != set(by_key):
        sys.exit(f"[FAIL] fit_statement cites {sorted(set(cited))} but fit_citekeys lists {sorted(by_key)}, "
                 "and the letter's reference list prints the fit_citekeys papers")
    if any(n != cfg["journal"] for n in re.findall(r"\\journalname\{([^}]*)\}", statement)):
        sys.exit("[FAIL] fit_statement names a journal other than journal: in submission.yaml")
    if not entries:
        print("[WARN] the fit paragraph cites nothing; the skill prefers 3-5 recent papers of the target journal")
    opening = re.sub(r"\\cite\{([^}]*)\}",
                     lambda m: "(" + "; ".join(harvard_inline(by_key[k.strip()]) for k in m.group(1).split(",")) + ")",
                     esc(statement))
elif entries:
    opening = (f"\\journalname{{{journal}}} has published several studies on {esc(cl['fit_topic'])} "
               f"({'; '.join(harvard_inline(e) for e in entries)}).")
else:
    sys.exit("[FAIL] cover_letter needs fit_citekeys (3-5 recent papers of the target journal) or a fit_statement")
# An empty fit_gap, fit_close or significance is simply left out.
fit_paragraph = " ".join(t for t in (opening, esc(cl.get("fit_gap") or ""), esc(cl.get("fit_close") or ""),
                                     esc(cl.get("significance") or "")) if t)
closing = esc(cl.get("closing") or "Thank you for considering our manuscript. Please do not hesitate to "
                                   "contact me if any further information is required.")
reviewers = ""
if cl.get("suggested_reviewers"):
    items = "".join(f"  \\item {esc(r['name'])}, {esc(r['affiliation'])}, {esc(r['email'])}. {esc(r.get('reason', ''))}\n" for r in cl["suggested_reviewers"])
    reviewers = "We suggest the following reviewers:\n\\begin{itemize}\n" + items + "\\end{itemize}\n\n"
if cl.get("excluded_reviewers"):
    items = "; ".join(f"{esc(r['name'])} ({esc(r.get('reason', ''))})" for r in cl["excluded_reviewers"])
    reviewers += f"We request that the following individuals not be invited to review: {items}.\n\n"
sf = aff_of(signatory)
sig = (f"{esc(signatory['name'])}\\\\[0.2em]\n"
       + (f"{esc(signatory['role_title'])}\\\\\n" if signatory.get("role_title") else "")
       + f"{esc(sf['department'])}, {place(sf)}.\\\\\n"
       + (f"Tel: {esc(signatory['tel'])}\\\\\n" if signatory.get("tel") else "")
       + f"E-mail: \\href{{mailto:{esc(signatory['email'])}}}{{{esc(signatory['email'])}}}\n")
# The heading and the entries form one unbreakable block, so a list that does not
# fit under the signature moves to the next page whole instead of leaving its
# heading or an entry behind. The spacing inside the block is that of the page.
refs = ("\\vspace{1.4em}\n\\noindent\\begin{minipage}[t]{\\linewidth}\n\\setlength{\\parskip}{0.7em}\n"
        "{\\bfseries References}\\par\n\\small\n"
        + "".join(harvard_ref(e) + "\\par\n" for e in entries) + "\\end{minipage}\n") if entries else ""
letter_tex = fill((TPL / "Cover_Letter.tpl.tex").read_text(encoding="utf-8"), dict(
    date=esc(date), editor=esc(cfg.get("editor", "Editor")), title=esc(title),
    article_type=article_type, journal=journal,
    problem=esc(cl["problem"]), idea=esc(cl["idea"]),
    components=" ".join(esc(c) for c in cl["components"]), result=esc(cl["result"]),
    fit_paragraph=fit_paragraph,
    declarations=" ".join(decl), reviewers=reviewers, closing=closing, signatory_block=sig, references=refs))

# ---------------------------------------------------------------- main.tex author block (CAS syntax)
fm = PAPER / "frontmatter-authors.tex"                 # main.tex: \input{frontmatter-authors}
if anonymous:
    fm.write_text("", encoding="utf-8")               # the identity is on the title page only
else:
    tag_of = {k: str(i + 1) for i, k in enumerate(aff)}
    lines = []
    for a in authors:
        tags = ",".join(tag_of[t] for t in a["affiliations"])
        lines.append(f"\\author[{tags}]{{{esc(a['name'])}}}" + (f"[orcid={esc(a['orcid'])}]" if a.get("orcid") else ""))
        lines.append(f"\\ead{{{a['email']}}}")          # the class typesets \ead verbatim, so no escaping
        if a.get("credit"):
            lines.append(f"\\credit{{{esc(a['credit'])}}}")
        if a.get("corresponding"):
            lines.append("\\cormark[1]")
        lines.append("")
    for k, f in aff.items():
        org = ", ".join(esc(x) for x in (f.get("department", ""), f["institution"]) if x)
        parts = [f"organization={{{org}}}"]
        if f.get("address"):
            parts.append(f"addressline={{{esc(f['address'])}}}")
        parts.append(f"city={{{esc(f['city'])}}}")
        if f.get("postcode"):
            parts.append(f"postcode={{{esc(str(f['postcode']))}}}")
        parts.append(f"country={{{esc(f['country'])}}}")
        lines.append(f"\\affiliation[{tag_of[k]}]{{" + ", ".join(parts) + "}")
    lines.append("\\cortext[1]{Corresponding author" + ("s" if len(corr) > 1 else "") + "}")
    lines.append("")
    # the running footer and the funding sentence come from the same facts
    lines.append(f"\\shortauthors{{{esc(authors[0]['name'])} et al.}}")
    lines.append("\\newcommand{\\fundingstatement}{"
                 + (f"This work was supported by {esc(join_and(funding))}." if funding else "")
                 + "}")
    fm.write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- write, compile, clean
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "Title_Page.tex").write_text(strip_comments(title_tex), encoding="utf-8")
(OUT / "Cover_Letter.tex").write_text(strip_comments(letter_tex), encoding="utf-8")
print(f"[OK] rendered {OUT / 'Title_Page.tex'} and {OUT / 'Cover_Letter.tex'}; authors -> {fm}")
if not args.no_pdf:
    for stem in ("Title_Page", "Cover_Letter"):
        # On Overleaf each file first meets the manuscript's .aux, because all files of a
        # project share one job name and one directory. Start from that file here too.
        if (PAPER / "main.aux").exists():
            shutil.copyfile(PAPER / "main.aux", OUT / f"{stem}.aux")
        for _ in range(2):
            r = subprocess.run([COMPILER, "-interaction=nonstopmode", f"{stem}.tex"], cwd=OUT, capture_output=True, text=True)
        log = (OUT / f"{stem}.log").read_text(errors="replace")
        if r.returncode != 0 or "\n!" in log:
            sys.exit(f"[FAIL] {stem}.tex did not compile; see {OUT / (stem + '.log')}")
        pages = re.search(r"Output written on .*?\((\d+) page", log)
        print(f"[OK] {stem}.pdf ({pages.group(1) if pages else '?'} pages)")
    for junk in OUT.glob("*"):
        if junk.suffix not in {".tex", ".pdf"}:
            junk.unlink()
    print(f"[OK] submission/ holds exactly: {sorted(p.name for p in OUT.iterdir())}")
