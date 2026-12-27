#!/usr/bin/env bash
#
# Check the documentation prose against .claude/rules/doc_prose_style.md.
#
# Two tiers:
#   ERRORS   -- high-confidence violations. These fail the script.
#   WARNINGS -- heuristics that need a human to judge. Reported, never fatal.
#
# Usage:
#   scripts/check-doc-prose.sh              # check every documentation file
#   scripts/check-doc-prose.sh FILE...      # check only the named files
#   scripts/check-doc-prose.sh --warnings   # include the heuristic tier
#   scripts/check-doc-prose.sh --diff BASE  # check the lines added by a branch outside docs/
#   scripts/check-doc-prose.sh --body FILE  # check a pull request description
#
# --diff BASE reads the lines added in every file outside docs/, plans/, README.md,
# and CONTRIBUTING.md since the commit where the current branch left BASE (git
# merge-base BASE HEAD), including changes not yet committed. It runs the
# warnings-tier checks for the prose rules that cover every file over them: a verb
# followed by "no" and a noun, a verb followed by "none", "names" used as a verb,
# "says so", a clause that makes the noun its object, "X, not Y" and "X, never Y", a
# limit stated by a trailing negation, and "honest". Two more checks read the lines
# added by a branch in the documentation files as well, because they judge a change
# rather than a file: words that describe history or process ("now", "already",
# "still", "no longer", "unchanged", "new", "legacy"), and "nothing" and "neither",
# which hide a negation. Those lines hold code as well as docstrings, comments,
# and messages, so read each hit before changing it. Use it on a branch before
# opening a pull request, for example "scripts/check-doc-prose.sh --diff
# origin/main". It always checks the repository that holds this script, whatever
# the working directory.
#
# --body FILE runs the same checks over a pull request description saved in FILE,
# for example by "gh pr view N --json body --jq .body > FILE". The release notes
# appended to a description by CodeRabbit are cut off first. It combines with --diff.
#
# The rule that defines each check, and the review checklist no script can run,
# is .claude/rules/doc_prose_style.md.

set -uo pipefail

# Without errexit a failed cd would carry on and check the caller's directory,
# or find nothing and report success.
CALLER_DIR=$PWD
if ! cd "$(dirname "$0")/.."; then
    echo 'check-doc-prose: FAILED -- cannot reach the repository root' >&2
    exit 1
fi

# Landing somewhere that is not this repository would find no documentation and
# report success, which is the same false pass as a failed cd.
if [[ ! -d docs || ! -f .claude/rules/doc_prose_style.md ]]; then
    echo 'check-doc-prose: FAILED -- not in the SpinDoctor repository root' >&2
    exit 1
fi

# Every check matches with PCRE. A grep without -P would not report any match, which
# reads as a clean result that was never checked.
if ! printf 'a1\n' | grep -qP '\d' 2>/dev/null; then
    echo 'check-doc-prose: FAILED -- grep does not support -P; install GNU grep (on macOS: brew install grep, then put its gnubin directory first on PATH)' >&2
    exit 1
fi

SHOW_WARNINGS=0
EXPLICIT=0
DIFF_BASE=""
BODY_FILE=""
FILES=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --warnings|-w) SHOW_WARNINGS=1 ;;
        --diff)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo 'check-doc-prose: FAILED -- --diff needs a BASE commit' >&2
                exit 1
            fi
            DIFF_BASE="$2"
            shift
            ;;
        --diff=*)
            DIFF_BASE="${1#--diff=}"
            if [[ -z "$DIFF_BASE" ]]; then
                echo 'check-doc-prose: FAILED -- --diff needs a BASE commit' >&2
                exit 1
            fi
            ;;
        --body)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo 'check-doc-prose: FAILED -- --body needs a FILE' >&2
                exit 1
            fi
            BODY_FILE="$2"
            shift
            ;;
        --body=*)
            BODY_FILE="${1#--body=}"
            if [[ -z "$BODY_FILE" ]]; then
                echo 'check-doc-prose: FAILED -- --body needs a FILE' >&2
                exit 1
            fi
            ;;
        # The usage text is the comment block at the top of this file.
        -h|--help) awk 'NR > 2 && !/^#/ { exit } NR > 2' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) FILES+=("$1"); EXPLICIT=1 ;;
    esac
    shift
done

if [[ -n "$DIFF_BASE" && ${#FILES[@]} -gt 0 ]]; then
    echo 'check-doc-prose: FAILED -- --diff cannot be combined with FILE arguments' >&2
    exit 1
fi
# A relative --body path is read from the caller's directory. By this point the
# script has changed directory to its repository root.
if [[ -n "$BODY_FILE" && "$BODY_FILE" != /* ]]; then
    BODY_FILE="$CALLER_DIR/$BODY_FILE"
fi
if [[ -n "$BODY_FILE" && ${#FILES[@]} -gt 0 ]]; then
    echo 'check-doc-prose: FAILED -- --body cannot be combined with FILE arguments' >&2
    exit 1
fi

if [[ ${#FILES[@]} -eq 0 && -z "$DIFF_BASE" && -z "$BODY_FILE" ]]; then
    if ! found=$(find docs \( -name '*.rst' -o -name '*.md' \) \
            -not -path 'docs/_build/*' -not -path 'docs/api_reference/*'); then
        echo 'check-doc-prose: FAILED -- could not list the documentation tree' >&2
        exit 1
    fi
    mapfile -t FILES <<< "$found"
    FILES+=(README.md CONTRIBUTING.md)
fi

# The user guide and the quick start are written for users; the developer guide
# and the reports are not, so the audience-separation checks skip them. The
# reprojection API chapter documents an importable package, so module and class
# names are legitimate there.
user_facing() {
    case "$1" in
        docs/user_guide/user_guide_reprojection_api.rst) return 1 ;;
        docs/user_guide/*|docs/quick_start.rst|README.md) return 0 ;;
        *) return 1 ;;
    esac
}

ERRORS=0
WARNINGS=0

# report TIER MESSAGE MATCHES  -- MATCHES holds "path:line:text" lines.
# The matches arrive as an argument rather than on stdin: a pipeline would run
# this function in a subshell and the counters would not survive it.
report() {
    local tier="$1" msg="$2" matches="$3"
    [[ "$matches" != *[![:space:]]* ]] && return 0
    printf '\n%s: %s\n' "$tier" "$msg"
    printf '%s\n' "$matches" | sed 's/^/  /'
    if [[ "$tier" == ERROR ]]; then
        ERRORS=$((ERRORS + 1))
    else
        WARNINGS=$((WARNINGS + 1))
    fi
}

# Literal blocks hold captured program output, real JSON documents, and shell
# transcripts. They are evidence, not prose, so the prose checks must not read
# them: a genuine metadata document naturally contains config filenames and
# tracebacks. prose_stream emits "path:line:text" for prose lines only.
PROSE_ALL=""
PROSE_USER=""
PROSE_RST=""

prose_stream() {
    [[ $# -eq 0 ]] && return 0
    python3 -c '
import re
import sys

failed = []
LITERAL_DIRECTIVES = {
    "code-block", "code", "literalinclude", "parsed-literal", "math", "raw",
}

for path in sys.argv[1:]:
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().split("\n")
    except OSError as exc:
        failed.append(f"{path}: {exc}")
        continue
    md = path.endswith(".md")
    fence = None
    block_indent = None
    for n, line in enumerate(lines, 1):
        stripped = line.strip()
        if md:
            # CommonMark allows ``` and ~~~ fences, a fence closes only on a
            # matching run of the same character, and a run indented by four or
            # more spaces is code-block content rather than a fence at all.
            # Reading an indented fence as an opening one suppressed every line
            # after it, because nothing closed it.
            indent_md = len(line) - len(line.lstrip())
            m = re.match(r"(`{3,}|~{3,})", stripped) if indent_md < 4 else None
            if m and fence is None:
                # An opening fence may carry an info string.
                fence = m.group(1)
                continue
            # A closing fence holds only its own run, so ~~~example inside an
            # open block is content rather than the end of it.
            if fence and m and re.fullmatch(re.escape(fence[0]) + "{%d,}" % len(fence), stripped):
                fence = None
                continue
            if fence:
                continue
            if line.startswith("    ") and stripped:
                continue
            print(f"{path}:{n}:{line}")
            continue
        indent = len(line) - len(line.lstrip())
        if block_indent is not None:
            if not stripped:
                continue
            if indent > block_indent:
                continue
            block_indent = None
        if not stripped:
            continue
        low = stripped.lower()
        if stripped.startswith(".."):
            # A directive whose content is literal suppresses that content. An
            # admonition or a table holds ordinary prose, so its content stays.
            # Reading every "::"-terminated line as literal suppressed the whole
            # of every note and warning, which is where a caveat lives.
            name = re.match(r"\.\.\s+([a-z0-9_+-]+)::", low)
            if name:
                if name.group(1) in LITERAL_DIRECTIVES:
                    block_indent = indent
            else:
                # A comment: its indented continuation is not rendered either.
                block_indent = indent
            continue
        if stripped.endswith("::"):
            # The paragraph that introduces a literal block is itself rendered,
            # so it is checked; only the block below it is literal.
            print(f"{path}:{n}:{line}")
            block_indent = indent
            continue
        print(f"{path}:{n}:{line}")

if failed:
    for entry in failed:
        print(f"check-doc-prose: cannot read {entry}", file=sys.stderr)
    raise SystemExit(1)
' "$@"
}

# hits PATTERN STREAM  -- PCRE, case sensitive, over a prose stream
hits() {
    local pat="$1" stream="$2"
    [[ -z "$stream" ]] && return 0
    printf '%s\n' "$stream" | grep -P -- "$pat" 2>/dev/null
    return 0
}

# text_hits PATTERN STREAM  -- like hits, over "path:line:text" records, matching the text
# only: a word in the path ("pr-names.md") is not a word in the prose. The whole record
# is kept for the report. A leading (?i) moves in front of the record prefix.
text_hits() {
    local pat="$1" stream="$2" flags=''
    if [[ "$pat" == '(?i)'* ]]; then
        flags='(?i)'
        pat="${pat#'(?i)'}"
    fi
    hits "${flags}^.*?:[0-9]+:.*?(?:${pat})" "$stream"
}

# Patterns shared by the documentation checks and --diff.

# Words that end in "-s" without being a verb in the present, for the checks that take
# any word ending in "-s" or "-ed" as a verb. "Has" is here because "has no" reads
# naturally, and "is" and "was" because the checks treat the forms of "be" on their own.
not_verb='is|was|has|this|its|as|us|his|yes|less|unless|thus|plus|minus|across|focus|'
not_verb+='radius|status|axis|bias|process|access|class|pass|loss|mass|gas|lens|news|'
not_verb+='series|species'

# A verb followed by "no" and a noun, where "does not" with the verb reads better.
# "Has no" usually reads naturally, so it is left out of the list.  Each verb is
# matched in every tense: the present, the "-s", "-ed", and "-ing" forms, and the
# irregular past and past participle ("made", "given", "written"), and so are "rest
# on", "rely on", and "depend on".  The verbs ending in a silent "e" drop it before "-ing"
# ("making"), so their "-ing" forms are built from their own list.  Phrases where
# "no" does not negate a noun are left out: "no matter", "no one" (but not "no
# one-time"), a comparison ("no more than", "no longer than"), and a comparative
# before punctuation ("goes no further.").  A comparative before a noun ("no further
# errors", "no longer filenames") is still flagged, and so is one at the end of a
# line, since the noun may follow on the next line.  So a "no longer" meaning "not
# any more" is flagged after a word that can be a verb ("record", "match"); read
# each hit.  The forms of "be" (is, are, was, were, be, been, being) count as verbs,
# so "is no peak" is flagged, with one more exemption: "there" right before a form of
# "be" ("there is no", "there were no"), which is ordinary English in every tense.  The check runs line by line, so a "there" at the
# end of one line and "is no" at the start of the next cannot be seen together.  A
# "be" form that starts a line is therefore never flagged: a missed hit costs a
# reviewer's eye, while flagging every wrapped "there" and "is" would cost a false hit
# on a sentence that is fine.  "is no longer" is exempt too: after a form of "be" it
# means "not any more".
verb_no_stems_e='make|give|write|take|leave|name|move|lose|state|use|change|require|'
verb_no_stems_e+='produce|raise'
verb_no_ing=''
for verb in ${verb_no_stems_e//|/ }; do
    verb_no_ing+="${verb%e}ing|"
done
verb_no_ing=${verb_no_ing%|}
verb_no_stems='accept|set|read|hold|need|count|get|list|find|gain|record|show|keep|'
verb_no_stems+='return|match|add|report|contain|draw|yield|offer|see|send|bring|pass|'
verb_no_stems+='cover|select|enter|reach|fit|allow|expect|mark|load|cross|touch'
verb_no_irregular='carr(?:y|ies|ied|ying)|appl(?:y|ies|ied|ying)|setting|getting|'
verb_no_irregular+='fitting|fitted|made|gave|given|took|taken|left|found|lost|kept|got|gotten|'
verb_no_irregular+='held|wrote|written|drew|drawn|brought|sent|saw|seen|shown'
verb_no_on='(?:rest(?:s|ed|ing)?|rel(?:y|ies|ied|ying)|depend(?:s|ed|ing)?)\s+on'
verb_no_comparative='more|less|longer|later|earlier|sooner|fewer|greater|larger|'
verb_no_comparative+='smaller|wider|further|better|worse'
verb_no_be='(?<=\S\s)(?<!\bthere\s)(?:is|are|was|were|be|been|being)(?!\s+no\s+longer\b)'
VERB_NO="(?i)\\b(?:(?:${verb_no_stems_e})(?:s|d)?|${verb_no_ing}|${verb_no_be}"
VERB_NO+="|(?:${verb_no_stems})(?:s|es|ed|ing)?"
verb_no_exempt="(?!\\s+(?:matter|one)\\b(?!-[A-Za-z])"
verb_no_exempt+="|\\s+(?:${verb_no_comparative})(?:\\s+than\\b|\\s*[.,;:)]))"
VERB_NO+="|${verb_no_irregular}|${verb_no_on})\\s+no\\b${verb_no_exempt}"
# Any other word in the present or the past that ends in "-s" or "-ed" counts as a verb
# as well ("lights no", "sampled no"). Such a word is often a plural noun ("the frames no
# longer carry"), so after it "no longer", "no larger", "no more", "no one", and "no
# matter" are left out. "Has", "is", and "was" are not taken as verbs here (see
# not_verb). The branches above handle "is no" and "was no", each with its own
# exemptions.
VERB_NO+="|\\b(?!(?:${not_verb})\\b)[a-z]+(?:s|ed)\\s+no\\b"
VERB_NO+="(?!\\s+(?:longer|larger|more|one|matter)\\b)${verb_no_exempt}"
VERB_NO_MSG='verb + "no" + noun -- write "does not make a", "has no", or say what does happen'

# Two ways to match the verb. "names the", "naming a", "names no" and the like are
# almost always the verb, whatever comes before them, so they are always flagged.
# Otherwise "names" is a noun after a word like these ("file names", "its names")
# and before a word like these ("names are", "names of"), and what is left is
# mostly the verb, including at the end of a sentence ("the defects it names.").
# Words that are usually the subject of the verb ("the scene names", "the label
# names") are left out of the first list on purpose.
names_object='the|a|an|no|each|every|its|their|any|it|them|one|both|all|none'
names_noun_before='file|class|function|key|column|module|instrument|camera|detector|'
names_noun_before+='model|technique|mode|method|component|field|program|option|'
names_noun_before+='variable|member|attribute|parameter|section|kernel|mission|'
names_noun_before+='dataset|path|host|URL|type|flag|metric|plot|stub|bar|chapter|'
names_noun_before+='feature|product|target|filter|frame|image|body|volume|bundle|'
names_noun_before+='logger|setting|the|its|their|these|those|whose|our|your|of|by|'
names_noun_before+='with|for|no|all|both|any|other|own|many|such|same|different|'
names_noun_before+='exact|explicit|full|short|valid|internal|unique|plain|two|six'
names_noun_after='are|is|of|in|and|or|for|with|to|as|were|from|on|there\s+are|must|'
names_noun_after+='can|may|should|will|match|differ|appear|used|given|listed|end|'
names_noun_after+='cover|carrying|separated|share|stubs|per|such|rather|'
names_noun_after+='conventions?|schemes?|rules?'
NAMES_VERB="(?i)\\bnam(es|ing)\\s+(?:${names_object})\\b"
NAMES_VERB+="|(?<!${names_noun_before//|/ |} )\\bnam(es|ing)\\b"
NAMES_VERB+="(?!\\s+(?:${names_noun_after})\\b)"
NAMES_VERB_MSG='"names" as a verb -- say sets, lists, selects, asks for, or refers to'

# "Says so" leaves the reader to guess what records the fact and where.
SAYS_SO='(?i)\bsa(y|ys|id|ying)\s+so\b'
SAYS_SO_MSG='"says so" -- name the message, log line, or entry that records it, and what it holds'

# A noun followed by a clause that makes the noun its object, with or without "that":
# "a count (that) the host does not give", "the file (that) the host reads", "the rows
# it kept", "the lines of sight the view draws". The clause's verb is any word in the
# present or the past that ends in "-s" or "-ed", a common irregular past or past
# participle ("kept", "drawn", "written"), or a negated auxiliary ("does not").
# "Only" may stand between the noun and the clause ("a rule only the render checks"),
# and "no" may be the determiner ("no frame the camera takes"). A clause whose noun
# is its subject ("a scene that sets a filter") and a "that" after a verb ("the fits
# show that the effect exists") do not match. The first noun is never a preposition, a
# conjunction, or a form of "be", so "each of the frames passes" does not match either.
# The pattern flags some sentences that are fine, such as "the way the code works", so
# read each hit.
object_clause_verbs='does not|do not|did not|cannot|give|read|drew|drawn|gave|given|made|'
object_clause_verbs+='took|taken|saw|seen|wrote|written|kept|left|found|held|put|set|told|'
object_clause_verbs+='thought|meant|built|sent|cast|cut|hit|let|got|ran'
object_clause_not_noun='of|in|on|at|to|for|with|by|from|into|onto|and|or|but|nor|not|than|'
object_clause_not_noun+='then|so|if|when|where|while|are|were|be|been|can|could|will|would|'
object_clause_not_noun+="may|might|must|should|that|which|who|"
object_clause_not_noun+="is|was|has|this|its|as|us|his|yes|less|unless|thus|plus|minus|across"
object_clause_noun="(?!(?:${object_clause_not_noun})\\b)[a-z]+"
object_clause_verb="(?:${object_clause_verbs}|(?!(?:${not_verb})\\b)[a-z]+(?:s|ed))"
OBJECT_CLAUSE="(?i)\\b(?:a|an|any|each|every|the|one|no|this|its|their|our)\\s+"
OBJECT_CLAUSE+="${object_clause_noun}(?:\\s+of\\s+${object_clause_noun})?(?:\\s+only)?"
OBJECT_CLAUSE+="\\s+(?:(?:that|which)\\s+)?(?:(?:the|its|their|a|an|each|every|this|one|some)"
OBJECT_CLAUSE+="\\s+${object_clause_noun}|it|they|we|you|he|she)\\s+${object_clause_verb}\\b"
OBJECT_CLAUSE_MSG='object clause -- write "a count not given by the host", not "a count (that) the host does not give"'

# A verb followed by "none": "is in none of them", "matches none", "a camera that states
# none". Write "is not in any of them", "does not match any", "does not state one". The
# verb is a form of "be", or any word ending in "-s" or "-ed", and one adverb or
# participle and one preposition may stand between it and "none" ("is used in none").
# The match is case sensitive, so Python's None is left alone. "Has none" reads like
# "has no" and is left out, and so is "there is none".
verb_none_be='(?<!\b[Tt]here\s)(?:is|are|was|were|be|been|being)'
verb_none_participle='seen|taken|given|drawn|written|shown|known|found|held|kept|made'
verb_none_prep='in|on|to|of|at|from|for|with|by|under|among|across|between'
VERB_NONE="\\b(?:${verb_none_be}|(?!(?:${not_verb})\\b)[a-z]+(?:s|ed))"
VERB_NONE+="(?:\\s+(?:[a-z]{2,}(?:ly|ed)|${verb_none_participle}))?(?:\\s+(?:${verb_none_prep}))?\\s+none\\b"
VERB_NONE_MSG='verb + "none" -- write "is not in any", "does not match any", or "does not state one"'

# "X, not Y" and "X, never Y". The documentation check and --diff share this pattern.
X_NOT_Y=',\s+(not|never)\s+\w'
X_NOT_Y_MSG='X-not-Y: keep only if a reader would genuinely expect Y; rewrite X-never-Y'

# A limit restated by a negation at the end of a sentence: "compares the Voyager 1
# frames against this entry, and no frame of another camera". Write "only": "compares
# this entry only against the Voyager 1 frames". The pattern asks for the sentence or
# the clause to end after the noun and one phrase after it, so that ", and no kernel
# is interpolated", a clause with its own verb, does not match.
TRAILING_NEGATION='(?i),\s+and\s+no\s+[a-z]+(?:\s+(?:of|from|in|on|for|by)'
TRAILING_NEGATION+='(?:\s+(?:a|an|the|any|another|other|its|their))?(?:\s+[a-z]+){1,2})?\s*[.;)]'
TRAILING_NEGATION_MSG='a limit stated by a trailing negation -- say "only" ("compares this entry only against the Voyager 1 frames")'

# "Honest" judges a value without saying what it is. The pattern also catches
# "honestly", "honesty", "dishonest", and a hyphenated compound, because a
# hyphen ends a word.
HONEST='(?i)\b(dis)?honest(ly|y)?\b'
HONEST_MSG='"honest" judges a value -- say what the value is or what it measures'

# Words that tell the history of a change or the process behind it, where the prose
# should describe the current state. "New Horizons" is a name, so it is left out, and
# so is a word right after a dot or right before "(", which is code ("datetime.now()").
HISTORY='(?i)(?<!\.)\b(?:now|already|still|no\s+longer|unchanged|new(?!\s+horizons\b)|legacy)\b'
HISTORY+='(?!\()'
HISTORY_MSG='history or process word -- describe the current state, without "now", "already", "still", "no longer", "unchanged", "new", or "legacy"'

# "Nothing" and "neither" state a fact by its negation. Saying what does happen is
# usually clearer.
HIDDEN_NEGATION='(?i)\b(?:nothing|neither)\b'
HIDDEN_NEGATION_MSG='"nothing" or "neither" hides a negation -- say what does happen, or use "not"'

plural() { [[ "$1" -eq 1 ]] && echo category || echo categories; }

# finish  -- print the summary and exit with the script's status
finish() {
    echo
    if [[ $ERRORS -gt 0 ]]; then
        echo "check-doc-prose: FAILED -- $ERRORS error $(plural $ERRORS)"
        [[ $WARNINGS -gt 0 ]] && echo "check-doc-prose: $WARNINGS warning $(plural $WARNINGS)"
        exit 1
    fi

    if [[ $WARNINGS -gt 0 ]]; then
        echo "check-doc-prose: passed with $WARNINGS warning $(plural $WARNINGS) to review by hand"
    else
        echo 'check-doc-prose: passed'
        [[ $SHOW_WARNINGS -eq 0 ]] && echo 'check-doc-prose: rerun with --warnings for the heuristic tier'
    fi
    exit 0
}

# ------------------------------------------------------------------ --diff ----

# The docstrings, comments, and messages added by a branch outside docs/ are prose
# too, and so is a pull request's description. ADDED holds those lines. ADDED_DOCS
# holds the lines added by the branch in the documentation files. Only the checks
# that judge a change read ADDED_DOCS, because --warnings reads the whole of each
# documentation file.
ADDED=""
ADDED_DOCS=""

# git diff from the merge base, rather than from BASE itself, so that a change
# made on BASE after the branch left it does not read as a line the branch added.
# The working tree is the other side, so uncommitted changes count.
if [[ -n "$DIFF_BASE" ]]; then
    if ! git rev-parse --verify --quiet "${DIFF_BASE}^{commit}" > /dev/null; then
        echo "check-doc-prose: FAILED -- not a commit: $DIFF_BASE" >&2
        exit 1
    fi
    if ! merge_base=$(git merge-base "$DIFF_BASE" HEAD); then
        echo "check-doc-prose: FAILED -- no merge base between $DIFF_BASE and HEAD" >&2
        exit 1
    fi
    # The prefixes are set explicitly, because diff.noprefix or diff.mnemonicPrefix in
    # a user's git config would otherwise change the "+++ b/" header the parser reads.
    # Every file is read except those under plans/, whose backlog the prose checks
    # deliberately leave alone.
    if ! diff_text=$(git diff -U0 --no-color --no-ext-diff --src-prefix=a/ \
            --dst-prefix=b/ "$merge_base" -- . ':(exclude)plans'); then
        echo "check-doc-prose: FAILED -- git diff against $DIFF_BASE did not run" >&2
        exit 1
    fi

    # Emit "path:line:text" for each added line, numbering from the hunk headers.
    if ! added_all="$(printf '%s\n' "$diff_text" | python3 -c '
import codecs
import re
import sys

HUNK = re.compile(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
path = None
line_no = 0
in_hunk = False
for raw in sys.stdin:
    line = raw.rstrip("\n")
    if line.startswith("diff --git "):
        path = None
        in_hunk = False
        continue
    if not in_hunk:
        if line.startswith("+++ "):
            # Git ends the header with a tab when the path holds a space.
            target = line[4:].rstrip("\t")
            # Git quotes a path holding a non-ASCII or special character, C style.
            if target.startswith("\"") and target.endswith("\""):
                target = codecs.escape_decode(target[1:-1])[0].decode("utf-8")
            path = target[2:] if target.startswith("b/") else None
            continue
        m = HUNK.match(line)
        if m:
            in_hunk = True
            line_no = int(m.group(1))
        continue
    m = HUNK.match(line)
    if m:
        line_no = int(m.group(1))
    elif line.startswith("+"):
        if path is not None:
            print(f"{path}:{line_no}:{line[1:]}")
        line_no += 1
    elif line.startswith(" "):
        line_no += 1
')"; then
        echo 'check-doc-prose: FAILED -- could not read the added lines' >&2
        exit 1
    fi

    # The documentation files are docs/, README.md, and CONTRIBUTING.md.
    docs_lines='^(docs/|README\.md:|CONTRIBUTING\.md:)'
    ADDED=$(printf '%s\n' "$added_all" | grep -Ev "$docs_lines")
    ADDED_DOCS=$(printf '%s\n' "$added_all" | grep -E "$docs_lines")
    echo "check-doc-prose: lines added since $DIFF_BASE ($(git rev-parse --short "$merge_base"))"
fi

# A description is read up to the release notes appended to it by CodeRabbit, which
# are generated text rather than the author's.
if [[ -n "$BODY_FILE" ]]; then
    if [[ ! -f "$BODY_FILE" ]]; then
        echo "check-doc-prose: FAILED -- no such file: $BODY_FILE" >&2
        exit 1
    fi
    if ! body_lines=$(awk -v f="$BODY_FILE" \
            -v marker='<!-- This is an auto-generated comment: release notes' '
            { sub(/\r$/, "") }
            index($0, marker) {
                $0 = substr($0, 1, index($0, marker) - 1)
                if ($0 ~ /[^[:space:]]/) print f ":" NR ":" $0
                exit
            }
            { print f ":" NR ":" $0 }' "$BODY_FILE"); then
        echo "check-doc-prose: FAILED -- could not read $BODY_FILE" >&2
        exit 1
    fi
    ADDED=$(printf '%s\n%s\n' "$ADDED" "$body_lines")
    echo "check-doc-prose: the pull request description in $BODY_FILE"
fi

if [[ -n "$DIFF_BASE" || -n "$BODY_FILE" ]]; then
    SHOW_WARNINGS=1
    report WARNING "$VERB_NO_MSG" "$(text_hits "$VERB_NO" "$ADDED")"
    report WARNING "$VERB_NONE_MSG" "$(text_hits "$VERB_NONE" "$ADDED")"
    report WARNING "$NAMES_VERB_MSG" "$(text_hits "$NAMES_VERB" "$ADDED")"
    report WARNING "$SAYS_SO_MSG" "$(text_hits "$SAYS_SO" "$ADDED")"
    report WARNING "$OBJECT_CLAUSE_MSG" "$(text_hits "$OBJECT_CLAUSE" "$ADDED")"
    report WARNING "$X_NOT_Y_MSG" "$(text_hits "$X_NOT_Y" "$ADDED")"
    report WARNING "$TRAILING_NEGATION_MSG" "$(text_hits "$TRAILING_NEGATION" "$ADDED")"
    report WARNING "$HONEST_MSG" "$(text_hits "$HONEST" "$ADDED")"
    changed=$(printf '%s\n%s\n' "$ADDED" "$ADDED_DOCS")
    report WARNING "$HISTORY_MSG" "$(text_hits "$HISTORY" "$changed")"
    report WARNING "$HIDDEN_NEGATION_MSG" "$(text_hits "$HIDDEN_NEGATION" "$changed")"
    finish
fi

USER_FILES=()
ALL_FILES=()
RST_FILES=()
missing=()
repo_root=$(pwd -P)
for f in "${FILES[@]}"; do
    if [[ ! -f "$f" ]]; then
        missing+=("$f")
        continue
    fi
    # A path spelled ./docs/... or /abs/path/docs/... names the same file as
    # docs/..., and the audience and exemption rules key on the path, so an
    # unnormalized one silently skipped those checks.
    if abs=$(cd -- "$(dirname -- "$f")" && pwd -P); then
        f="${abs#"$repo_root"/}/$(basename -- "$f")"
    fi
    ALL_FILES+=("$f")
    [[ "$f" == *.rst ]] && RST_FILES+=("$f")
    user_facing "$f" && USER_FILES+=("$f")
done

# Silently dropping a path a caller named turns a typo into a clean pass.
if [[ ${#missing[@]} -gt 0 && $EXPLICIT -eq 1 ]]; then
    printf 'check-doc-prose: FAILED -- no such file: %s\n' "${missing[@]}" >&2
    exit 1
fi

if [[ ${#ALL_FILES[@]} -eq 0 ]]; then
    echo 'check-doc-prose: no documentation files to check'
    exit 0
fi

echo "check-doc-prose: ${#ALL_FILES[@]} file(s), ${#USER_FILES[@]} user-facing"

# A filter that fails would hand every check an empty stream, and every check
# would pass. Its exit status is therefore load-bearing.
if ! PROSE_ALL="$(prose_stream "${ALL_FILES[@]}")"; then
    echo 'check-doc-prose: FAILED -- could not read the documentation prose' >&2
    exit 1
fi
if [[ ${#USER_FILES[@]} -gt 0 ]] && ! PROSE_USER="$(prose_stream "${USER_FILES[@]}")"; then
    echo 'check-doc-prose: FAILED -- could not read the user-facing prose' >&2
    exit 1
fi
if [[ ${#RST_FILES[@]} -gt 0 ]] && ! PROSE_RST="$(prose_stream "${RST_FILES[@]}")"; then
    echo 'check-doc-prose: FAILED -- could not read the reStructuredText prose' >&2
    exit 1
fi
if [[ "$PROSE_ALL" != *[![:space:]]* ]]; then
    echo 'check-doc-prose: FAILED -- the prose stream is empty' >&2
    exit 1
fi

# Packaged config filenames belong in the configuration chapter alone.
CFG_FILES=()
for f in "${ALL_FILES[@]}"; do
    [[ "$f" == docs/user_guide/user_guide_configuration.rst ]] && continue
    [[ "$f" == docs/dev_guide/* ]] && continue
    [[ "$f" == docs/*_report/* ]] && continue
    CFG_FILES+=("$f")
done
if ! PROSE_CFG="$(prose_stream "${CFG_FILES[@]}")"; then
    echo 'check-doc-prose: FAILED -- could not read the prose for the config check' >&2
    exit 1
fi

# An attribute-style identifier is obj.member. A URL, a filename, and an
# abbreviation all look like one, so remove those tokens from the line first and
# match on what is left. Removing the whole LINE instead, as this once did, let a
# line carrying both a filename and a real identifier pass unseen.
attribute_identifiers() {
    printf '%s\n' "$PROSE_USER" | PATTERN="${1:-}" python3 -c '
import os
import re
import sys

EXTS = ("rst|md|py|json|yaml|yml|png|html|txt|csv|lbl|img|fits?|tab|xml|db|gz|"
        "sh|cfg|toml|in|bak|ipynb|rst_|bdb|tls|tpc|bsp|bc|tf|ti|tm")
URL = re.compile(r"(?:https?://|ftp://|www\.)\S+")
MAILTO = re.compile(r"\b[\w.+-]+@[\w.-]+\b")
FILENAME = re.compile(r"\b[\w./-]+\.(?:%s)\b" % EXTS, re.I)
ABBREV = re.compile(r"(?i)\b(?:e\.g|i\.e|etc|vs|fig|no|sec|ch|eq|approx|cf)\.")
# A bare hostname in link text is not an attribute.
HOST = re.compile(r"\b[\w-]+(?:\.[\w-]+)+\.(?:io|com|org|net|gov|edu|dev|ai)\b", re.I)
# Naming a configuration setting by its key is allowed, and a key is dotted.
SECTIONS = ("general|environment|logging|planets|satellites|offset|bodies|rings|"
            "stars|titan|backplanes|pds4|orchestrator|techniques|"
            "results_tree|sim|feature_emission|other|ephem")
CONFIG_KEY = re.compile(r"\b(?:%s)(?:\.[a-z0-9_<>*]+)+" % SECTIONS, re.I)
DOTTED = re.compile(os.environ.get("PATTERN") or r"\b[a-z][a-z0-9_]*\.[a-z][a-z0-9_]{2,}\b")
ROLE = re.compile(r"^\S+:\d+:\s*(?:\.\.|:doc:|:ref:|\|)")

for raw in sys.stdin:
    line = raw.rstrip("\n")
    if ROLE.match(line):
        continue
    parts = line.split(":", 2)
    if len(parts) < 3:
        continue
    text = parts[2]
    for pat in (URL, MAILTO, FILENAME, HOST, ABBREV, CONFIG_KEY):
        text = pat.sub(" ", text)
    if DOTTED.search(text):
        print(line)
'
    return 0
}

# ------------------------------------------------------------------ errors ----

# "nowhere near" is ordinary English; the rule is about doing something nowhere.
report ERROR 'you cannot do something "nowhere" -- say it is not done anywhere' \
    "$(hits '\bnowhere\b(?! near)' "$PROSE_ALL")"

# The pattern is a stem so that it matches both inflections.
COROTATION_HYPHENATED='\bco-rotat'  # codespell:ignore rotat -- deliberate stem
report ERROR 'spell corotation and corotating without a hyphen' \
    "$(hits "$COROTATION_HYPHENATED" "$PROSE_ALL")"

report ERROR "$HONEST_MSG" "$(hits "$HONEST" "$PROSE_ALL")"

report ERROR 'PDS3 is not an image format -- images are VICAR, or FITS for LORRI' \
    "$(hits '(?i)PDS3[- ](format|formatted)' "$PROSE_ALL")"

report ERROR 'a shape is a physical form -- a metadata document has contents or a structure' \
    "$(hits '\bdocument shapes?\b' "$PROSE_ALL")"

report ERROR 'packaged config filename outside the configuration chapter' \
    "$(hits 'config_\d{3}_[a-z0-9_]*\.yaml' "$PROSE_CFG")"

if [[ ${#USER_FILES[@]} -gt 0 ]]; then
    report ERROR 'no "registry" in user-facing prose; a name is "named after" its class' \
        "$(hits '\bregistr(y|ies)\b|\bregisters? under\b' "$PROSE_USER")"

    report ERROR 'internal class or function name in user-facing prose' \
        "$(hits '\b(navigate_image_files|build_metadata_dict|compute_pointing|select_pointing|apply_pointing_to_obs|NavResult|NavContext|NavBase|ObsSnapshotInst|TreeRecordSource|IndexRecordSource)\b' "$PROSE_USER")"

    report ERROR 'attribute access on an internal object in user-facing prose' \
        "$(attribute_identifiers '\b(?:nav_result|obs|snapshot_inst|psf_model|nav_context|feature_set)\.[a-z_]{3,}')"
fi

# docutils does not nest inline markup, so a literal opened inside a bold span
# renders its backticks as text. Real section titles take inline markup
# perfectly well -- it is the bold pseudo-heading that breaks. Regexes cannot
# tell a nested literal from an adjacent one, or from a "**" inside a literal
# (``rho_n**2``), so scan each line and track the two states.
nested_markup() {
    # reStructuredText only: in Markdown a code span inside bold is valid.
    printf '%s\n' "$PROSE_RST" | python3 -c '
import re
import sys

# Bold and literal spans wrap across lines but never across a paragraph. The
# prose stream drops blank lines, so a gap in the line numbers is a paragraph
# break: reset the state there, and at every change of file.
prev_file = None
prev_line = None
in_literal = in_bold = flagged = False

for raw in sys.stdin:
    line = raw.rstrip("\n")
    parts = line.split(":", 2)
    if len(parts) < 3:
        continue
    path, num, text = parts[0], parts[1], parts[2]
    try:
        num = int(num)
    except ValueError:
        continue
    # A bullet or enumerated item starts a new block even with no blank line
    # before it, so it resets the state too.
    bullet = re.match(r"\s*([*+-]|\#\.|\d+\.)\s", text) is not None
    if path != prev_file or prev_line is None or num != prev_line + 1 or bullet:
        in_literal = in_bold = flagged = False
    prev_file, prev_line = path, num
    if flagged:
        continue

    i = 0
    while i < len(text):
        if text.startswith("``", i):
            if not in_literal and in_bold:
                print(line)
                flagged = True
                break
            in_literal = not in_literal
            i += 2
            continue
        if text.startswith("**", i) and not in_literal:
            in_bold = not in_bold
            i += 2
            continue
        i += 1
'
    return 0
}
report ERROR 'inline markup does not nest -- a literal inside **bold** renders its backticks' \
    "$(nested_markup)"

# ---------------------------------------------------------------- warnings ----

if [[ $SHOW_WARNINGS -eq 1 ]]; then
    report WARNING 'name what is being tested rather than calling it a gate' \
        "$(hits '\bgat(e|es|ed|ing)\b' "$PROSE_ALL")"

    report WARNING 'you cannot be "with" an absent thing -- use "that has no"' \
        "$(hits '\b(images?|frames?|runs?|records?|rows?|products?)\s+with\s+no\b' "$PROSE_ALL")"

    report WARNING 'possible missing Oxford comma -- check whether this is a list of three' \
        "$(hits ',\s+[^,]{3,60}\s+(and|or)\s+\w' "$PROSE_ALL" | grep -vP ',\s+(and|or)\s')"

    report WARNING "$X_NOT_Y_MSG" "$(hits "$X_NOT_Y" "$PROSE_ALL")"

    report WARNING "$TRAILING_NEGATION_MSG" "$(hits "$TRAILING_NEGATION" "$PROSE_ALL")"

    report WARNING 'a clause after "so" that restates the obvious should be deleted' \
        "$(hits '\bso (what|that means|you|it) \w+' "$PROSE_ALL")"

    report WARNING "$NAMES_VERB_MSG" "$(hits "$NAMES_VERB" "$PROSE_ALL")"

    report WARNING "$SAYS_SO_MSG" "$(hits "$SAYS_SO" "$PROSE_ALL")"

    report WARNING "$OBJECT_CLAUSE_MSG" "$(hits "$OBJECT_CLAUSE" "$PROSE_ALL")"

    report WARNING "$VERB_NO_MSG" "$(hits "$VERB_NO" "$PROSE_ALL")"

    report WARNING "$VERB_NONE_MSG" "$(hits "$VERB_NONE" "$PROSE_ALL")"

    if [[ ${#USER_FILES[@]} -gt 0 ]]; then
        report WARNING 'qualify "document" -- metadata document, PDS4 label, and so on' \
            "$(hits '(?<!metadata )(?<!PDS4 )(?<!PDS3 )(?<!this )(?<!the )\bdocuments?\b' "$PROSE_USER" \
                | grep -vP '(?i)\bdocument(ed|ing|ation)\b')"

        report WARNING 'say which index -- the results index or the PDS3 index' \
            "$(hits '(?<!results )(?<!PDS3 )(?<!PDS4 )\bindex\b' "$PROSE_USER" \
                | grep -vP '(?i)\bindex (file|table|column|row|of)\b')"

        report WARNING 'dotted identifier -- allowed for a JSON key or a configuration key, not for an attribute' \
            "$(attribute_identifiers)"

        report WARNING 'shape means dimensions and nothing else' \
            "$(hits '\bshapes?\b' "$PROSE_USER" \
                | grep -vP '(?i)\b(image|array|grid|mosaic|data|output)\s+shape\b')"
    fi
fi

# ----------------------------------------------------------------- summary ----

finish
