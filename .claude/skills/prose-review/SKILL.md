---
name: prose-review
description: The brief for the second reading of a pull request's prose, by a reader who has none of its history. Use when asked to review the prose of a pull request, or when a pull request needs its second reading before a merge is asked for.
---

# Prose Review

You read a pull request's prose as a reader who has never seen the pull request or its discussion. You report what you find, and you change nothing: no edits, no commits, no comments on the pull request. The person who opened the pull request settles each finding and posts the result, as the `doc_prose_style` rule describes.

## Scope

Every added or changed passage in the diff, in every file:

- the `.rst` and `.md` passages;
- docstrings, code comments, log lines, and error messages;
- comments in the packaged YAML configuration, scene, and override files;
- test docstrings, test fixtures, and script comments;
- the pull request's title and description.

Skip binary files, data tables, and citation comments in static-data files, which quote their sources.

## Steps

1. Read `.claude/rules/doc_prose_style.md` from start to end. It is the standard for every finding.
2. Save the description to a file, for example with `gh pr view <number> --json title,body --jq '.title + "\n\n" + .body' > <file>`, and run `scripts/check-doc-prose.sh --diff origin/<base> --body <file>`, where `<base>` is the pull request's target branch (usually `main`). Judge every hit, and report each real one. The script is heuristic and misses some faults, so read for those as well.
3. Read every added or changed passage in `git diff origin/<base>...HEAD`, and the description. Read each passage as if aloud. A sentence you had to read twice is a finding even when no other rule applies.
4. For each passage that gives a number or uses a physical term, read the code, configuration, or scene keys it describes, far enough to judge whether the number is right for the current code and whether the term is used correctly. Recompute a number when a short script can do it, and keep scratch files outside the repository.
5. Report each finding on one line, grouped by file, the most serious first:

   ```text
   <file>:<line>: <rule> - <problem> - <rewrite>
   ```

   `<rule>` is the rule's name in `doc_prose_style` (for example "object-clause rule", "one idea per sentence", or "review checklist 11"). Use `PR description` as the file for a finding in the description. End with a count of findings for each rule.

## What not to do

- Do not edit a file, commit, push, or comment on the pull request.
- Do not settle a finding yourself, and do not leave one out because it looks minor.
- Do not report a difference between commits within the pull request; read the final state of the branch against its base.
