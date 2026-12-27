---
name: pull-request
description: PR structure, purpose, implementation details, testing evidence, and review checklist. Use when writing a pull request title or description, or when reviewing a pull request.
---

# Pull Request Standards

## Scope of review

Treat the PR as a **single unit of change**. The diff to review is the set of all commits on the current branch back to its **immediate root** (the merge-base with the target branch). Consider the net result of those commits together; do **not** comment on differences that exist only between commits within the PR (e.g. "you fixed X in a later commit" or "commit 2 undid part of commit 1"). Review the final state of the branch against the base. Do not explicitly word wrap lines; allow GitHub to flow them automatically.

## Principles

1. **Descriptive title** — Summarize the change in an imperative sentence (e.g., "Add caching to profile lookup").
2. **Purpose first** — Explain *why* the change is needed before *how* it was done.
3. **Scope** — One logical change per PR. Split unrelated changes into separate PRs.
4. **Testing evidence** — Document automated and manual testing performed.
5. **Impact assessment** — Note potential effects on the public API, performance, or dependent packages (Potential Impacts section).
6. **Linked issues** — Reference related GitHub issues using `Closes #NNN` syntax. Each issue must be listed separately like `Closes #NNN. Closes #MMM.`.

## Template

The PR template is in `.github/pull_request_template.md` and is applied automatically when a new PR is opened. Fill out every section:

- **Purpose** — Why the change is needed; link issue with `Closes #NNN. Closes #MMM.`.
- **Changes / Implementation Details** — What changed and how it was implemented; technical approaches chosen and non-obvious design decisions.
- **Type of Change** — Check all that apply (bug fix, feature, breaking, refactor, docs, tests, CI/build).
- **Testing** — Check boxes for unit tests, integration tests, E2E tests run; describe new tests added and manual verification performed.
- **Potential Impacts** — Public API, backward compatibility, performance, downstream; write "None" if straightforward.
- **Checklist** — Style, mypy, docs, CHANGES.md, no debug code, no secrets/credentials, no warnings/errors, performance impact assessed, breaking changes flagged.
- **Notes** — Optional; delete only if not needed (tricky areas, follow-up work).

## Guidance

- **Library-specific** — Call out public API changes, deprecations, and migration notes in Potential Impacts.
- **Required reviewers** — Tag maintainers for changes to core modules.
- **Brevity vs. completeness** — Short enough that authors fill everything out; detailed enough for a reviewer with no other context. If understanding the context for the change requires substantial knowledge, include a discussion of the motivation for the change and its details that is suitable for a reviewer with limited knowledge of the codebase and the concepts being discussed.
- **Prose review before opening** — Before the PR opens, the person opening it reads the whole diff's prose aloud, as the `doc_prose_style` rule describes: every added or changed passage, docstring, comment, and message, in every file. Someone else's statement that they read it does not count, and a review of accuracy is not this review. Run `scripts/check-doc-prose.sh --warnings` and `scripts/check-doc-prose.sh --diff origin/<base> --body <file>` first, where `<base>` is the PR's target branch (usually `main`) and `<file>` holds the PR description; they catch a few of the common faults.
- **Second prose reading before a merge** — After the code converges and before a merge is asked for, a second reader reads every added or changed passage and the description. That reader, a person or a model briefed by the `prose-review` skill (`.claude/skills/prose-review/SKILL.md`), has none of the PR's history. The opener settles each finding and posts a comment on the PR, `Prose review at <full head sha>: pass`, listing each declined finding and the reason. A later push that changes prose needs another reading of the changed lines.
