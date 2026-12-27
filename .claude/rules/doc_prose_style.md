---
description: Prose style for all SpinDoctor documentation -- audience separation, forbidden constructions, terminology, the mechanical check that enforces them, and the second reading of a pull request's prose.
---

# Documentation Prose Style

This rule governs the words in every `.rst` and `.md` file under `docs/`, plus
`README.md` and `CONTRIBUTING.md`. It sits alongside the `doc-user-guide` skill
(which governs what a user-guide chapter contains) and the `doc-dev-guide` skill
(which governs the developer guide). Where this rule and those overlap, this one
governs the sentence and that one governs the outline.

`scripts/check-doc-prose.sh` enforces the mechanically detectable half. Run it before
claiming a documentation change is done; `scripts/run-all-checks.sh` runs it too.
`--warnings` adds the heuristic tier, whose hits a person has to judge. `--diff BASE`
reads each line added by a branch since it left `BASE`, in every file except the
documentation files above and `plans/`. It runs the heuristic checks for the rules
that apply to every file (listed below) on those lines. Those lines are the
docstrings, comments, and messages, along with the code around them. It also reads
the lines added to the documentation files for words that tell history and for
"nothing" and "neither". `--body FILE` runs the same checks over a pull request
description saved in `FILE`. Run
`scripts/check-doc-prose.sh --diff origin/<base> --body <file>`, where `<base>` is
the pull request's target branch (usually `main`), before opening the pull request
and before its second reading. The rest of this rule is a review checklist -- a
human or a model has to read the prose to apply it.

Before a pull request opens, read its whole diff aloud, or as if aloud, and rewrite
any passage that does not sound like a person wrote it. The whole diff means every
added or changed passage, docstring, comment, log line, and error message, whatever
file it is in: the files listed above, `.py` files, the packaged YAML configuration
files, override files, test fixtures, and scripts. Citation comments in static-data
files quote their sources and are kept as written.

The person who opens the pull request does this reading. Someone else's statement
that they read the prose does not count, and a review of the change's accuracy is
a different review. The reading is the first item of the review checklist in
section 8, and no script can do it for you.

A second reading follows. The reader, a person or a model briefed by the
`prose-review` skill, has none of the pull request's history. The reading comes after
the code has converged and before a merge is asked for. The reader reads every added
or changed passage and the pull request's description against this rule, and checks
each number and physical term against the code. The reader reports each finding with
a suggested rewrite, and leaves the files as they are. The person who opened the pull
request settles each finding, by fixing it or by declining it with a reason, and then
posts a comment on the pull request:

```text
Prose review at <full head sha>: pass
```

The comment goes on to list each declined finding and the reason it was declined. A
later push that changes prose needs another reading of the changed lines, and another
comment at its head. An edit to the description after the reading needs another
reading of the changed description, and another comment. The second reading adds to
the opener's reading of the whole diff and does not replace it.

These rules apply to the prose of every file in the diff, as listed above, and the
second reading covers all of it:

- in section 2, the X-not-Y test and the verb + "no", verb + "none", "only",
  current-state, names, "honest", "says so", and object-clause rules;
- the clarity rules: physical terms and code names in section 3; one idea per
  sentence, purpose before mechanism, plain word order, worked examples, sentences
  read twice, scene and configuration comments, and parameter descriptions in
  section 4; and the numbers item of the review checklist in section 8.

The rest of this rule applies only to the files under `docs/`, `README.md`, and
`CONTRIBUTING.md`.

## 1. Audience separation

The user guide is for users. A user runs command-line programs, reads the files
those programs write, and reasons about images, missions, cameras, rings, and
bodies. A user has never read our source and cannot open a file inside the
installed package.

**Never in the user guide:**

- Class names used as objects (`NavResult`, `ObsSnapshotInst`).
- Attribute or field access (`nav_result.offset_px`, `obs.star_max_usable_vmag`,
  `psf_model.eval_rect`, `stars.max_smear`).
- Function names (`navigate_image_files`, `build_metadata_dict`,
  `compute_pointing`, `select_pointing`, `apply_pointing_to_obs`).
- Packaged configuration filenames (`config_050_rings.yaml` and its siblings).
  The configuration chapter states where the packaged defaults live, **once**, as
  a parenthetical aside noting that this is where developers find them. No other
  chapter repeats it.

**Legitimately user-facing, and therefore allowed:**

- Names a user types on the command line. Model and technique names
  (`NavModelStars`, `BodyLimbNav`) are the patterns passed to `--nav-models` and
  `--nav-techniques`. Say a technique is **named after the class that implements it**;
  never that it "registers under" a name, and never use the word **registry** --
  a user does not know what one is and does not need to.
- Keys a user reads in a metadata document. Name them as JSON keys, not as
  Python attributes.
- Module and class names in a chapter that documents an importable package. Say
  up front that the chapter documents an importable package, cover the
  command-line programs first, and put the module material in its own file.

Where the machinery genuinely matters to a user's understanding, name the
technique in one plain sentence and cross-reference the developer guide with
`:doc:` instead of explaining it in place.

## 2. Forbidden constructions

| Do not write | Write instead | Why |
|---|---|---|
| "marginal frames are refused, not guessed" | "marginal frames are refused" | See the X-not-Y test below. |
| "a refused frame is skipped, never guessed" | "a refused frame is skipped" | "Never" suggests that Y happens some of the time. See the X-not-Y test below. |
| "one kind of refusal is recorded nowhere" | "this kind of refusal is not recorded" | You cannot record something nowhere. |
| "an image with no usable pointing" | "an image that has no usable pointing" | You cannot be *with* an absent thing. |
| "an image the results index has no row for" | "an image that has no row in the results index" | No inverted relative clause with a stranded preposition. |
| "a count (that) the host does not give is published as None", "the file (that) the host reads" | "a count not given by the host is published as None", "the file read by the host" | A clause that makes the noun its object, with or without "that", leaves the reader to find where it ends. See the object-clause rule below. |
| "an image whose metadata document the ingest could not read" | "an image whose metadata document could not be read" | Same. |
| "one image that cannot be processed is not in the run" | "an image that cannot be processed is not in the run" | "one" reads as a count. |
| "the frame passes the system-level gate" | "the frame is accepted only when its uncertainty is below N pixels" | Name what is tested. |
| "the document shape depends on ..." | "the metadata document's contents depend on ..." | A shape is a physical form. |
| "exactly as every offset product has always been built" | (delete) | No implementation history. |
| "every program accepts the same options, so what you learn for one works for the next" | "every program accepts the same options" | Delete clauses that restate the obvious. |
| "a refused image says so", "reading the image alone would publish less, and nothing would say so" | "a refused image is recorded with the reason it was refused", "reading the image alone would publish less, without any record of it" | Say what records it and where. See the "says so" rule below. |
| "the scene names the mode", "a run naming a results index" | "the scene sets the mode", "a run that asks for a results index" | Say what happens. See the names rule below. |
| "the dataset makes no PDS4 bundle", "the section holds no entry for the bundle" | "the dataset does not make a PDS4 bundle", "the section has no entry for the bundle" | A verb followed by "no" and a noun is not how people talk. See the verb + "no" rule below. |
| "an unread pixel is in none of them" | "an unread pixel is not in any of them" | Same. See the verb + "none" rule below. |
| "compares the image library's two Voyager 1 wide-angle GEOMED frames against this entry, and no frame of another camera" | "compares this entry only against the image library's two Voyager 1 wide-angle GEOMED frames" | State a limit with "only". See the "only" rule below. |
| "the offset is now recorded" | "the offset is recorded" | Describe the current state. See the current-state rule below. |
| "the narrow-angle camera has the largest frame of any camera", "the only camera that ...", "unlike the other instruments" | "the Cassini ISS narrow-angle camera reads out 1024 by 1024 pixels" | State each instrument's facts on their own. See the instrument rules below. |
| "keeps the converged covariance an honest expression of the inliers' precision", "the axis is honestly flagged" | "keeps the converged covariance computed from the surviving inliers alone", "the axis is flagged as unobservable" | "Honest", "honestly", "honesty", and "dishonest" judge a value without saying what it is. Say what the value is or what it measures. |

### The X-not-Y test

Keep "X, not Y" only when **Y is something a reasonable reader might genuinely
expect to happen**, so that ruling it out does real work. If no reasonable person
would ever assume Y, the contrast is noise: state X alone. Do not write "X, never
Y" at all: "never" suggests that Y happens some of the time. Write "X, not Y" when
Y is a real expectation, and X alone otherwise.

`scripts/check-doc-prose.sh --warnings` flags each "X, not Y" and "X, never Y" in the
documentation files. `--diff BASE` flags them in every line added by a branch
outside the documentation files, code included. `--body FILE` flags them in a pull
request description.

- Keep: "the offset is measured against the furnished kernels, not against a
  fixed reference" -- a reader might well have assumed a fixed reference.
- Delete the contrast: "marginal frames are refused, not guessed" -- nobody
  expects a guess.
- Delete the contrast: "a refused frame is skipped, never guessed" -- nobody
  expects a guess, and "never" would suggest an occasional one.

### The gate rule

Do not use **gate** to mean "meets a criterion". It is not how the word works in
ordinary English. Replace it with wording that names exactly what is being
tested. Do not sacrifice clarity or accuracy to avoid the word -- rewrite the
sentence instead.

### The shape rule

**shape** means dimensions and nothing else. `image shape` (rows by columns) is
correct and stays. A metadata document has **contents** or a **structure**.

### The names rule

Do not use **names** or **naming** as a verb for setting, listing, selecting, asking
for, or referring to something. Say what happens instead. A scene file *sets* a
mode. A task *lists* image files. An option *selects* volumes. A run *asks for* a
results index. A chapter *refers to* the program it documents.

The noun is fine: "instrument names", "a file name". So is naming in the literal
sense: "a file named `X`", "named after the class that implements it".

`scripts/check-doc-prose.sh --warnings` flags the likely verb uses. It flags some
nouns and misses some verbs, so read each hit before changing it, and do not take a
clean run to mean none are left.

### The "honest" rule

Do not write "honest", "honestly", "honesty", or "dishonest" to judge a value, a
number, or a field. The word says that the writer approves of the value and does not
say what the value is. Say what the value is or what it measures: that it is
computed from the surviving inliers alone, or that the axis is flagged as
unobservable.

`scripts/check-doc-prose.sh --warnings` flags each use. Read each hit before
changing it.

### The "says so" rule

Do not write that something **says so** (or "said so", "say so"). It leaves the reader
to work out what is said, by what, and where. Name the message, the log line, the
metadata document's entry, or the comment, and say what it holds; if nothing records
the fact, say that instead.

`scripts/check-doc-prose.sh --warnings` flags each use in the documentation files, and
`--diff BASE` flags it in the lines added by a branch elsewhere. Read each hit before
changing it.

### The object-clause rule

Do not follow a noun with a relative clause that makes the noun its object, with or
without "that": "a count the host does not give", "a count that the host does not
give", "the file (that) the host reads", "a label (that) the caller gives", "the text
(that) its label writes", "the wing (that) the simulator draws". Write the participle
instead: "a count not given by the host", "the file read by the host", "a label given
by the caller", "the text written in its label", "the wing drawn by the simulator".
Where the participle reads badly, rewrite the sentence; putting "that" back does not
fix it. A clause that ends in a preposition is the same mistake: "an image the results
index has no row for" becomes "an image that has no row in the results index".

Two other uses of "that" are fine. A clause whose noun is its subject reads in order:
"a scene that sets a filter", "a star that peaks above 100 DN". After a verb such as
"show" or "say", "that" opens what is reported, and it is not a relative clause: "the
fits show that the effect exists".

`scripts/check-doc-prose.sh --warnings` flags the likely cases in the documentation
files, and `--diff BASE` and `--body FILE` flag them in the lines added by a branch
elsewhere and in a pull request description. The check takes any word ending in
"-s" or "-ed", or a common irregular past or past participle such as "kept" or
"drawn", as the clause's verb: "the lines of sight the view draws", "the rows it
kept". It also flags a clause with "only" between the noun and the clause ("a rule
only the render checks"), and a noun after "no" ("no frame the camera takes"). It
misses a noun that has an adjective before it ("the first frame the camera takes"),
and it flags some sentences that are fine ("the way the code works"). Read each
hit.

### The verb + "no" rule

Do not follow a verb with "no" and a noun: "makes no", "gives no", "accepts no",
"holds no", "sets no", "carries no", "counts no", "gets no", "records no", "lists
no", "rests on no", and the like, in any tense. The forms of "be" count too: "is",
"are", "was", "were", "be", "been", and "being" before "no" and a noun. Use "does
not" with the verb, use "has no", or say what does happen ("is not a peak").

- "the dataset makes no PDS4 bundle" becomes "the dataset does not make a PDS4
  bundle".
- "the section holds no entry for the bundle" becomes "the section has no entry for
  the bundle".

"Has no" is fine where it reads naturally, and the script does not flag it. It does
not flag "there" right before a form of "be" ("there is no", "there was no") either,
nor "is no longer", "is no larger than", "no matter", "no one", or "no more". Because
it reads one line at a time, it also skips a form of "be" that starts a line, so a
"there" at the end of the line above cannot cause a false hit. The script also flags
any other word ending in "-s" or "-ed" before "no" ("lights no", "sampled no"). Such a
word is often a plural noun ("the frames no longer load"), so the script skips it
before "no longer", "no larger", "no more", "no one", and "no matter". Some phrases
are ordinary English, such as "makes no difference", so read each hit before
changing it. `--warnings` flags the likely cases in the documentation files, and `--diff BASE` and
`--body FILE` flag them in the lines added by a branch elsewhere and in a pull request
description.

### The verb + "none" rule

Do not follow a verb with "none" where "not ... any" is meant: "is in none", "matches
none", "states none", "lights none", and the like, in any tense. Write "is not in
any", "does not match any", or "does not state one", or say what does happen.

- "an unread pixel is in none of them" becomes "an unread pixel is not in any of
  them".
- "``None`` for a camera that states none" becomes "``None`` for a camera that does
  not state one".

"Has none" reads like "has no" and is fine, and so is "there is none". The script
flags the likely cases wherever it runs the verb + "no" check. It matches only a
lowercase "none", so Python's `None` does not match. Read each hit.

### The "only" rule

State a limit with "only". Do not restate the limit with a negation at the end of
the sentence.

- "The realism match compares the image library's two Voyager 1 wide-angle GEOMED
  frames against this entry, and no frame of another camera." becomes "The realism
  match compares this entry only against the image library's two Voyager 1
  wide-angle GEOMED frames."

"Nothing" and "neither" can hide a fact the same way. Where one of them stands in
for what does happen, say what does happen. Where the negation is the fact, as in
"nothing records the refusal", keep it. `--warnings` flags a trailing ", and no"
phrase in the documentation files. `--diff BASE` and `--body FILE` flag that phrase,
and "nothing" and "neither", in the lines added by a branch and in a pull request
description.

### The current-state rule

Prose describes the code, the files, and the programs as they are. Words that tell
the history of a change or the process behind it, such as "now", "already", "still",
"no longer", "unchanged", "new", and "legacy", do not belong in documentation,
comments, or a pull request's description. The commit messages hold the history.

- "the offset is now recorded" becomes "the offset is recorded".

`--diff BASE` flags these words in every line added by a branch, the documentation files
included, and `--body FILE` flags them in a pull request description. "New" is
ordinary English in "a new run directory", so read each hit.

### Say a shared property once

When something holds for every item in a set, say it once, about the set. Do not
repeat it for each item, and do not keep a list of the items it holds for, because
that list has to change whenever an item is added.

For example, every configuration section's settings are checked when the file is
read. A user-guide page that describes the sections in turn says that once, before
the first section. It does not end each section by saying that its settings are
checked when the file is read.

### The instrument rules

Per-instrument details belong only in the instrument chapters of the user guide
and the developer guide (`docs/user_guide/instruments/` and
`docs/dev_guide/instruments/`). Every other chapter is shared prose. Shared prose
never assumes which instruments exist, or which of them turn a feature on.

- In a shared chapter, do not write "which one instrument turns on". Say what the
  feature does and how it is turned on, and let each instrument chapter say whether
  its instrument uses it.
- Never compare instruments, in a shared chapter or an instrument chapter. Do not
  write "the only camera that ...", "the largest of any camera", or "unlike the
  others". State each instrument's facts on their own.

## 3. Terminology

- **Never bare "document".** Write **metadata document**, **PDS4 label**, or
  whatever it actually is.
- **Never bare "index".** There are two, and they are unrelated: the **results
  index** (our one row per navigated image) and the **PDS3 index** (the index
  table shipped with a PDS3 volume). Every mention says which. When only one is
  relevant, name that one and do not mention the other.
- **PDS3 is not an image format.** It is an archive organization. Cassini ISS,
  Voyager ISS, and Galileo SSI images are **VICAR**; New Horizons LORRI images
  are **FITS**.
- The corrected **pointing** is what a downstream consumer uses. The **offset**
  is a correction relative to the SPICE kernels furnished when the image was
  navigated; wherever an offset is described, name those kernels, because without
  them the offset means nothing.
- **corotation** and **corotating** take no hyphen.
- American spelling throughout. `codespell` fails the build otherwise; see
  `CLAUDE.md` for the allow-list policy.
- **Define a term before using it.** A chapter that uses *feature*, *polarity*,
  *confidence*, *curator*, *identity key*, or *rank deficiency* must have
  introduced it, or must link to the chapter that does.
- **Use a physical term correctly, at a named point.** The phase angle is the angle
  at a target between the directions to the Sun and to the observer. It is measured
  at a point, and a direction does not have one. Incidence and emission angles, elevation
  above the ring plane, the lit and unlit faces, the opening angle, the ring pole,
  the line of sight, and the optical axis each have one meaning too. Use one word
  for one thing within a file: "optical axis" or "boresight", and only one of them.
  - "phase_angle_deg: The phase angle of the Sun's direction in the ring frame"
    becomes "phase_angle_deg: The phase angle at the ring center, between the
    directions to the Sun and to the observer".
- **A code name never stands in for meaning.** A sentence makes sense with the
  function or key name taken out. Say what the thing does, and put the name in
  parentheses after it.
  - "frames at least :data:`PICK_SPACING_S` apart" becomes "frames at least 10
    minutes apart (:data:`PICK_SPACING_S`)".

## 4. Sentence mechanics

- One idea per sentence. Write short declarative sentences, with no stacked
  subordinate clauses and no chain of clauses joined by colons, semicolons, or
  commas. A convoluted paragraph becomes two or three plain sentences.
  - "The law is ``slope * max(x - onset, 0)`` in raw pixels squared, fitted to the
    stars' variances by least absolute deviations, since the faint stars' ratios are
    noisy and carry a heavy tail, with bootstrap errors over the stars." becomes
    "The law is ``slope * max(x - onset, 0)``, in raw pixels squared. It is fitted
    to the stars' variances by least absolute deviations, because the faint stars'
    ratios are noisy and have a heavy tail. Its errors are bootstrapped over the
    stars."
- Purpose before mechanism. Say what a thing does and why, then how.
  - A docstring that opens with "The ring renderer lifts the line of nodes onto the
    plane perpendicular to the line of sight to the ring center", and reaches "The
    planet's pole is then the ring pole" four sentences later, becomes one that
    opens with "The turn that puts the planet's pole on the ring pole, so that the
    planet and its rings are drawn with the same tilt." The mechanism follows.
- Plain word order: subject, verb, object. Do not move an object or a clause to the
  front of a sentence. Do not bend a sentence to avoid a word banned by this rule. When
  a rewrite made to pass a check reads worse, rewrite the whole sentence.
  - "What of the rings a twin leaves out, and the planets whose rings it cannot
    draw, :func:`undrawn_in_view` lists" becomes "Each twin carries a list of the
    parts of the rings left out of it, and of the planets whose rings cannot be
    drawn (:func:`undrawn_in_view`)".
- Do not pack a worked example or a run of numbers into a rule. Give a worked number
  its own short sentence or a table, or drop it when a test holds it.
  - "Its width at the top, bottom, left, and right edges is 5, 12, 10, and 17
    pixels for the Voyager 1 narrow angle camera against the medians of 3, 11, 10,
    and 16 on the camera's GEOMED frames, 4, 14, 5, and 8 against 2, 12, 2, and 7
    for the Voyager 1 wide angle camera, ..." becomes a table with a row for each
    camera and a column for each edge, the simulated width beside the archive
    median.
- A sentence you have to read twice is a fault even when no other rule applies.
  - "The spread is a sampled Gaussian per axis whose sigma is set so that the taps
    have the requested variance, which varies continuously with the variance, so
    its second moment is the requested variance at every size" becomes "The spread
    is a sampled Gaussian per axis. Its sigma is chosen so that the taps' second
    moment equals the requested variance at every size."
- A comment in a scene or configuration file describes the scene or the setting.
  The code that reads the setting is described in the code.
  - "measured at one phase angle, and the renderer holds this value at other phases
    with a warning" becomes "measured at one phase angle, so the curve has the same
    value at every phase angle".
- A parameter's description says what the value is, its units, and what its
  default means.
  - A description of `edge_skip` that says limb points near the frame's edge are
    skipped, without saying how near, becomes "Limb points nearer than this many
    pixels to the frame's edge are skipped."
- Ground an explanation in real images and real geometry rather than in
  abstractions.
- **Oxford comma, always.** Every list of three or more items separated by "and"
  or "or" takes a comma before the conjunction.
- Do not describe a limitation as fundamental when it is a convention. Splitting a
  large mission into chunks is a convenience that lets each chunk's success be
  assessed before the next one starts; nothing limits how many images one run can
  process.
- Do not include a hypothetical a user would never meet -- a hand-built record in
  the results tree, a batch that did not contain exactly one image.
- Issue numbers appear only in `..` comments, never in running prose.

## 5. Cross-references

Every mention of a command-line program links, on first mention in the chapter,
to the chapter that documents it:

| Program | Chapter |
|---|---|
| `sd_offset` | `user_guide_navigation_running` |
| `sd_offset_cloud_tasks` | `user_guide_navigation_cloud_tasks` |
| `sd_consolidate_metadata` | `user_guide_consolidate_metadata` |
| `sd_create_ck` | `user_guide_ck_kernels` |
| `sd_backplanes` | `user_guide_backplanes` |
| `sd_create_bundle` | `user_guide_pds4_bundle` |
| `sd_mosaic`, `sd_mosaic_display` | `user_guide_reprojection` |
| `sd_backplane_viewer` | `user_guide_backplanes` |
| `sd_create_simulated_image` | `user_guide_simulated_images` |
| `sd_results_index` | `user_guide_results_index` |
| `sd_stats_report` | `user_guide_statistics` |

## 6. reStructuredText mechanics

- Wrap prose at 90 characters. Do not hand-wrap inside a table.
- Heading levels within a file: title takes an over- and under-line of `=`,
  sections `=`, subsections `-`, sub-subsections `^`. An underline is at least as
  long as its title.
- **Inline markup does not nest.** A literal opened inside a bold span renders its
  backticks as visible text, so `**No orbit model (``--orbit-model none``)**` is
  broken. Real section titles take inline markup correctly -- a heading containing
  ``code`` is fine -- so the fix is to stop using bold as a pseudo-heading, not to
  strip backticks from headings.

## 7. Cloud tasks

Cloud tasks is a work-queue package supplied by the Ring-Moon Systems Node,
distributed as `rms-cloud-tasks` and documented at
<https://rms-cloud-tasks.readthedocs.io>. The `*_cloud_tasks` programs are
workers that the cloud task system runs on a cloud compute instance; **a user
never runs one directly**.

That explanation lives in one place, `user_guide_cloud_tasks` under General
Concepts. A chapter that documents a program does **not** repeat it: it states
that program's own JSON task format, which differs from every other program's,
and links back to the concepts chapter for what cloud tasks is. Five copies of the
general explanation read as distrust of the reader.

## 8. Review checklist

The script cannot judge these. Read for them:

1. Before the pull request opens, read the whole diff through as if aloud: every
   added or changed passage, docstring, comment, log line, and error message. Does
   it sound like something a person would write? If not, rewrite it. This applies
   to comments in every file the repository holds as much as to the files under
   `docs/`: `.py` files, the packaged YAML configuration files, override files,
   test fixtures, and scripts. Citation comments in static-data files quote their
   sources and are kept as written. The person who opens the pull request does this
   reading; someone else's statement that they read it does not count, and a review
   of accuracy is not this review. These are the usual signs that a passage fails:
   - Stacked nouns: "the schema-version mismatch remedy step".
   - A chain of qualifiers in front of one word: "the first completed
     current-schema root ingest".
   - A parenthetical inside a parenthetical.
   - A key or identifier where an ordinary word would do. "When the image failed"
     says the same thing as "when `status` is `error`".
   - A relative clause packed in front of the verb: "a mode the scene's detector
     chain never renders is disabled with a tooltip saying so". Write instead: "If
     the scene's detector chain can't render a mode, the mode is disabled, and its
     tooltip says why." The same goes for "a name the catalog does not know leaves
     the selection as it is", from a docstring. Write instead: "If the catalog
     doesn't know the name, the selection stays as it is."
   - A verb followed by "no" and a noun, or by "none": "the section holds no
     entry", "the pixel is in none of them".
   - A sentence you have to read twice to follow.
2. Would a user who has never seen our source understand every sentence?
3. Is every term defined before it is used, or linked to where it is defined?
4. For each "X, not Y": would a reasonable reader have expected Y? Is there an
   "X, never Y" (always rewrite it)?
5. Does each command-line option say what it does, what it looks at, and how
   expensive it is?
6. Is any passage explaining how the code works rather than what the program does?
7. Does any sentence appeal to history, or to how a product has always been built?
8. Is a convention described as a requirement?
9. Is something that holds for every item said once per item, or kept as a list of
   the items it holds for?
10. Does a shared chapter assume which instruments exist, or say which one turns a
    feature on? Does any chapter compare one instrument with another?
11. Is every number right for the current code, configuration, and scene keys?
    Recompute each number the change could have moved. A margin given as "29 pixels
    for the narrow angle camera", where the margin formula at the scene's settings
    gives 33, is wrong even when the prose around it reads well.
12. After the code has converged, has a reader with none of the pull request's
    history read every added or changed passage and the description, and has the
    opener posted `Prose review at <full head sha>: pass` at the current head, with
    each declined finding and its reason? See the second reading at the top of this
    rule.
