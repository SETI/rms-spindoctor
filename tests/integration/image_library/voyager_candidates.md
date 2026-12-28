# Voyager realism-frame candidates (#1161)

Library frames for each Voyager camera, navigated with the production navigator
(`sd_offset vgiss <frame>`, one frame at a time). The operator verified all 28 frames in the first
table at the navigator's offset on 2026-12-27. The Navigator result column gives the candidate
run. Four frames navigate differently with the current navigator, and their sidecars hold the
current outcome: C1638927, C1737332, and C1737348 at another confidence tier, and the Titan
frame C3487016 as failed. Each frame's sidecar is under `images/<class>/`, except six frames
that repeat another frame's camera, exposure stratum, and content. Their sidecars are under
`realism_only/<class>/` (marked in the Class column). The realism tools read them, and the
regression suite does not navigate them. The second table holds the frames on which the navigator failed,
or whose result was weaker than the frames kept. An operator can navigate them by hand.
Exposure strata of the realism match: under 0.05 s, 0.05 to 0.5 s, 0.5 to 5 s, and 5 s or more.

| Camera | Frame | Exposure (s) | Filter | Content | Navigator result | Techniques | Matched stars | Class |
|---|---|---|---|---|---|---|---|---|
| VG1NA | C3494034 | 0.24 | CLEAR | Mimas limb (215 px across) | success, (-1.3, -51.2) px, confidence 0.99 medium | BodyBlob, BodyDiscCorrelate, BodyLimb, StarRefine, StarUniqueMatch | 0 | body_partial_overflow |
| VG1NA | C1635651 | 0.96 | GREEN | Ganymede limb (219 px across) | success, (-33.0, 82.8) px, confidence 0.99 medium | BodyBlob, BodyDiscCorrelate, BodyLimb | 0 | body_partial_overflow |
| VG1NA | C3487016 | 5.76 | ORANGE | Titan limb (209 px across) | success, (-147.3, -37.7) px, confidence 0.88 medium | StarRefine, StarUniqueMatch, TitanHaze | 0 | body_partial_overflow |
| VG1NA | C1737348 | 0.48 | CLEAR | stars (Taurus) | success, (86.0, -265.8) px, confidence 0.93 high | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 7 | star_dominated |
| VG1NA | C1737332 | 0.96 | CLEAR | stars (Taurus) | success, (90.1, -242.3) px, confidence 0.93 medium | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 7 | star_dominated |
| VG1NA | C1737336 | 0.96 | CLEAR | stars (Taurus) | success, (94.0, -248.4) px, confidence 0.93 high | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 6 | star_dominated (realism only) |
| VG1WA | C1640315 | 0.09 | CLEAR | Ganymede limb (336 px across) | success, (9.1, -11.9) px, confidence 0.99 medium | BodyBlob, BodyDiscCorrelate, BodyLimb | 0 | body_partial_overflow |
| VG1WA | C1642205 | 0.72 | BLUE | Callisto limb (342 px across) | success, (-26.5, -32.6) px, confidence 0.99 medium | BodyBlob, BodyDiscCorrelate, BodyLimb, StarRefine, StarUniqueMatch | 0 | body_partial_overflow |
| VG1WA | C1638927 | 15.36 | SODIUM | Io limb (335 px across) | success, (-20.6, -21.1) px, confidence 0.99 medium | BodyBlob, BodyDiscCorrelate, BodyLimb | 0 | body_partial_overflow |
| VG1WA | C1737237 | 0.48 | CLEAR | stars (Taurus) | success, (-8.4, -34.6) px, confidence 0.93 medium | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 11 | star_dominated |
| VG1WA | C1737343 | 3.84 | CLEAR | stars (Taurus) | success, (-3.7, -55.7) px, confidence 0.94 medium | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 33 | star_dominated |
| VG1WA | C1737306 | 5.76 | CLEAR | stars (Taurus) | success, (-12.9, -39.4) px, confidence 0.89 medium | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 45 | star_dominated |
| VG1WA | C1737335 | 7.68 | CLEAR | stars (Taurus) | success, (-2.4, -53.3) px, confidence 0.90 medium | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 42 | star_dominated (realism only) |
| VG2NA | C2058302 | 0.24 | BLUE | Ganymede limb (226 px across) | success, (19.0, 69.5) px, confidence 0.99 medium | BodyBlob, BodyDiscCorrelate, BodyLimb | 0 | body_partial_overflow |
| VG2NA | C1138709 | 3.84 | CLEAR | Triton limb (575 px across) | success, (263.7, -41.2) px, confidence 0.99 low | BodyBlob, BodyDiscCorrelate, BodyLimb, StarFieldFromCatalog, StarRefine, StarUniqueMatch | 1 | body_partial_overflow |
| VG2NA | C1205245 | 0.36 | CLEAR | stars (Orion) | success, (-19.1, 32.5) px, confidence 0.87 high | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 6 | star_dominated (realism only) |
| VG2NA | C1205151 | 0.48 | CLEAR | stars (Pleiades) | success, (150.4, 26.7) px, confidence 0.94 high | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 9 | star_dominated |
| VG2NA | C1205202 | 0.96 | CLEAR | stars (Pleiades) | success, (70.0, -23.5) px, confidence 0.94 high | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 11 | star_dominated |
| VG2NA | C1205128 | 1.44 | CLEAR | stars (Pleiades) | success, (9.6, -83.7) px, confidence 0.81 medium | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 7 | star_dominated (realism only) |
| VG2NA | C2032603 | 5.76 | BLUE | stars (Sky) | success, (7.0, -42.7) px, confidence 0.78 medium | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 5 | star_dominated |
| VG2WA | C2065233 | 0.0225 | CLEAR | Europa limb (217 px across) | success, (19.4, 9.1) px, confidence 0.82 low | BodyBlob, BodyLimb | 0 | body_partial_overflow (realism only) |
| VG2WA | C2061703 | 0.045 | GREEN | Callisto limb (324 px across) | success, (28.9, 126.3) px, confidence 0.99 medium | BodyBlob, BodyDiscCorrelate, BodyLimb, StarRefine, StarUniqueMatch | 0 | body_partial_overflow |
| VG2WA | C1139416 | 1.92 | GREEN | Triton limb (280 px across) | success, (-1.0, -20.8) px, confidence 0.87 medium | BodyBlob, BodyDiscCorrelate, BodyLimb, StarFieldFromCatalog, StarRefine, StarUniqueMatch | 3 | stars_plus_body |
| VG2WA | C1137515 | 7.68 | ORANGE | Neptune limb (912 px across) | success, (6.2, -3.5) px, confidence 0.79 low | BodyDiscCorrelate, BodyLimb, StarFieldFromCatalog, StarRefine, StarUniqueMatch | 0 | body_partial_overflow |
| VG2WA | C1036118 | 0.18 | CLEAR | stars (Star) | success, (-22.3, -6.1) px, confidence 0.86 high | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 4 | star_dominated |
| VG2WA | C1036959 | 0.96 | CLEAR | stars (Star) | success, (21.5, -5.7) px, confidence 0.52 medium | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 3 | star_dominated (realism only) |
| VG2WA | C1205026 | 3.84 | CLEAR | stars (Pleiades) | success, (-7.4, -0.6) px, confidence 0.87 medium | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 58 | star_dominated |
| VG2WA | C1205207 | 7.68 | CLEAR | stars (Pleiades) | success, (8.5, -4.0) px, confidence 0.94 medium | StarFieldFromCatalog, StarRefine, StarUniqueMatch | 60 | star_dominated |

## Navigated and left for an operator

| Camera | Frame | Exposure (s) | Filter | Content | Navigator result |
|---|---|---|---|---|---|
| VG1NA | C1609107 | 0.48 | VIOLET | Jupiter limb (1362 px across) | failed (all_techniques_spurious) |
| VG1NA | C1618843 | 0.48 | VIOLET | Jupiter limb (1930 px across) | failed (all_techniques_spurious) |
| VG1NA | C3472005 | 1.44 | GREEN | Saturn limb (1266 px across) | failed (all_techniques_spurious) |
| VG1NA | C1635434 | 2.88 | UV | Io limb (203 px across) | success, (-51.8, -205.9) px, confidence 0.40 low |
| VG1NA | C1622017 | 3.84 | UV | Jupiter limb (2240 px across) | failed (all_techniques_spurious) |
| VG1NA | C3487024 | 15.36 | UV | Titan limb (209 px across) | failed (all_techniques_spurious) |
| VG1NA | C1737338 | 0.48 | CLEAR | stars (Taurus) | success, (89.0, -260.0) px, confidence 0.79 medium |
| VG1NA | C1737344 | 0.48 | CLEAR | stars (Taurus) | success, (91.7, -266.0) px, confidence 0.87 high |
| VG1NA | C1737330 | 0.96 | CLEAR | stars (Taurus) | success, (109.0, -234.0) px, confidence 0.79 medium |
| VG1NA | C1737334 | 0.96 | CLEAR | stars (Taurus) | success, (102.6, -248.0) px, confidence 0.93 high |
| VG1NA | C3479313 | 5.76 | CLEAR | stars (Sky) | failed (all_techniques_spurious) |
| VG1NA | C3481857 | 5.76 | CLEAR | stars (Sky) | failed (all_techniques_spurious) |
| VG1NA | C3506950 | 5.76 | CLEAR | stars (Sky) | failed (all_techniques_spurious) |
| VG1WA | C1637241 | 0.045 | CLEAR | Jupiter limb (2053 px across) | conflicted, (-5.3, -22.6) px, confidence 0.21 conflicted |
| VG1WA | C1635412 | 0.09 | GREEN | Jupiter limb (1126 px across) | success, (-398.7, 18.5) px, confidence 0.40 medium |
| VG1WA | C1642447 | 0.96 | GREEN | Callisto limb (523 px across) | success, (-29.0, -41.8) px, confidence 0.99 low |
| VG1WA | C1634812 | 3.84 | CH4_JS | Jupiter limb (988 px across) | failed (all_techniques_spurious) |
| VG1WA | C3491830 | 15.36 | CLEAR | Titan limb (517 px across) | failed (all_techniques_spurious) |
| VG1WA | C1737241 | 0.48 | CLEAR | stars (Taurus) | success, (-6.9, -33.6) px, confidence 0.89 medium |
| VG1WA | C1737208 | 0.96 | CLEAR | stars (Orion) | failed (all_techniques_spurious) |
| VG1WA | C1737216 | 0.96 | CLEAR | stars (Orion) | conflicted, (-5.1, -36.7) px, confidence 0.20 conflicted |
| VG2NA | C4385715 | 0.005 | GREEN | Saturn limb (2464 px across) | failed (all_techniques_spurious) |
| VG2NA | C2041743 | 0.36 | VIOLET | Jupiter limb (2007 px across) | failed (all_techniques_spurious) |
| VG2NA | C4363030 | 0.96 | CLEAR | Saturn limb (1041 px across) | failed (all_techniques_spurious) |
| VG2NA | C4392844 | 1.92 | GREEN | Titan limb (215 px across) | failed (all_techniques_spurious) |
| VG2NA | C4378616 | 2.88 | VIOLET | Saturn limb (1719 px across) | failed (all_techniques_spurious) |
| VG2NA | C2684415 | 15.36 | UV | Miranda limb (367 px across) | success, (-90.4, -294.5) px, confidence 0.58 low |
| VG2NA | C1127520 | 30.72 | UV | Neptune limb (948 px across) | failed (all_techniques_spurious) |
| VG2NA | C1154706 | 0.48 | UV | stars (Vega) | failed (all_techniques_spurious) |
| VG2NA | C1205117 | 0.96 | CLEAR | stars (Pleiades) | success, (73.0, 0.4) px, confidence 0.94 high |
| VG2NA | C4288814 | 0.96 | CLEAR | stars (Star) | failed (all_techniques_spurious) |
| VG2NA | C4402354 | 5.76 | CLEAR | stars (Sky) | failed (all_techniques_spurious) |
| VG2NA | C1993301 | 7.68 | ORANGE | stars (Sky) | failed (all_techniques_spurious) |
| VG2WA | C4398208 | 0.36 | BLUE | Saturn limb (1675 px across) | failed (all_techniques_spurious) |
| VG2WA | C2063132 | 0.48 | CLEAR | Ganymede limb (250 px across) | conflicted, (-7.8, 24.1) px, confidence 0.26 conflicted |
| VG2WA | C2063300 | 1.92 | CH4_JS | Jupiter limb (1565 px across) | failed (all_techniques_spurious) |
| VG2WA | C2683919 | 2.88 | VIOLET | Uranus limb (1823 px across) | failed (all_techniques_spurious) |
| VG2WA | C2065036 | 15.36 | SODIUM | Europa limb (201 px across) | success, (-5.0, 14.0) px, confidence 0.83 low |
| VG2WA | C1242935 | 0.18 | CLEAR | stars (Star) | skipped by the navigator (no result written) |
| VG2WA | C1154536 | 0.48 | VIOLET | stars (Vega) | failed (all_techniques_spurious) |
| VG2WA | C4288545 | 0.48 | CLEAR | stars (Star) | conflicted, (0.8, 16.6) px, confidence 0.19 conflicted |
| VG2WA | C0959837 | 0.96 | CLEAR | stars (Neptune) | failed (all_techniques_spurious) |
| VG2WA | C1037027 | 0.96 | CLEAR | stars (Star) | success, (9.6, -10.5) px, confidence 0.77 medium |
| VG2WA | C2000224 | 2.88 | CLEAR | stars (Arcturus) | failed (all_techniques_spurious) |
| VG2WA | C4401045 | 5.76 | CH4_JS | stars (Sky) | failed (no_features_extracted) |
| VG2WA | C1138532 | 15.36 | CLEAR | stars (Sigma Sgr) | failed (all_techniques_spurious) |
| VG2WA | C4162937 | 15.36 | CLEAR | stars (Sky) | failed (no_signal_in_image) |
