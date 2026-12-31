# Saturn Ring Twin Visual Critique

**Date:** 2026-12-31
**Baseline:** PR 1742 (issue 918, Saturn's rings drawn from stored profiles) at 16c5d0b56.
**Question:** how do 27 real Cassini ISS ring frames differ, by eye, from their simulated twins,
and which differences would change what a ring navigator sees?
**Method:** the 27 frames of the #918 twin survey were chosen to cover ring region, radial
resolution, phase, observer opening and Sun elevation, lit and unlit face, Saturn in view, and
the planet's shadow on the rings. Each twin was rendered with PR 1742's code at its frame's
navigated offset. One agent viewed every real-and-twin image pair and the survey's contact
sheets, and measured crops, radial profiles, and edge positions on the saved arrays and on
oops backplanes at the navigated pointing. The survey's outputs (images, arrays, backplanes, the
twins' notes on what they leave out, and the per-frame analysis) are not in the repository; the
file names below refer to them. Frame IDs drop the `_1` suffix. "oops edge" means the oops
prediction at the navigated pointing, at which the twin is drawn. "px" is image pixels. This is
a frozen snapshot; nothing in it is maintained.

What `fields/<id>.json` records as left out is narrow: the radii outside the main rings
(66,900 to 74,000 km and 136,770 to 140,612 km) on 8 frames, regions drawn at a stand-in factor,
and catalog edges drawn by the profile alone. Most differences below are therefore unexplained by those
notes. Where I checked the code or a scene instead, I say so.

## Recurring differences, ranked by how much they would matter to a ring navigator

1. **Narrow dense ringlets are too dim or missing, and gaps are blacker than real.** This
   changes what RingEdge locks on in the frames where the real frame's brightest edges belong to
   these features.
   - Too dim: the Titan ringlet (77,870 km) peaks at 0.00309 real against 0.00047 twin, 6.6
     times (N1610497512, unlit). The Bond ringlet (88,700 to 88,720 km) is 1.7 to 2.4 times
     brighter in the real frame per 4 km bin, peak 0.0486 against 0.0205 (N1881369638, lit); the
     real ringlet also shows two strands, the twin's is a flat top-hat. The outermost 20 km of
     the B ring (117,470 to 117,490 km) is 1.45 times brighter and grainy in the real frame
     (N1627300636).
   - Missing: a narrow feature inside the Laplace gap at about 119,923 km, 0.00179 real against
     0.00016 twin; the scene puts no feature between 119,845 and 120,036 km (N1872471216). The
     Encke gap ringlets, including the kinked one at about 133,586 km, appear in the real gap
     and not in the twin (N1868840107, gap p90 peak 0.032; N1870084830 0.0015; also visible in
     N1836299269, N1871340211, and N1739514287).
   - Gaps: real gap level over the ring beside it, against the twin's (`analysis/*.json`):
     Encke 0.02 to 0.08 against 0.00 to 0.01 on 7 frames; Huygens 0.06 to 0.09 against 0.01 to
     0.04 (N1541398634, N1549740663, N1719734859); Laplace 0.19 to 0.88 against 0.04 to 0.16
     (N1549740663, N1719734859, N1869314818, N1872471216); Colombo 0.19 and 0.33 against 0.06
     and 0.10 (N1610497512, N1856356869). Herschel and Russell agree.
   - Cause: unexplained by `fields/`.

2. **Fine radial structure is blurred or absent in the twin at high resolution.** Density-wave
   trains and sharp narrow ringlets that dominate the real frame's edge content are reduced to
   broad soft bands. The edge positions the analysis measured still agree (24 of 36 within
   0.3 px, `run4/ANALYSIS.md`), but the twin offers a navigator far fewer and weaker edges, so
   a technique's feature count and sigma on a twin will not represent the real frame.
   Narrow-peak counts in my radial profiles, real against twin:
   - N1868840107 (0.5 km/px, 1 km bins, prominence > 0.002): 79 against 5. The real frame
     shows a resolved wave train; the twin shows broad bands only.
   - N1870084830 (0.5 km/px, 1 km bins, > 0.0003): 61 against 4.
   - N1746984559 (2.8 km/px, 4 km bins, > 0.0015): 75 against 23.
   - N1739514287 (2.8 to 6.7 km/px, 4 km bins, > 0.002): 40 against 7.
   - N1836299269 (2.9 km/px, 4 km bins, > 0.0008): 32 against 3.
   - N1627300636 (1.6 km/px, 2 km bins, > 0.0004): 32 against 1.
   - N1862625849 (1.9 km/px, 2 km bins, > 0.004): 41 against 19.
   - The bright banded feature at 134,260 to 134,360 km spans 1.46 times max over min in the
     real profile and 1.09 in the twin (N1871340211).
   - Checked, partial: the twin's ring profile is a table sampled every 4.0 km (scene YAML,
     `SHEET-B` and `SHEET-CD` profiles of N1627300636), so it cannot carry structure narrower
     than about 8 km. That does not account for missing features 22 km apart (116,650 and
     116,672 km on N1627300636). Otherwise unexplained.

3. **The planet's shadow edge on the rings lies 4 to 14 px further into the lit rings in the
   real frame, and is soft.** On all three shadow frames the twin's edge sits on the oops edge
   to within 2 px; the real edge does not.
   - N1541398634: twin edge lower by a median 4.0 px (16 column bands of 64 px, steepest log gradient);
     10 to 90% width 6 to 24 px real against 2 to 3 px twin.
   - N1549740663: real half-level edge 5 to 14 px toward the lit side (median of the clean rows
     -8 px); width 17 to 50 px against 2 to 4 px.
   - N1856356869: real 12 to 14 px toward the lit side at every clean row; width 16 to 30 px
     against 2 to 3 px.
   - Along the measuring row or column these offsets are 60 to 140 km in the ring plane on
     N1541398634 and N1549740663 and about 230 to 250 km on N1856356869 (an overestimate of the
     perpendicular distance, since the edge is oblique).
   - No curvature difference was measurable: the real-minus-twin offset is constant within
     about 3 px along each edge.
   - Navigation: the navigator masks ring features inside the oops shadow
     (`remove_planet_shadow` in `nav_model_rings.py`). On a twin the shadow boundary falls on
     that mask; on a real frame it falls 4 to 14 px inside the modeled, unmasked rings, where an
     edge detector sees a strong boundary the model does not hold.
   - Checked: the twin's shadow has no penumbra; a boundary pixel is lit by its area outside the
     shadow (`sim/render/rings/shadows.py` docstring). The offset itself is unexplained.

4. **Saturn's disc and limb differ.**
   - NAC frames: the real limb is soft, 10 to 90% width 24 to 37 px, against 1 to 2 px in the
     twin (N1851728792, N1869314818).
   - The twin has a bright band along the limb: 50 px inside the limb it reads 0.57 to 0.62
     against real 0.46 to 0.49 (N1851728792), and 0.665 to 0.673 against 0.47 to 0.49
     (N1869314818). At 300 px inside, the two agree within about 0.03.
   - Limb position: the real half-level crossing is 9 to 13 px outside the twin's on
     N1851728792 and 1 to 5 px inside it on N1869314818.
   - WAC frames: limb positions agree within 1 px, but the twin's disc is dimmer. W1859475470:
     median 0.42 real against 0.31 twin, and 1.8 times at one row 300 px inside. W1609825866:
     0.51 to 0.61 against 0.39 to 0.49 at 50 px inside.
   - All real discs show cloud structure the twin lacks: the hexagon and storms on W1859475470,
     and banding on W1542902326, W1609825866, N1632165444, and N1869314818.
   - Navigation: a body-limb technique would place the limb up to about 13 px differently on
     the NAC frames.
   - Cause: unexplained.

5. **Brightness pattern across radius and longitude.**
   - Unlit or high-phase frames have the wrong radial contrast. On N1541398634 (unlit B, phase
     154), real/twin runs from 3.43 (inner B, 96,000 km) to 0.19 (107,000 km). On N1549740663
     the twin's A ring is flat at about 0.0050 from 122,000 to 127,500 km, while the real frame
     runs 0.0079 at 122,000 km, 0.0035 to 0.0044 at 122,250 to 123,750 km, and 0.0058 to 0.0063
     beyond 124,750 km. Its A inner edge step has the opposite sign (`analysis/`, step contrast
     -0.62).
   - On N1625994407 (unlit B, phase 22) the twin's range is wider: its 0.5 to 99.5 percentile
     ratio is 3.6 against the real frame's 2.1 (`fields/`).
   - A longitudinal gradient is missing: N1627212193 brightens 2.9 times from the top to the
     bottom row block (0.0021 to 0.0060) across 24.6 degrees of longitude; the twin brightens
     1.17 times. The analysis row pattern is 1.04e-3 real against 4e-5 twin.
   - The opposition surge is missing: W1532377282 has a bright spot at the zero-phase pixel
     (row 445, col 490). Real/twin is 1.12 at phase below 0.5 degrees and 0.94 at 1.5 to 2
     degrees.
   - Additive diffuse light: W1542902326's real frame lies about 0.004 I/F above the twin over
     rings and night side (block-median difference, median 4.24e-3), and real/twin ring ratios
     run 1.28 to 3.20. The night side 300 px inside the limb reads 0.003 to 0.019 real against
     0.000 twin on W1609825866 and W1542902326. The sky just beyond the A ring reads 0.0016 real
     against 0.0000 twin on N1739514287, and 0.0076 against 0.0003 on W1532377282. The twin
     leaves out those radii (`fields/`), so whether this light is ring material or scattered
     light is not established.
   - Checked: no stray-light or ghost mode is on in the twin scenes; NAC CALIB's instrument
     defaults turn on hot pixels only (`coiss.yaml`).

6. **Noise texture.**
   - The twin's low-signal areas show vertical column stripes; the real frames show horizontal
     banding instead (in the shadow of N1541398634 and N1856356869, and in the Huygens gap of
     N1627300636). Analysis column pattern, twin against real: 2.69e-4 against 3.2e-5 on
     N1872471216, and 2.71e-4 against 8e-5 on N1871916939.
   - On N1871916939 (0.05 s, at the noise) the C ring's structure is visible in the real frame
     and lost under the twin's column noise.
   - Checked: the twin's column pattern is the modeled CALIB residual
     (`calibration_column_residual_e`), and NAC CALIB's instrument defaults set `banding` to null
     (`coiss.yaml`). Why the real frames band by row is unchecked.
   - The twin also shows more visible bright specks (cosmic-ray and hot-pixel marks) on
     N1872471216 and N1625994407. My outlier count could not be trusted on quantized real data,
     so this is by eye only.

7. **Not a twin difference: four offsets look wrong.** N1592966471 (FFT across 146.59 px),
   N1596589069 (135.31 px; my column cross-correlation gives -135, cc 0.91), N1627212193
   (profile 69.04 px, FFT along -119.86 px), and N1625994407 (profile 39.43 px, FFT across 54.24
   px) (`analysis/`). On these, the twin's whole pattern is displaced and the other comparisons
   are confounded.

8. **Explained by `fields/`: the D ring is undrawn.** On N1871916939 the upper half of the
   frame (72,850 to 74,000 km) shows ringlets in the real frame, median 2.4e-4, against
   blank twin sky, 4.9e-5.

### The known example, checked

- **N1541398634: corrected.**
  - Both edges lie about a third of the way down: real steepest-gradient rows 319.5 to 332.5,
    twin 325.5 to 335.5 (15 of 16 column bands; in the 16th, at column 976, the real edge is
    lost in bright ring streaks).
  - Both are curved the same way: about 10 px lower at the left edge than at the center (real
    332.5 at column 16 against 322.5 at column 464; twin 335.5 against 325.5).
  - The twin is lower, but only by a median 4.0 px, and it sits on the oops edge.
  - The real edge looks straight at sheet scale because it is soft: 10 to 90% width 6 to
    24 px against 2 to 3 px.
- **N1881369638: confirmed.** The Bond ringlet is 1.7 to 2.4 times brighter in the real frame
  (see item 1).

## Per frame

### N1541398634 (unlit B, phase 154, Saturn's shadow)
- Shadow edge: see the known example. The real penumbra shows faint ring streaks; the twin's
  shadow is uniform with column stripes, and the real's has horizontal banding.
- Radial contrast: much stronger in the real frame (item 5). Brightest real pixels:
  99.5 percentile 0.00844 against 0.00221 (`fields/`). The real/twin peak of 2.93 at 117,000 km
  falls on the CD, drawn at the 0.1619 stand-in (`fields/`: 242 clean pixels, 500 needed).
  The B-ring contrast is unexplained.
- Navigation: shadow boundary 4 px off (item 3); B-ring brightness pattern too flat.

### N1549740663 (unlit B/CD/A, phase 110, Saturn's shadow)
- Shadow edge: 5 to 14 px further into the lit rings in the real frame, and soft (item 3).
- A ring: flat in the twin and structured in the real frame; A inner edge step reversed
  (item 5).
- B outer 116,500 to 116,750 km: twin 1.5 to 1.9 times too bright. 117,250 km: real 1.57
  times brighter.
- Huygens and Laplace gaps: darker in the twin (item 1). Unexplained.

### N1592966471 (lit B outer, Saturn's disc in view, offset suspect)
- Offset: about 146 px across (item 7). The twin's limb, which occults the rings, lies about
  half a frame right of the real frame's.
- Limb and disc: the real limb is soft; the twin's is sharp. The disc reads 1.83e-2 real
  against 5.7e-5 twin (median): the real disc brightens toward the right, the twin's is black.
- Huygens gap reads 0.89 against 0.01 (`analysis/`), confounded by the offset.
- Unexplained beyond the offset.

### N1596589069 (lit C ring, offset suspect)
- Offset: the whole pattern is displaced by about 135 columns (item 7). Aligned on that shift,
  the structure matches well (cc 0.91).
- Narrow ringlet next to the dark gap: peak 0.0187 real against 0.0160 twin.
- The navigated offset, not the twin, dominates.

### N1610497512 (unlit C, phase 84)
- Titan ringlet: 6.6 times brighter in the real frame (item 1), the most conspicuous
  difference in the frame. A second ringlet at 77,530 km has prominence 0.00144 real against
  0.00063 twin.
- Colombo gap: 0.19 against 0.06.
- Rest of the C ring: matches closely (block ratio 0.91 to 1.03).
- Navigation: RingEdge on the real frame has a bright ringlet edge the twin barely shows.
  Unexplained.

### N1625994407 (unlit B inner, phase 22, offset suspect)
- Offset: about 39 to 54 px (item 7).
- Contrast: the twin's dark bands are black and its contrast wider (3.6 against 2.1, item 5).
- Texture: the real frame shows streaky clumpy texture in the upper half; the twin is smooth.
- Unexplained.

### N1627212193 (lit B inner, phase 162, offset suspect)
- Offset: about 69 to 120 px (item 7).
- Gradient: real 2.9 times top to bottom against the twin's 1.17 (item 5).
- Fine structure: pixel scatter about the radial profile 1.1e-3 real against 1.2e-4 twin
  (`analysis/`). The real frame has faint row banding.
- Unexplained.

### N1627300636 (lit B outer edge, 1.6 km/px)
- Narrow ringlets: 32 against 1 (item 2). The brightest real ringlets, at 116,650 and
  116,672 km (0.0039 and 0.0045), are a single soft 0.0020 peak in the twin.
- B outer edge: bright, grainy outermost 20 km in the real frame (item 1). The edge position
  agrees within 1 px (my measure; `analysis/` gives +0.61 px).
- Huygens ringlet: position agrees within 5 px. My first impression of a larger shift was
  wrong.
- Gap: the real gap shows horizontal banding. Unexplained.

### N1632165444 (lit A ring in front of Saturn's disc)
- Disc fills the frame and shows through the Encke gap, the Keeler gap, and past the A ring
  edge, in both.
- Rings: the twin's are 2 to 25% dimmer (radial ratios 1.02 to 1.25). The ring is drawn at
  its packaged albedo because no region could be measured (`fields/`: A has 0 clean pixels),
  which explains this.
- Disc: 0.559 real against 0.583 twin; the real disc beyond the A ring is mottled, the twin's
  uniform. The Keeler-gap line is brighter in the real frame.
- Navigation: small.

### N1719734859 (lit B outer/CD/A, 5.5 to 30 km/px)
- The best match of the set (block ratio 0.96 to 1.06).
- B ring: the twin draws stronger bright/dark ringlet banding (p90/p10 1.24 to 1.26 against
  1.10 to 1.11 at 114,800 to 116,900 km). It also draws a dimmer annulus just inside the B
  outer edge: 117,100 to 117,400 km, real 1.11 to 1.23 times brighter.
- Huygens gap: 0.023 real against 0.001 to 0.002 twin, and black in the twin.
- Edges: within 0.25 px except A inner (+1.65 px, `analysis/`). Unexplained.

### N1739514287 (lit A outer, Encke and Keeler gaps)
- Wave crests: many sharp in the real frame, few and faint in the twin (40 against 7).
- Outer A strip and Encke gap: the strip beyond the Keeler gap is 1.10 times brighter in the
  real frame (136,530 to 136,760 km). The Encke gap holds ringlets in the real frame (0.0027
  against 0.0001).
- Sky beyond 136,800 km: 0.0016 against 0.0000. That radius is left out (`fields/`).
- Ring-edge positions agree within 0.3 px except A outer (+1.21 px, `analysis/`).

### N1746984559 (lit A, Encke and Keeler gaps, 2.8 km/px)
- Wave trains: sharp in the real frame, blurred in the twin (75 against 23 peaks); the main
  wave train is markedly fainter in the twin.
- Encke gap: real 0.0018 against 0.0001.
- Ring level: within 4% outside the gap, except the outermost bin (0.93).
- Edges: within 0.1 px. Unexplained.

### N1836299269 (unlit A, phase 145)
- Narrow bright lines: many in the real frame, nearly none in the twin (32 against 3). The
  strong banded feature near 134,264 to 134,328 km is a soft gray band in the twin.
- Encke gap: holds two or three ringlets in the real frame (0.0010 against 0.0001).
- Inner A below the gap (133,200 to 133,400 km): twin 1.33 times too bright.
- Edges: within 0.07 px. Unexplained.

### N1851728792 (lit C/B, Saturn's disc)
- Limb: soft in the real frame (24 to 34 px), sharp in the twin. The real half-level crossing
  lies 9 to 13 px outside the twin's.
- Disc: the twin carries a bright limb band (0.57 to 0.62 against 0.46 to 0.49) and darkens
  toward the upper left; the real disc is flat (std 0.029 against 0.081).
- Rings: real 1.34 times brighter, with a glow under the limb; the twin's ring streaks have
  more contrast.
- The radii outside the main rings are left out (`fields/`). Limb and disc unexplained.

### N1856356869 (lit C, Saturn's shadow covers most of the frame)
- Shadow edge: 12 to 14 px further into the lit rings in the real frame, and soft (item 3).
- Shadow interior: 1.9e-4 real against 4.2e-5 twin, in/out 0.098 against 0.017 (`analysis/`).
  The real interior shows strong periodic horizontal banding, about 40 rows apart; the twin's
  shows column stripes.
- Colombo gap: 0.33 against 0.10.
- Lit-ring structure: matches by eye. Unexplained.

### N1862625849 (lit B inner, 1.9 km/px)
- Same broad pattern, but the twin is a blurred version: sharp dark lines and plateau edges
  in the real frame are rounded (41 against 19 peaks).
- Large-scale level: matches (block ratio 0.96 to 1.02).
- Analysis column pattern: 2.9e-3 real against 1.2e-4 twin.
- Profile shift: 1.32 px (`analysis/`). Unexplained.

### N1868840107 (lit A, Encke gap outer edge, 0.5 km/px)
- Wave train: resolved and regular in the real frame, broad bands in the twin (79 against 5).
- Encke gap: the kinked ringlet near 133,588 km (p90 0.032) is absent in the twin.
- The real frame also shows a faint chevron texture.
- Gap edge: agrees within 0.06 px. Unexplained.

### N1869314818 (lit CD/A, Saturn's disc)
- Limb: soft in the real frame (29 to 37 px), sharp in the twin. Half-level crossings agree
  within 1 to 5 px.
- Disc: the twin's limb band is 1.4 times too bright; the real disc shows cloud streaks.
- Laplace gap: 0.88 against 0.10, and its inner edge -1.48 px (`analysis/`).
- B is drawn at a stand-in (`fields/`). Unexplained.

### N1870084830 (unlit A, Encke gap outer edge, 0.5 km/px)
- Wave trains: sharp in the real frame, absent in the twin (61 against 4). Profile relative
  standard deviation 0.069 against 0.021.
- Encke gap: holds a faint curved ringlet in the real frame (0.0015 at 133,586 km against a
  twin gap at 0.00005).
- Edge: within 0.27 px. Unexplained.

### N1871340211 (unlit A, Encke gap)
- Encke gap: holds a ringlet (about 133,480 km) and texture in the real frame and is black in
  the twin. The gap level is 0.0007 to 0.0019 real against at most 0.0001 twin.
- Banded feature at 134,260 to 134,360 km: strong in the real frame, near flat in the twin.
- Ring level outside the gap: real/twin 0.95 to 1.10 per radial bin. Edges: within 0.12 px.
  Unexplained.

### N1871916939 (unlit C inner and D region, 0.05 s, phase 171)
- Upper half: the real frame's D-ring ringlets are absent in the twin. The twin leaves out
  66,900 to 74,000 km (`fields/`), which explains it.
- Lower half (C ring): structure visible in the real frame, buried under the twin's column
  noise (item 6). The real frame shows one bright and one dark detector column.
- FFT across: 76 px (`analysis/`), unreliable at this signal.

### N1872471216 (unlit CD, phase 152)
- Missing feature: the narrow feature in the Laplace gap at about 119,923 km (item 1).
- Texture and noise: the real frame shows fine radial texture in the inner CD band; the twin
  shows column stripes (column pattern 8.4 times the real frame's) and many bright specks.
- B outer (table) edge: +12.75 px on one slice (`analysis/`).
- Other edges: -1.86 to +1.33 px. Unexplained.

### N1881369638 (lit C, Bond gap)
- Bond ringlet: 1.7 to 2.4 times brighter and two-stranded in the real frame (item 1).
- Bond gap: 0.0010 to 0.0019 real against 0.0005 to 0.0009 twin in the 88,688 to 88,696 km
  bins; inner edge -1.70 px (`analysis/`).
- Rest of the C ring: real 1.09 to 1.15 times brighter. Unexplained.

### W1532377282 (lit A, phase 0 to 3, WAC)
- Opposition spot: at the zero-phase pixel, absent in the twin (item 5).
- Outer A beyond the Keeler gap (136,530 to 136,770 km): the twin is 1.7 times too bright
  (0.60 against 0.35) and shows as a white band where the real frame is gray.
- Sky beyond 136,770 km: 0.0076 against 0.0003, left out (`fields/`).
- Edges: within 0.25 px.
- Navigation: the bright outer-A band is a strong false contrast in the twin.

### W1542902326 (unlit rings, Saturn crescent, WAC, phase 138)
- Diffuse light: the real frame lies about 0.004 I/F above the twin over rings and night side
  (item 5).
- Crescent: real 1.04 to 1.15 times brighter 50 px inside the limb, with cloud bands. Limb
  position agrees within 1 px where the crescent is lit.
- Ring levels: real 1.28 to 3.20 times the twin's despite measured factors.
- The outer radii are left out (`fields/`); the diffuse light is unexplained.

### W1609825866 (lit rings, Saturn crescent, WAC, phase 150)
- Disc: the real crescent is brighter near the limb (1.12 to 1.31 times at 50 px inside) and
  shows cloud bands. The twin's twilight gray reaches further up the disc; the real night side
  is 0.005 to 0.019 against 0.000.
- Limb: within 1 px.
- B, A inner, and B outer edges: -1.35 to -2.25 px (`analysis/`). Unexplained.

### W1859475470 (lit rings, Saturn north polar region, WAC)
- Disc: the real disc shows the hexagon, the polar vortex, and storms; the twin's is smooth
  and darker (median 0.42 against 0.31, up to 1.8 times at one row 300 px inside).
- Limb: within 1 px.
- Rings: match (median ratio 1.00). Region factors are stand-ins except B (`fields/`).
- B outer edge: -2.28 px (`analysis/`). Disc unexplained.
