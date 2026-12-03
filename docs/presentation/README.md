<!--
┌──────────┐
│ ai-draft │
└──────────┘
-->
# Presentation

Talk for Kantonsschule students (German, ~30 min): waves and the wave equation, computer simulation, and
Chladni figures, followed by the hands-on experiment with the speakers. Based on the talk in Mauro Morini's
repo [MauroMorini/chladni-plate-simulation](https://github.com/MauroMorini/chladni-plate-simulation)
(`presentation/`, commit 739b351), reworked for students who mostly do not know derivatives yet.

Online: slides https://inversecrime.github.io/chladni/presentation/slides.pdf, animations for the classroom
https://inversecrime.github.io/chladni/presentation/ (open them there in the browser; the PDF only links to them).

```
slides.typ               the slides (Typst + Touying; packages are downloaded on first compile, font: Inter)
arbeitsblatt.typ         worksheet for the group work after the talk (typst compile arbeitsblatt.typ)
figures/make_figures.py  creates the plots in figures/
animations/              small HTML animations (open in a browser, no internet needed), linked from the slides
images/                  photos: Wikimedia Commons (credits on each slide and on the slide "Bildnachweise")
                         and photos from the TecDay 2025 talk
```

## Concept

- The goal is to *read* the wave equation, not to compute with it. Derivatives are built up from what the
  students know: function = graph, slope of a line, derivative = slope of the tangent (smooth curves; the
  optional animation `zoom.html` shows why, and that corners and the Weierstrass function never become straight),
  speed and acceleration, curvature, then partial derivatives and the wave equation with each term labelled.
- Colour code for the whole talk (slides, figures, animations): **time** (speed, acceleration, ∂/∂t) is red,
  **space** (slope, curvature, ∂/∂x) is blue.
- The numerics part recalls the slope slide (difference quotient = slope from two points) and curvature
  (average of the neighbours minus the point itself).
- The "Computational Mathematics" diagram is redrawn from slide 11 of the TecDay 2025 talk.
- Little text on the slides: the explanations are in the speaker notes.
- No eigenfunctions: only standing waves. The Chladni part works without the formulas (re-entry point).

## Build

```bash
typst compile slides.typ      # -> slides.pdf
typst watch slides.typ        # live preview while editing
python figures/make_figures.py   # 1D figures (numpy + matplotlib)
```

The Chladni figures (`chladni_gallery.png`, `chladni_single.png`, `plate_3d_and_sand.png`) come from the
deal.II simulation in Mauro's repo; see the docstring of `make_figures.py` (option `--chladni`).

Speaker notes are in the `#speaker-note[...]` blocks of `slides.typ`.

## Animations

The "▶ Animation" buttons on the slides link to the files in `animations/`. In the browser version of the PDF
(GitHub Pages) they open directly; in a local PDF viewer it depends on the viewer.

| File | Slide | Controls |
|------|-------|----------|
| `ball.html` | Ableitung nach der Zeit | Space: pause, R: restart, T: tangent, ←/→: step |
| `raumzeit.html` | Partielle Ableitungen, Stehende Wellen (`?modus=eigen`) | click into the map: choose x₀, Space: pause |
| `stehende_welle.html` | Stehende Wellen, Warum nur bestimmte Töne? | ↑/↓: n, checkbox: non-integer n |
| `welle.html` | Was ist eine Welle? | Space: pause, select: pulse or sine |
| `perlen.html` | Idee 3 (Perlenkette) | drag with the mouse to pluck, buttons for initial shapes |
| `zoom.html` | optional (derivative) | Space: pause, R: restart, select: smooth / corner / Weierstrass |

`index.html` is the overview page with all animations.
