// Vortrag für Kantonsschüler:innen (die meisten kennen noch keine Ableitungen): Wellengleichung und Chladni-Figuren.
// Kompilieren (im Ordner presentation/):  typst compile slides.typ
// Live-Vorschau:                          typst watch slides.typ
// Die Abbildungen in figures/ erzeugt figures/make_figures.py. Die Fotos in images/ stammen von Wikimedia Commons
// (Quellen in der Bildunterschrift und auf der Folie «Bildnachweise») oder aus der TecDay-Präsentation 2025.

#import "@preview/touying:0.6.1": *
#import themes.metropolis: *
#import "@preview/tiaoma:0.3.0": qrcode
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

// Farben der Universität Basel
#let dark = rgb("#2D373C")
#let mint = rgb("#A5D7D2")
#let red = rgb("#D20537")
#let blue = rgb("#1F6F8B")

#show: metropolis-theme.with(
  aspect-ratio: "16-9",
  footer: self => self.info.institution,
  config-info(
    title: [Wellen machen Unsichtbares sichtbar],
    subtitle: [Numerische Analysis der Wellengleichung],
    author: [Martin Ramm, Mauro Morini],
    date: none,
    institution: [Departement Mathematik und Informatik, Universität Basel],
  ),
  // Fett nicht einfärben: Rot und Blau sind für den Farbcode (Zeit/Ort) reserviert
  config-methods(alert: (self: none, it) => it),
  config-colors(
    primary: red,
    primary-light: mint,
    secondary: dark,
    neutral-lightest: rgb("#ffffff"),
    neutral-dark: dark,
    neutral-darkest: dark,
  ),
)

#set text(font: "Inter", size: 16pt, lang: "de", region: "ch")
#show raw: set text(size: 12pt)
#show math.equation: set text(font: "New Computer Modern Math")
#set list(marker: text(dark)[▸])

// Farbcode für den ganzen Vortrag (auch in den Abbildungen und Animationen):
// alles, was mit der ZEIT zu tun hat (Geschwindigkeit, Beschleunigung, ∂/∂t), ist rot,
// alles, was mit dem ORT zu tun hat (Steigung, Krümmung, ∂/∂x), ist blau.
#let zeit(body) = text(fill: red, body)
#let ort(body) = text(fill: blue, body)

// Kleine Helfer
#let caption(body) = text(size: 11pt, fill: dark.lighten(25%), body)
// source: Bildquelle (Autor, Lizenz), steht klein unter der Bildunterschrift
#let photo(path, label, source: none, ..args) = figure(
  image(path, ..args),
  caption: caption(label) + if source != none { linebreak() + text(size: 8pt, fill: dark.lighten(40%), source) },
  supplement: none, numbering: none, gap: 0.4em,
)
#let boxed(body, fill: mint.lighten(60%)) = box(fill: fill, inset: 0.7em, radius: 6pt, body)
// Knopf, der eine Animation aus animations/ im Browser öffnet
#let animation(path, label) = link(path, box(fill: dark, inset: (x: 0.6em, y: 0.35em), radius: 4pt, text(fill: white, size: 13pt)[▶ #label]))
// Website mit Simulationen und Folien. Die kurze Adresse (z.B. von tinyurl.com) zeigt auf `website`;
// solange es keine gibt, wird `website` selbst angezeigt.
#let website = "https://mauromorini.github.io/chladni-plate-simulation/"
#let short-url = "tinyurl.com/tecday26"
#let step(body) = box(fill: mint.lighten(50%), stroke: dark + 1pt, inset: 0.6em, radius: 6pt, width: 100%, align(center, body))

#title-slide()

== Übersicht

#slide(composer: (1.2fr, 1fr))[
  #set text(size: 19pt)
  + *Wellen* -- wo sie vorkommen und wie man sie mit Mathematik beschreibt
  + *Computersimulation* -- wie ein Computer die Wellengleichung löst
  + *Chladni-Figuren* -- warum Sand auf einer schwingenden Platte Muster bildet

  #v(1em)
  Danach: *Ihr experimentiert selbst!*
][
  #photo("images/chladni_setup.png", [Chladni-Platte mit Lautsprecher und Frequenzgenerator], source: [Foto: TecDay 2025])
]

= Wellen

== Was ist eine Welle?

#slide(composer: (1fr, 1fr))[
  #photo("images/surfer.jpg", [Surfer in einer brechenden Welle], source: [Foto: Steve Hillebrand, U.S. Fish and Wildlife Service, gemeinfrei], height: 4.4cm)
  #v(0.2em)
  #image("figures/pulse_travelling.svg", height: 4.2cm)
][
  #boxed[Eine *Welle* ist eine Störung, die sich ausbreitet. Sie transportiert Energie und Information -- aber kein Material.]

  #v(0.5em)
  Beispiel *La-Ola-Welle* im Stadion:
  - Jede Person steht nur kurz auf und setzt sich wieder.
  - Trotzdem läuft die Welle einmal ums ganze Stadion.

  #v(0.5em)
  Genauso bei Wasser, Schall oder einer Gitarrensaite: Die Teilchen schwingen nur hin und her, die *Form* wandert weiter.
]

== Wellen sind überall

#grid(
  columns: (1fr, 1fr, 1fr),
  gutter: 1em,
  photo("images/bat.jpg", [Fledermäuse orten Beute mit Ultraschall-Echos], source: [Foto: Dietmar Nill, CC BY 2.5], height: 5cm),
  photo("images/ultrasound.jpg", [Ultraschallbild in der Medizin], source: [Foto: Goleisureintl, CC BY 4.0], height: 5cm),
  photo("images/seismic_vessel.jpg", [Seismik-Schiff: Schallwellen zeigen, was unter dem Meeresboden liegt], source: [Foto: flickr-Nutzer 28179929\@N08, CC BY-SA 2.0], height: 5cm),
)

#v(0.5em)
#align(center)[
  *Schall* (Musik, Sprache) #h(0.6em) · #h(0.6em) *Licht*, Funk, WLAN, Röntgen #h(0.6em) · #h(0.6em) *Erdbeben* #h(0.6em) · #h(0.6em) *Wasserwellen* #h(0.6em) · #h(0.6em) *Saiten und Platten*
]

#speaker-note[Gemeinsamer Trick: Eine Welle trifft auf ein Hindernis und wird reflektiert. Aus dem Echo kann man auf das Unsichtbare schliessen.]

== Unser Ziel: diese Gleichung lesen können

#align(center)[
  #v(0.5em)
  #box(fill: mint.lighten(50%), inset: 0.8em, radius: 8pt)[
    #text(size: 28pt)[$ (partial^2 u) / (partial t^2) = c^2 (partial^2 u) / (partial x^2) $]
  ]
  #v(0.8em)
  Die *Wellengleichung* beschreibt Schall, Licht, Erdbeben, Saiten und Platten.

  #v(0.5em)
  #boxed[Ihr müsst sie nicht ausrechnen können -- nur *lesen*. \ In zehn Minuten könnt ihr das, versprochen!]
]

#speaker-note[Die Gleichung absichtlich zuerst als «fremde Schrift» zeigen. Am Ende des Kapitels kommt sie wieder, dann mit Wörtern darunter. Die meisten kennen noch keine Ableitungen: das ist eingeplant, wir bauen alles aus «Steigung einer Geraden» auf.]

== Erinnerung: Funktionen

#slide(composer: (1.3fr, 1fr))[
  #image("figures/function_graph.svg", width: 100%)
][
  Wir machen ein *Foto* einer schwingenden Saite (z.B. Gitarre).

  #v(0.3em)
  Zu jedem #ort[Ort $x$] auf der Saite gehört eine Auslenkung $u(x)$: wie weit die Saite dort nach oben ausgelenkt ist.

  #v(0.3em)
  #boxed[Das Foto ist der *Graph der Funktion* $u(x)$.]
]

== Die Steigung einer Geraden

#slide(composer: (1.2fr, 1fr))[
  #image("figures/line_slope.svg", width: 100%)
][
  Das kennt ihr schon: Man nimmt *zwei Punkte* und rechnet

  $ "Steigung" = "nach oben" / "nach rechts" $

  #v(0.3em)
  - positiv: die Gerade *steigt*
  - negativ: sie *fällt*
  - null: sie ist *flach*

  #v(0.3em)
  Bei einer Geraden ist die Steigung überall gleich.
]

#speaker-note[Diese Folie ist der Anker für den ganzen Vortrag: Die Ableitung ist «Steigung durch Hineinzoomen», und der Computer rechnet später genau so: Steigung aus zwei nahen Punkten.]

== Und bei einer Kurve? Hineinzoomen!

#grid(
  columns: (1fr, 1fr, 1fr),
  gutter: 0.5em,
  image("figures/zoom_1.svg", width: 100%),
  uncover("2-")[#image("figures/zoom_2.svg", width: 100%)],
  uncover("3-")[#image("figures/zoom_3.svg", width: 100%)],
)

#uncover("4-")[
  #align(center)[
    #boxed[Ganz nah sieht jede glatte Kurve aus wie eine Gerade. Ihre Steigung dort heisst *Ableitung* #ort[$u'(x)$].]
  ]
]

#speaker-note[Hier steckt der Grenzwert h → 0 drin, ohne dass wir ihn hinschreiben. Wer Ableitungen schon kennt: Das ist die Tangente.]

== Die Ableitung: Wie schnell ändert sich etwas?

#slide(composer: (1.2fr, 1fr))[
  #image("figures/derivative_slope.svg", width: 100%)
][
  #ort[$u'(x)$] sagt an jeder Stelle:

  #v(0.3em)
  #boxed[Wie stark ändert sich $u$, wenn ich ein kleines Stück nach rechts gehe?]

  #v(0.5em)
  - #ort[$u' > 0$]: Kurve steigt
  - #ort[$u' < 0$]: Kurve fällt
  - #ort[$u' = 0$]: oben oder unten flach
]

== Ableitung nach der Zeit: Geschwindigkeit

Ein Ball wird senkrecht nach oben geworfen. Seine Höhe $h(t)$ ist eine Funktion der #zeit[Zeit $t$]:

#align(center, image("figures/derivative_motion.svg", height: 5.4cm))

#grid(
  columns: (1fr, auto),
  align: horizon,
  [
    - Wie schnell ändert sich die Höhe? #zeit[$h'(t)$ = *Geschwindigkeit*] (der Tacho)
    - Wie schnell ändert sich die Geschwindigkeit? #zeit[$h''(t)$ = *Beschleunigung*]
  ],
  animation("animations/ball.html")[Animation: fliegender Ball],
)

#speaker-note[Die zweite Ableitung ist einfach «die Ableitung der Ableitung». Bei der Zeit kennen alle das Wort: Beschleunigung.]

== Zweimal ableiten nach dem Ort: Krümmung

#slide(composer: (1.3fr, 1fr))[
  #image("figures/curvature.svg", width: 100%)
][
  #ort[$u''$] sagt, wie sich die Steigung ändert, also wie die Kurve *gebogen* ist:

  #v(0.3em)
  - #ort[$u'' < 0$]: biegt nach unten (*Hügel*)
  - #ort[$u'' > 0$]: biegt nach oben (*Tal*)
  - #ort[$u'' = 0$]: gerade

  #v(0.3em)
  Je stärker gebogen, desto grösser ist $|u''|$.
]

#speaker-note[Gedankenexperiment: auf dem Fahrrad über einen Hügel fahren. Erst geht es bergauf (Steigung positiv), oben ist es flach, dann bergab: die Steigung nimmt ab, also u'' < 0.]

== Zwei Variablen: Ort und Zeit

Eine schwingende Saite hängt vom #ort[Ort $x$] *und* von der #zeit[Zeit $t$] ab:

#align(center)[
  #boxed[$u(x, t)$ #h(0.5em) = Auslenkung der Saite am #ort[Ort $x$] zur #zeit[Zeit $t$]]
]

#align(center, image("figures/partial_derivatives.svg", height: 5.8cm))

Links ein #ort[*Foto*] (Zeit fest, nur der Ort ändert sich), rechts #zeit[*ein Punkt im Lauf der Zeit*] (Ort fest).

== Partielle Ableitungen

#slide(composer: (0.9fr, 1.2fr))[
  #set text(size: 15pt)
  #image("figures/space_time.svg", width: 100%)
  #align(center, animation("animations/raumzeit.html")[Animation: Raum-Zeit-Bild])
][
  #set text(size: 15pt)
  Auf jeder dieser Linien ist $u$ wieder eine ganz normale Funktion *einer* Variablen. Die können wir ableiten wie eben:

  #v(0.3em)
  #table(
    columns: (auto, auto, auto),
    stroke: none,
    inset: 0.45em,
    align: horizon,
    fill: (_, row) => if row == 0 { mint } else { mint.lighten(70%) },
    [], [#zeit[*Nach der Zeit*] ($x$ fest)], [#ort[*Nach dem Ort*] ($t$ fest)],
    [1.], zeit[$(partial u) / (partial t)$ = Geschwindigkeit], ort[$(partial u) / (partial x)$ = Steigung],
    [2.], zeit[$(partial^2 u) / (partial t^2)$ = *Beschleunigung*], ort[$(partial^2 u) / (partial x^2)$ = *Krümmung*],
  )

  #v(0.3em)
  Das Zeichen $partial$ («d rund») heisst nur: *ableiten nach dieser Variablen, die andere bleibt fest.*
]

#speaker-note[In der Animation kann man x_0 und t_0 verschieben: Die Tangente im Foto (blau) hat die Steigung ∂u/∂x, die Tangente in der Zeitkurve (rot) die Steigung ∂u/∂t, also die Geschwindigkeit des Punktes.]

== Die Wellengleichung

#align(center)[
  #box(fill: mint.lighten(50%), inset: 0.8em, radius: 8pt)[
    #text(size: 24pt)[$ underbrace(#zeit[$(partial^2 u) / (partial t^2)$], #zeit(text(font: "Inter", size: 16pt)[Beschleunigung])) = c^2 dot underbrace(#ort[$(partial^2 u) / (partial x^2)$], #ort(text(font: "Inter", size: 16pt)[Krümmung])) $]
  ]
]

#pause

#grid(
  columns: (1.4fr, 1fr),
  gutter: 1em,
  image("figures/wave_equation_forces.svg", height: 4.8cm),
  align(horizon)[
    In Worten: Jedes Stück der Saite wird #zeit[beschleunigt], und zwar umso stärker, je mehr die Saite dort #ort[gebogen] ist.

    #v(0.3em)
    Hügel → nach unten, Tal → nach oben. \
    Das ist Newtons $F = m a$ für jedes kleine Stück.
  ],
)

#speaker-note[Rückblick auf die Ziel-Folie: Jetzt ist die Gleichung ein Satz. Wer jetzt noch nicht alles verstanden hat: kein Problem, die Chladni-Figuren später gehen auch ohne Formeln.]

== Was bedeutet $c$?

#slide(composer: (1fr, 1fr))[
  $c$ ist die *Ausbreitungsgeschwindigkeit* der Welle. Sie hängt vom Material ab.

  #v(0.5em)
  Dieselbe Gleichung beschreibt (in 2D oder 3D) Schall, Licht, Erdbeben, Wasserwellen ... nur $c$ ist anders.
][
  #table(
    columns: (auto, auto),
    stroke: none,
    inset: 0.5em,
    fill: (_, row) => if row == 0 { mint } else if calc.odd(row) { mint.lighten(70%) },
    [*Welle*], [*Geschwindigkeit $c$*],
    [Schall in Luft], [343 m/s],
    [Schall in Wasser], [1480 m/s],
    [Schall in Aluminium], [ca. 6400 m/s],
    [Erdbebenwellen], [3--8 km/s],
    [Licht], [300'000 km/s],
  )
]

== Eine Gleichung aus dem 18. Jahrhundert

#slide(composer: (1fr, 2fr, 1fr))[
  #photo("images/bernoulli.jpg", [Daniel Bernoulli (1700--1782), Professor in Basel], source: [Stich: J. J. Haid nach J. R. Huber, gemeinfrei], height: 7cm)
][
  #set text(size: 17pt)
  - Die Wellengleichung ist fast 300 Jahre alt (d'Alembert 1747, Bernoulli, Euler).
  - Für eine Saite kann man sie *von Hand* lösen.
  - Aber für eine Platte mit Schraube, eine Geige, ein Erdbeben oder einen Konzertsaal? *Keine Formel!*

  #v(0.5em)
  #boxed[Lösung: Wir lassen den *Computer* rechnen. Das ist *numerische Mathematik*.]
][
  #photo("images/dalembert.jpg", [Jean-Baptiste le Rond d'Alembert (1717--1783)], source: [Gemälde: M. Quentin de La Tour, Foto: D. Descouens, gemeinfrei], height: 7cm)
]

= Computersimulation

== Was ist eine Computersimulation?

// Nach dem Diagramm «Computational Mathematics» aus der TecDay-Präsentation 2025
#let card(body, fill: mint.lighten(55%)) = box(fill: fill, stroke: dark + 0.8pt, inset: 0.55em, radius: 6pt, text(size: 14pt, body))
#align(center + horizon)[
  #diagram(
    spacing: (1.6em, 1.4em),
    edge-stroke: 1.3pt + dark,
    mark-scale: 80%,
    node((0, 0), card[*Physikalische Gesetze* \ $F = m a$, Energieerhaltung], name: <physik>),
    node((0, 2), card[*Materialgesetze* \ Konstitutive Gleichungen, \ Parameter, Messungen], name: <material>),
    node((1, 1), card(fill: white)[*Mathematisches Modell* \ Wellengleichung], name: <modell>),
    node((2, 1), card(fill: white)[*Algorithmus* \ Programmierung \ C++, Python, ...], name: <algo>),
    node(
      enclose: (<modell>, <algo>),
      fill: red.lighten(85%),
      stroke: red + 1.2pt,
      shape: fletcher.shapes.ellipse,
      inset: 1.4em,
      name: <cm>,
    ),
    node((1.5, 0.05), text(fill: red, size: 17pt, weight: "bold")[Computational Mathematics]),
    node((3.2, 1), card[*Numerische Lösung* \ Simulation \ Visualisierung], name: <loesung>),
    node((2.3, 2.7), card[*Interpretation* \ Entscheidung, Vorhersage], name: <interpretation>),
    edge(<physik>, <modell>, "-|>"),
    edge(<material>, <modell>, "-|>"),
    edge(<modell>, <algo>, "-|>"),
    edge(<algo>, <loesung>, "-|>"),
    edge(<loesung>, (3.2, 2.7), <interpretation>, "-|>"),
    edge(<interpretation>, (1, 2.7), <modell>, "-|>", label: text(size: 12pt)[Modell verbessern], label-pos: 0.8, label-side: right),
  )
]

#v(1fr)
#align(center, text(size: 16pt, style: "italic")[«Make everything as simple as possible, but not simpler.» -- Albert Einstein])

#speaker-note[Computational Mathematics ist der rote Bereich: aus den Gesetzen ein Modell machen (bei uns die Wellengleichung) und ein Rechenrezept, das der Computer ausführen kann. Die nächsten drei Folien zeigen das Rechenrezept für die Wellengleichung.]

== Idee 1: Diskretisieren

Ein Computer kann nur *endlich viele* Zahlen speichern. Wir merken uns die Saite nur an Gitterpunkten mit Abstand $h$, wie eine Perlenkette:

#align(center, image("figures/discretization.svg", height: 5.4cm))

#align(center)[Statt der Funktion $u(x)$ berechnen wir die Zahlen $u_i approx u(x_i)$ #h(0.5em) mit $x_i = i dot h$.]

== Idee 2: Steigung aus zwei Punkten -- wie bei der Geraden

#slide(composer: (1.1fr, 1fr))[
  #image("figures/secants.svg", width: 100%)
][
  Erinnert ihr euch? Die #ort[Ableitung] ist die Steigung, wenn man *ganz nah* hineinzoomt.

  #v(0.3em)
  Der Computer zoomt nur *ein bisschen*: Er nimmt zwei Gitterpunkte und rechnet die Steigung der Geraden durch sie:
  $ #ort[$u'(x)$] approx (u(x + h) - u(x)) / h = "nach oben" / "nach rechts" $

  Je kleiner $h$, desto näher liegt diese Steigung am exakten Wert $0.40$.
]

== Idee 3: Krümmung = Abstand zu den Nachbarn

#slide(composer: (1.2fr, 1fr))[
  #image("figures/neighbours.svg", width: 100%)
][
  Auf dem Gitter ist die #ort[Krümmung] ganz einfach:

  $ #ort[Krümmung] quad ~ quad (u_(i-1) + u_(i+1)) / 2 - u_i $

  #v(0.2em)
  «Mittelwert der Nachbarn minus ich»: auf einem Hügel negativ, in einem Tal positiv.

  #v(0.3em)
  #boxed[Die Wellengleichung wird zur Regel: *Jede Perle wird zum Mittelwert ihrer Nachbarn hin #zeit[beschleunigt]*. Der Computer wendet sie auf jede Perle an, Zeitschritt für Zeitschritt.]
]

#speaker-note[Genauer: u_xx ≈ (u_(i-1) - 2u_i + u_(i+1)) / h² = 2/h² · (Mittelwert der Nachbarn minus u_i). Das ist genau das Verfahren, mit dem die Bilder auf der nächsten Folie gerechnet sind (leapfrog in make_figures.py).]

== Wie fein muss das Gitter sein?

Eine Saite der Länge 10, die links im Takt hin und her bewegt wird. Gitterabstand $H$:

#align(center, image("figures/refinement.svg", height: 8.6cm))

== Genauigkeit kostet Rechenzeit

#boxed[Je kleiner der Gitterabstand $H$, desto *genauer*, aber auch desto *aufwendiger* ist die Simulation.]

  #v(0.5em)
  Anzahl Gitterpunkte in einem Würfel der Kantenlänge 1:

  #table(
    columns: (auto, auto, auto, auto),
    stroke: none,
    inset: 0.45em,
    align: right,
    fill: (_, row) => if row == 0 { mint } else if calc.odd(row) { mint.lighten(70%) },
    [$H$], [*1D*], [*2D*], [*3D*],
    [0.1], [10], [100], [1'000],
    [0.01], [100], [10'000], [1'000'000],
    [0.001], [1'000], [1'000'000], [1'000'000'000],
  )

== Komplizierte Formen: Dreiecke statt Gitter

#slide(composer: (1fr, 1.6fr, 1.3fr))[
  #image("figures/fem_guitar.svg", height: 8.5cm)
][
  Echte Objekte sind keine Linien oder Quadrate.

  #v(0.3em)
  *Finite-Elemente-Methode (FEM):*
  - Objekt in viele kleine Dreiecke zerlegen
  - die Idee bleibt dieselbe: Jedes Stück wird von seinen Nachbarn gezogen

  #v(0.3em)
  Standard in der Technik: Autos, Brücken, Flugzeuge, Medizin, Computergrafik.
][
  #photo("images/fem_crankshaft.jpg", [FEM-Gitter einer Kurbelwelle], source: [Bild: MTB-Biker, CC BY-SA 4.0])
]

= Chladni-Figuren

== Ernst Florens Friedrich Chladni (1756--1827)

#slide(composer: (1fr, 1fr, 1.2fr))[
  #photo("images/chladni_portrait.jpg", [Ernst Chladni], source: [Stich: G.-L. Chrétien 1809, gemeinfrei], height: 6.5cm)
][
  #photo("images/chladni_bow.png", [Platte mit Geigenbogen angestrichen], source: [Illustration, 19. Jh., gemeinfrei], height: 6.5cm)
][
  - 1787: «Entdeckungen über die Theorie des Klanges»
  - Sand auf einer Metallplatte, Platte mit dem Geigenbogen anstreichen → Muster!
  - Napoleon: *«Dieser Mann lässt die Töne sehen.»*
  - Er setzte einen Preis aus für die mathematische Erklärung.
]

#speaker-note[Wiedereinstieg: Ab hier braucht man keine Formeln mehr. Wer bei den Ableitungen ausgestiegen ist, kann hier wieder voll mitmachen.]

== Stehende Wellen auf einer Saite

#slide(composer: (1.3fr, 1fr))[
  #image("figures/standing_waves.svg", width: 100%)
][
  Eine eingespannte Saite kann in ganz bestimmten *Formen* schwingen, die nicht weiterwandern: *stehende Wellen*.

  #v(0.3em)
  - Die Form bleibt gleich. Sie wird nur grösser, kleiner und klappt um.
  - Die #zeit[roten Punkte] bewegen sich *nie*: die *Knoten*.
  - Zählt die Bäuche: 1, 2, 3, 4, ...

  #v(0.3em)
  #animation("animations/stehende_welle.html")[Animation: stehende Welle]
  #h(0.3em)
  #animation("animations/raumzeit.html?modus=eigen")[Raum-Zeit-Bild]
]

#speaker-note[Im Raum-Zeit-Bild (Modus «stehende Welle») sieht man die Knoten als senkrechte weisse Streifen: Dort ist ∂u/∂t immer null, der Punkt bewegt sich nie. Wer will, kann das mit der Tangente (rot) prüfen.]

== Warum nur bestimmte Töne?

#slide(composer: (1fr, 1fr))[
  - Die Saite ist an *beiden Enden fest*.
  - Also passen nur *ganze* Anzahlen von Bäuchen hinein: 1, 2, 3, ... -- aber nicht 2½.
  - Mehr Bäuche → kürzere Bäuche → schnellere Schwingung → *höherer Ton*.

  #v(0.5em)
  #boxed[Jede Saite hat nur ganz bestimmte Frequenzen: Grundton $f_1$ und Obertöne $2 f_1, 3 f_1, ...$ \ Darum klingt eine Gitarre nach einem Ton und nicht nach Rauschen.]
][
  #align(center + horizon)[
    #animation("animations/stehende_welle.html")[Animation: auch Zwischenwerte ausprobieren]

    #v(0.5em)
    #caption[Mit «auch Zwischenwerte erlauben» sieht man: \ bei $n = 2.5$ ist das rechte Ende nicht mehr fest.]
  ]
]

== Resonanz

#slide(composer: (1fr, 1fr))[
  *Schaukel:* Wer im richtigen Takt anstösst, schaukelt immer höher. Im falschen Takt passiert fast nichts.

  #v(0.5em)
  *Chladni-Platte:* Der Lautsprecher schüttelt die Schraube in der Mitte mit der Frequenz $f$.
  - $f$ passt zu keiner stehenden Welle: Die Platte bewegt sich kaum.
  - $f$ passt zu einer stehenden Welle: *Resonanz!* Die Platte schwingt stark, und zwar in der Form dieser stehenden Welle.
][
  #boxed[
    Wenn ihr am Frequenzknopf dreht, «sucht» ihr die Frequenzen, bei denen eine stehende Welle auf die Platte passt.

    #v(0.3em)
    Bei jeder Resonanz erscheint ein anderes Muster.
  ]
]

== Von der Saite zur Platte

#slide(composer: (1.4fr, 1fr))[
  #image("figures/plate_3d_and_sand.png", width: 100%)
][
  - Saite: Knoten sind *Punkte*.
  - Platte: Knoten sind *Linien*, die *Knotenlinien*.

  #v(0.5em)
  Der Sand wird von den bewegten Stellen weggeschleudert und bleibt dort liegen, wo sich die Platte *nicht* bewegt.

  #v(0.5em)
  #boxed[Chladni-Figur = Knotenlinien einer stehenden Welle]
]

== Simulierte Chladni-Figuren

#align(center)[#image("figures/chladni_gallery.png", height: 8.4cm)]

#align(center)[Höhere Frequenz → mehr Knotenlinien → feineres Muster]

== Experiment und Simulation

#slide(composer: (1fr, 1fr))[
  #photo("images/sand_pattern_photo.png", [Experiment], source: [Foto: TecDay 2025], height: 7cm)
][
  #photo("figures/chladni_single.png", [Simulation: stehende Welle bei 925 Hz], height: 7cm)
]

== Alles zum Nachschauen

#let shown-url = if short-url == none { website } else { short-url }
#slide(composer: (1fr, 1.6fr))[
  #align(center + horizon, qrcode(website, width: 7cm))
][
  #set align(horizon)
  Die Simulationen und diese Folien findet ihr hier:

  #v(0.4em)
  #boxed(text(size: if short-url == none { 17pt } else { 26pt }, weight: "bold", link(website, shown-url.trim("https://", at: start))))

  #v(0.6em)
  - alle Animationen aus dem Vortrag zum Ausprobieren
  - die Folien als PDF
  - bald: ein Chladni-Spiel

  #v(0.4em)
  #caption[QR-Code mit dem Handy scannen oder die Adresse im Browser eintippen.]
]

== Jetzt seid ihr dran!

#slide(composer: (1.2fr, 1fr))[
  + Dreht die Frequenz *langsam* hoch. Wann entsteht ein Muster?
  + Notiert die *Frequenz* und skizziert das *Muster*.
  + Vergleicht mit der *Simulation*: Stimmen die Frequenzen? Wenn nicht, woran könnte es liegen?
  + *Knobelfrage:* Manche simulierten Muster tauchen im Experiment nie auf. Warum?

  #v(0.5em)
  #text(size: 16pt)[Tipp: Lautstärke nicht zu hoch, sonst springt der Sand nur noch herum.]
][
  #photo("images/setup_diagram.png", [Versuchsaufbau], source: [Grafik: TecDay 2025])
  #speaker-note[Auflösung der Knobelfrage: Der Lautsprecher drückt nur in der Mitte. Stehende Wellen, bei denen sich die Mitte nicht bewegt (z.B. eine Knotenlinie durch die Mitte), werden dort nicht angeschoben, bekommen keine Energie und erscheinen deshalb nicht.]
]

== Bildnachweise

#set text(size: 11pt)
#let commons(file) = link("https://commons.wikimedia.org/wiki/File:" + file, [Wikimedia Commons])
#table(
  columns: (auto, auto, auto, auto),
  stroke: none,
  inset: 0.32em,
  fill: (_, row) => if row == 0 { mint } else if calc.odd(row) { mint.lighten(70%) },
  [*Bild*], [*Urheber*], [*Lizenz*], [*Quelle*],
  [Surfer], [Steve Hillebrand, U.S. Fish and Wildlife Service], [gemeinfrei], commons("Surfer_crouches_low_in_the_barrel_of_a_wave.jpg"),
  [Fledermaus (_Myotis bechsteinii_)], [Dietmar Nill], [CC BY 2.5], commons("Myotis_bechsteinii-flying.jpg"),
  [Ultraschallbild], [Goleisureintl], [CC BY 4.0], commons("Obstetric_ultrasound_scan_monitor_showing_20-week_human_fetus_profile_in_Navi_Mumbai_2015.jpg"),
  [Seismik-Schiff «Ramform Challenger»], [flickr-Nutzer 28179929\@N08], [CC BY-SA 2.0], commons("Valletta_Harbour_from_Senglea_with_the_Petroleum_Geo-Services_owned_seismic_vessel_Ramform_Challenger.jpg"),
  [Daniel Bernoulli], [Stich von J. J. Haid nach J. R. Huber], [gemeinfrei], commons("Daniel_Bernoulli_001.jpg"),
  [Jean le Rond d'Alembert], [Gemälde von M. Quentin de La Tour, Foto: Didier Descouens], [gemeinfrei], commons("Maurice_Quentin_de_La_Tour_-_Portrait_de_Jean_Le_Rond_d'Alembert.jpg"),
  [FEM-Gitter einer Kurbelwelle], [MTB-Biker], [CC BY-SA 4.0], commons("FEM-Modell_einer_Kurbellwelle.jpg"),
  [Ernst Chladni], [Stich von Gilles-Louis Chrétien, 1809], [gemeinfrei], commons("Chladni_portrait_by_Chretien_1809.jpg"),
  [Platte mit Geigenbogen], [unbekannt (19. Jh.)], [gemeinfrei], commons("Bowing_chladni_plate.png"),
  [Chladni-Platte, Sandmuster, Versuchsaufbau], [TecDay 2025, Universität Basel], [--], [eigene Aufnahmen],
)

#v(0.3em)
#text(size: 11pt)[Alle Diagramme und Simulationen: eigene Abbildungen (`figures/make_figures.py`).]

#focus-slide[
  Vielen Dank! \
  #text(size: 0.7em)[Fragen?]
]
