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

// Animationen: Knöpfe immer an derselben Stelle (unten rechts über der Fusszeile), siehe animation()
#let anim-base = "https://inversecrime.github.io/chladni/presentation/animations/"
#let anim-button(file, label) = link(anim-base + file, box(fill: rgb("#2D373C"), inset: (x: 0.6em, y: 0.35em), radius: 4pt, text(fill: white, size: 13pt)[▶ Animation]))
#let anim-foreground = context {
  let anims = query(<anim>).filter(m => m.location().page() == here().page())
  if anims.len() > 0 {
    place(bottom + right, dx: -1.2em, dy: -2.4em, stack(dir: ttb, spacing: 0.3em, ..anims.map(m => anim-button(m.value.file, m.value.label))))
  }
}

#show: metropolis-theme.with(
  config-page(foreground: anim-foreground),
  aspect-ratio: "16-9",
  // Logos der Universität und der Phil.-Nat. Fakultät (offizielle SVGs von unibas.ch / philnat.unibas.ch), weiss im dunklen Kopf jeder Folie
  header-right: self => box(height: 1em, stack(dir: ltr, spacing: 0.7em,
    image("images/logo_philnat_white.svg", height: 1.15em),
    align(horizon, text(size: 7pt, fill: white, weight: "medium", top-edge: "cap-height")[Departement Mathematik und Informatik \ Universität Basel]),
    h(0.6em),
    image("images/logo_unibas_white.svg", height: 1.15em))),
  // Fusszeile: die Bildquellen der Folie (siehe credit), sonst das Departement
  footer: self => context {
    let sources = query(<credit>).filter(m => m.location().page() == here().page())
    if sources.len() > 0 { [Bildquellen: #sources.map(m => m.value).dedup().join("; ")] }
  },
  config-info(
    title: [Wellen machen Unsichtbares sichtbar],
    subtitle: [Numerische Analysis der Wellengleichung],
    author: [Martin Ramm, Mauro Morini],
    date: none,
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
#set text(size: 20pt)

// Farbcode für den ganzen Vortrag (auch in den Abbildungen und Animationen):
// alles, was mit der ZEIT zu tun hat (Geschwindigkeit, Beschleunigung, ∂/∂t), ist rot,
// alles, was mit dem ORT zu tun hat (Steigung, Krümmung, ∂/∂x), ist blau.
#let zeit(body) = text(fill: red, body)
#let ort(body) = text(fill: blue, body)

// Kleine Helfer
#let caption(body) = text(size: 11pt, fill: dark.lighten(25%), body)
// source: Bildquelle (Autor, Lizenz). Sie erscheint unten auf der Folie (in der Fusszeile, siehe credit).
#let credit(body) = [#metadata(body) <credit>]
#let photo(path, label, source: none, ..args) = {
  figure(image(path, ..args), caption: caption(label), supplement: none, numbering: none, gap: 0.4em)
  if source != none { credit(source) }
}
#let boxed(body, fill: mint.lighten(60%)) = box(fill: fill, inset: 0.7em, radius: 6pt, body)
// Die Animationen laufen im Browser auf der Website (im Unterricht dort öffnen, nicht im PDF):
// https://inversecrime.github.io/chladni/presentation/ . animation() merkt sich nur die Datei; der Knopf
// erscheint unten rechts auf der Folie (anim-foreground oben).
#let animation(file, label) = [#metadata((file: file, label: label)) <anim>]
// Website mit Simulationen und Folien. Die kurze Adresse (z.B. von tinyurl.com) zeigt auf `website`;
// solange es keine gibt, wird `website` selbst angezeigt.
#let website = "https://mauromorini.github.io/chladni-plate-simulation/"
#let short-url = "tinyurl.com/tecday26"
#let step(body) = box(fill: mint.lighten(50%), stroke: dark + 1pt, inset: 0.6em, radius: 6pt, width: 100%, align(center, body))

// Titelfolie: Logos dunkel unter den Namen
#title-slide(extra: {
  v(1.2em)
  stack(dir: ltr, spacing: 0.5em,
    image("images/logo_philnat.svg", height: 3em),
    align(horizon, text(size: 11pt, weight: "medium")[Departement Mathematik und Informatik \ Universität Basel]),
    h(2em),
    image("images/logo_unibas.svg", height: 3em))
})

== Übersicht

#slide(composer: (1fr, 1fr))[
  + *Wellen*
  + *Computersimulation*
  + *Chladni-Figuren*

  #v(1em)
  Danach: *Ihr experimentiert selbst!*
][
  #photo("images/chladni_setup.png", [Chladni-Platte mit Lautsprecher und Frequenzgenerator], source: [Foto: TecDay 2025])
]

= Wellen

== Was ist eine Welle?

#slide(composer: (1.2fr, 1fr))[
  #photo("images/surfer.jpg", [Teahupoʻo, Tahiti], source: [Foto: The Last Minute, CC BY 2.0], width: 100%)
][
  #boxed[Eine *Welle* ist eine Störung, die sich ausbreitet.]

  #v(0.5em)
  Die *Form* wandert -- \ das Material bleibt.

  #v(0.5em)
  #animation("welle.html")[Animation: Welle]
]

#speaker-note[La-Ola-Welle im Stadion: Jede Person steht nur kurz auf und setzt sich wieder, trotzdem läuft die Welle ums ganze Stadion. Genauso bei Wasser, Schall oder einer Gitarrensaite. In der Animation bewegt sich der rote Punkt nur auf und ab. Eine Welle transportiert Energie und Information, aber kein Material.]

== Wellen sind überall

#grid(
  columns: (1.15fr, 0.8fr, 1.15fr),
  gutter: 1em,
  photo("figures/echolocation.png", [Fledermäuse orten Beute mit Echos], source: [Foto der Fledermaus: Dietmar Nill, CC BY 2.5], height: 5.2cm),
  photo("images/ultrasound.jpg", [Ultraschall in der Medizin], source: [Foto: Goleisureintl, CC BY 4.0], height: 5.2cm),
  photo("figures/seismic.png", [Seismik: was liegt im Boden?], height: 5.2cm),
)

#v(0.3em)
#align(center)[Schall · Licht · Erdbeben · Wasser · Saiten und Platten]

#speaker-note[Gemeinsamer Trick: Eine Welle trifft auf ein Hindernis und wird reflektiert. Aus dem Echo kann man auf das Unsichtbare schliessen. Auch Licht, Funk, WLAN und Röntgen sind Wellen.]

== Unser Ziel

#align(center + horizon)[
  #box(fill: mint.lighten(50%), inset: 0.8em, radius: 8pt)[
    #text(size: 32pt)[$ (partial^2 u) / (partial t^2) = c^2 (partial^2 u) / (partial x^2) $]
  ]
  #v(0.4em)
  Die *Wellengleichung*
  #v(1.2em)
  #set text(size: 17pt, fill: dark.lighten(15%))
  Fast alle Gesetze der Physik sind solche Gleichungen (\"partielle Differentialgleichungen\"): \
  Licht, Wärme, Strömungen, Quanten, Gravitation, ...
  #v(0.6em)
  Navier--Stokes (Strömungen): seit 2000 ein offenes *1-Million-Dollar*-Problem. \
  Im September 2026 hat eine *KI* von OpenAI einen Beweis vorgelegt -- er wird noch geprüft.
]

#speaker-note[Die Gleichung absichtlich zuerst als «fremde Schrift» zeigen; nach etwa zehn Minuten können die Schüler sie lesen. Trivia: Maxwell-, Wärme-, Navier-Stokes-, Schrödinger- und Einstein-Gleichungen sind alle partielle Differentialgleichungen. Navier-Stokes (3D): eines der sieben Millennium-Probleme des Clay-Instituts (2000), 1 Mio. Dollar. Am 8.9.2026 hat OpenAI einen von einem internen KI-Modell erzeugten Beweis veröffentlicht; Stand Dezember 2026 noch nicht unabhängig bestätigt, Clay führt das Problem weiter als offen, und es gibt einen Prioritätsstreit. Am Ende des Kapitels kommt sie wieder, dann mit Wörtern darunter. Ausrechnen müssen sie nichts, nur lesen. Die meisten kennen noch keine Ableitungen: Wir bauen alles aus «Steigung einer Geraden» auf.]

// ---------------------------------------------------------------------------------------------
// Mathe-Teil in sieben Schritten: 1 Funktionen, 2 Ableitung, 3 zweite Ableitung,
// 4 Differentialgleichung, 5 Funktionen von zwei Variablen, 6 Wellengleichung, 7 Zusammenfassung
// ---------------------------------------------------------------------------------------------

== Erinnerung: Funktionen

#slide(composer: (1fr, 1fr))[
  #image("figures/temperature_day.svg", width: 100%)
][
  #image("figures/mountain_3d.png", width: 100%)
]

#speaker-note[Links: Zu jeder Uhrzeit t gehört eine Temperatur T(t). Die Variable muss nicht x heissen. Rechts: Zu jedem Punkt (x, y) auf der Karte gehört eine Höhe h(x, y). Das ist eine Funktion von zwei Variablen, ihr Graph ist eine Fläche. Beide Beispiele kommen wieder: Funktionen der Zeit beim Wurf (Schritt 4), die Landschaft bei den partiellen Ableitungen (Schritt 5).]

== Die Steigung einer Kurve

#slide(composer: (1.6fr, 1fr))[
  #image("figures/hiking_profile.svg", width: 100%)
][
  #set align(center + horizon)
  #image("images/sign_steigung.svg", width: 70%)
  #caption[Signal \"Starke Steigung\"]
  #credit[Signal: ASTRA, gemeinfrei]

  #v(0.5em)
  10 % = Steigung 0.10
]

#speaker-note[Profil einer Bergstrasse: Die Steigung ändert sich von Stelle zu Stelle. An jeder Stelle nimmt man die Tangente, die Gerade, die die Kurve dort berührt, und ihre Steigung. Das Signal «Starke Steigung» kennen alle aus den Alpen: 10 % heisst 10 m nach oben auf 100 m nach rechts.]

== Die Steigung einer Geraden

#slide(composer: (1.3fr, 1fr))[
  #image("figures/line_slope.svg", width: 100%)
][
  #set align(horizon)
  $ "Steigung" = "nach oben" / "nach rechts" $
]

#speaker-note[Das kennen alle: zwei Punkte nehmen, «nach oben durch nach rechts». Positiv: steigt, negativ: fällt, null: flach. Bei einer Geraden ist die Steigung überall gleich; bei der Kurve von vorhin ist die Tangente an jeder Stelle so eine Gerade.]

== Die Ableitung

#slide(composer: (1fr, 1.1fr))[
  #image("figures/tangent_notation.svg", width: 100%)
][
  #set align(horizon)
  Die Steigung der Tangente an der Stelle $x$ heisst *Ableitung*.

  #v(0.5em)
  Man schreibt #h(0.4em) #text(size: 26pt)[$display(ort((d f) / (d x)))$] #h(0.6em) oder kurz #h(0.6em) #text(size: 26pt)[$ort(f'(x))$].
]

#speaker-note[Ein Punkt auf der Kurve, die Tangente dort, ihr Steigungsdreieck: 1 nach rechts, 0.8 nach oben. Diese Zahl heisst Ableitung an der Stelle x. Zwei Schreibweisen: df/dx oder kurz f'(x) («f Strich»). Vielleicht habt ihr f' schon gesehen. Warum df/dx? Das zeigt die nächste Folie.]

== Warum schreibt man $(d f) / (d x)$?

#grid(
  columns: (1fr, 1fr, 1fr),
  gutter: 0.5em,
  image("figures/delta_1.svg", width: 100%),
  uncover("2-")[#image("figures/delta_2.svg", width: 100%)],
  uncover("3-")[#image("figures/delta_3.svg", width: 100%)],
)

#uncover("4-")[
  #align(center)[
    Bei unendlich kleinem $Delta x$ schreibt man stattdessen $d$:
    #v(0.1em)
    #text(size: 24pt)[$display(ort((d f) / (d x))) = ort(f'(x))$]
    #animation("ableitung.html")[Animation: Sekante wird Tangente]
  ]
]

#speaker-note[Zwei Punkte auf der Kurve, Steigungsdreieck wie bei der Geraden: Δf durch Δx. Jetzt schieben wir den zweiten Punkt immer näher: Die Sekante dreht sich zur Tangente. Für ein unendlich kleines Δx schreibt man d statt Δ. Darum df/dx. Oft schreibt man kürzer f'(x), vielleicht habt ihr das schon gesehen. Das gilt für glatte Kurven, bei einem Knick gibt es keine eindeutige Tangente (Zusatz-Animation «Hineinzoomen»).]

== Höhere Ableitungen

#align(center, image("figures/higher_derivatives.svg", height: 10.8cm))

#animation("hoehere.html")[Animation: höhere Ableitungen]

#speaker-note[In der Animation läuft ein Punkt von links nach rechts. Die Steigung der Tangente oben links ist der Wert oben rechts: So entsteht f' Stück für Stück. Dasselbe noch einmal mit f' ergibt f'', und mit f'' ergibt f'''. Bei x³ − 3x wird es immer einfacher: Parabel, Gerade, Konstante. Wichtig für später: f'' sagt, wie die Kurve gebogen ist. Wo f'' < 0 ist, biegt sich f nach unten (Hügel), wo f'' > 0 ist, nach oben (Tal). Das brauchen wir bei der Wellengleichung (Krümmung).]

== Differentialgleichungen

// Zwei gleich aufgebaute Karten: links die normale Gleichung, rechts die Differentialgleichung
#let de-card(title, unknown, body) = block(
  width: 100%, height: 100%, fill: mint.lighten(65%), radius: 8pt, inset: (x: 1em, y: 0.9em),
  {
    align(center, text(size: 22pt, weight: "bold", title))
    v(0.2em)
    align(center, text(size: 17pt, fill: dark.lighten(20%), unknown))
    v(0.8em)
    body
  },
)

#slide(repeat: 5, self => [
  #let (uncover, only) = utils.methods(self)
  #grid(
    columns: (1fr, 1.3fr),
    column-gutter: 1.2em,
    rows: 10.8cm,
    de-card([\"Normale\" Gleichung], [Gesucht: eine *Zahl* $x$])[
      #set align(center)
      #v(1fr)
      #text(size: 28pt)[$x^2 - 1 = 0$]
      #v(1fr)
      #uncover("2-")[Lösung: #h(0.3em) #text(size: 24pt)[$x = plus.minus 1$]]
      #v(1fr)
    ],
    (if self.subslide < 3 { hide } else { it => it })(de-card([Differentialgleichung], [Gesucht: eine *Funktion* $f(x)$])[
      #set align(center)
      #v(0.3em)
      #text(size: 17pt)[Statt $x$ enthält die Gleichung eine unbekannte Funktion und ihre Ableitungen.]
      #v(1fr)
      #uncover("4-")[Zum Beispiel #h(0.4em) #text(size: 24pt)[$f'(x) = 2 f(x)$]]
      #v(1fr)
      #uncover("5-")[oder auch #h(0.4em)
      #box(stroke: dark + 1.5pt, inset: 0.5em, radius: 4pt, fill: white)[#text(size: 24pt)[$h''(t) = -g$]]]
      #v(1fr)
    ]),
  )
])

#speaker-note[Bei einer normalen Gleichung ist eine Zahl gesucht, und es kann mehrere Lösungen geben (hier ±1). Bei einer Differentialgleichung ist eine ganze Funktion gesucht. f'(x) = 2f(x) heisst: die Steigung ist überall doppelt so gross wie der Wert, die Funktion wächst proportional zu sich selbst (Zinsen, Bakterien). Unser Beispiel ist das eingerahmte: der Wurf.]

== Unser Beispiel: der Wurf

#grid(
  columns: (1.35fr, 1fr),
  column-gutter: 1.2em,
  rows: 10.4cm,
  align(center + horizon, image("figures/throws.svg", height: 9.8cm)),
  block(width: 100%, height: 100%, fill: mint.lighten(65%), radius: 8pt, inset: (x: 1em, y: 0.9em), align(center + horizon, stack(
    spacing: 1.3em,
    stack(spacing: 0.4em,
      box(stroke: dark + 1.5pt, inset: 0.5em, radius: 4pt, fill: white, text(size: 28pt)[$h''(t) = -g$]),
      text(size: 15pt, fill: dark.lighten(25%))[$g = 9.81$ m/s#super[2]]),
    text(size: 18pt, grid(columns: 2, column-gutter: 0.8em, row-gutter: 0.6em, align: (right, left),
      zeit[$h'(t)$], zeit[Geschwindigkeit],
      zeit[$h''(t)$], zeit[Beschleunigung],
    )),
    text(size: 18pt)[Gesucht: eine *Funktion* $h(t)$],
    text(size: 18pt)[Viele Lösungen: \ es kommt auf den *Start* an],
  ))),
)

#animation("wurf.html")[Animation: Wurf]

#speaker-note[Ein Ball wird geworfen, h(t) ist seine Höhe zur Zeit t. Ableitung nach der Zeit: Wie schnell ändert sich die Höhe? Das ist die Geschwindigkeit. Zweite Ableitung: die Beschleunigung. Newton sagt: Die Beschleunigung ist immer −g = −9.81 m/s². Welche Funktion erfüllt das? Alle Wurfparabeln (grau)! Welche es ist, hängt vom Start ab: Höhe und Geschwindigkeit beim Abwurf.]

== Zwei Variablen: die Landkarte

#slide(composer: (0.85fr, 1.3fr))[
  #image("figures/topo_map.svg", width: 100%)
][
  #set align(horizon)
  Höhe $h(x, y)$

  #v(0.3em)
  #text(size: 24pt, ort($display((partial h) / (partial x))$)) #h(0.4em) Steigung Richtung Osten

  #v(0.4em)
  #text(size: 24pt, fill: rgb("#7B4FA0"))[$display((partial h) / (partial y))$] #h(0.4em) Steigung Richtung Norden

  #v(0.5em)
  #boxed(text(size: 18pt)[$partial$: Ableitung in *eine* von mehreren Richtungen \ $d$: Ableitung, wenn es nur eine Richtung gibt])

  #v(0.3em)
  #animation("karte.html")[Animation: Karte]
]

#speaker-note[Dieselbe Landschaft wie am Anfang, jetzt als Karte mit Höhenlinien wie auf einer Landeskarte. Wenn ich nach Osten gehe, ändert sich nur x, y bleibt fest: Das ist eine ganz normale Ableitung, aber in eine von mehreren möglichen Richtungen. Darum schreibt man ∂ («d rund») statt d. Das d ist für Funktionen mit nur einer Variablen reserviert, dort gibt es nur eine Richtung.]

== Die Saite als Film: Ort und Zeit

#slide(composer: (1fr, 1.2fr))[
  #image("figures/space_time.svg", width: 100%)
  #align(center, animation("raumzeit.html")[Animation: Raum-Zeit-Bild])
][
  #set align(horizon)
  $u(#ort[$x$], #zeit[$t$])$ = Auslenkung am #ort[Ort $x$] zur #zeit[Zeit $t$]

  #v(0.3em)
  #table(
    columns: (auto, auto),
    stroke: none,
    inset: 0.5em,
    align: horizon,
    fill: (_, row) => if row == 0 { mint } else { mint.lighten(70%) },
    [#ort[*nach dem Ort*]], [#zeit[*nach der Zeit*]],
    ort[$(partial u) / (partial x)$ Steigung], zeit[$(partial u) / (partial t)$ Geschwindigkeit],
    ort[$(partial^2 u) / (partial x^2)$ *Krümmung*], zeit[$(partial^2 u) / (partial t^2)$ *Beschleunigung*],
  )
]

#speaker-note[Jedes Bild des Films ist ein Foto der Saite. Übereinander gestapelt ergibt das eine Landschaft über der (x, t)-Ebene (Farbe = Auslenkung). Waagrechte Linie (blau): ein Foto, Zeit fest, Ableitung nach x = Steigung und Krümmung wie in Schritt 2 und 3. Senkrechte Linie (rot): ein Punkt im Lauf der Zeit, Ort fest, Ableitung nach t = Geschwindigkeit und Beschleunigung wie beim Wurf in Schritt 4.]

== Die Wellengleichung

#align(center)[
  #box(fill: mint.lighten(50%), inset: 0.8em, radius: 8pt)[
    #text(size: 28pt)[$ underbrace(#zeit[$(partial^2 u) / (partial t^2)$], #zeit(text(font: "Inter", size: 18pt)[Beschleunigung])) = c^2 dot underbrace(#ort[$(partial^2 u) / (partial x^2)$], #ort(text(font: "Inter", size: 18pt)[Krümmung])) $]
  ]
]

#pause

#align(center, image("figures/wave_equation_forces.svg", height: 5cm))

#speaker-note[Eine Differentialgleichung, diesmal für eine Funktion von zwei Variablen. In Worten: Jedes Stück der Saite wird beschleunigt, und zwar umso stärker, je mehr die Saite dort gebogen ist. Hügel: nach unten, Tal: nach oben. Das ist Newton wie beim Wurf, aber für jedes kleine Stück der Saite. Und wie beim Wurf braucht man Zusatzinformation: Die Enden der Saite sind fest, und man muss wissen, wie sie am Anfang aussieht. Das kommt bei den stehenden Wellen wieder.]

== Was bedeutet $c$?

#slide(composer: (1fr, 1fr))[
  #set align(horizon)
  $c$ = *Geschwindigkeit der Welle* \ (hängt vom Material ab)
][
  #table(
    columns: (auto, auto),
    stroke: none,
    inset: 0.5em,
    fill: (_, row) => if row == 0 { mint } else if calc.odd(row) { mint.lighten(70%) },
    [*Welle*], [*$c$*],
    [Schall in Luft], [343 m/s],
    [Schall in Wasser], [1480 m/s],
    [Schall in Aluminium], [ca. 6400 m/s],
    [Erdbebenwellen], [3--8 km/s],
    [Licht], [300'000 km/s],
  )
]

#speaker-note[Dieselbe Gleichung beschreibt (in 2D oder 3D) Schall, Licht, Erdbeben, Wasserwellen. Nur c ist anders.]

== Zusammenfassung

#{
  set text(size: 18pt)
  set text(top-edge: "bounds", bottom-edge: "bounds")
  table(
    columns: (1fr, 1.4fr),
    stroke: none,
    inset: (x: 0.6em, y: 0.4em),
    align: horizon,
    fill: (_, row) => if row == 0 { mint } else if calc.odd(row) { mint.lighten(70%) },
    [*Formel*], [*Bedeutung*],
    [$T(zeit(t))$, #h(0.6em) $h(ort(x), ort(y))$], [Funktionen von der #zeit[Zeit $t$] oder vom #ort[Ort $x, y$]],
    [$display((d f) / (d x)) = f'(x)$], [Ableitung, Steigung der Tangente],
    [$display((d^2 f) / (d x^2)) = f''(x)$], [zweite Ableitung],
    [$display(zeit((partial^2 u) / (partial t^2)))$], zeit[Beschleunigung],
    [$display(ort((partial^2 u) / (partial x^2)))$], ort[Krümmung],
  )
}

#v(1fr)
#align(center, box(fill: mint.lighten(50%), inset: 0.6em, radius: 8pt, text(size: 26pt)[$ zeit((partial^2 u) / (partial t^2)) = c^2 ort((partial^2 u) / (partial x^2)) $]))
#v(1fr)

#speaker-note[Zurück zur Ziel-Folie: Jetzt können wir die Gleichung lesen. Und die Brücke zum zweiten Teil: Für die Saite kann man die Lösung von Hand finden, für eine Platte mit Schraube, eine Geige oder ein Erdbeben nicht.]

== Eine Gleichung aus dem 18. Jahrhundert

#slide(composer: (1fr, 1.6fr, 1fr))[
  #photo("images/bernoulli.jpg", [Daniel Bernoulli (1700--1782), Basel], source: [Wellcome Collection, CC BY 4.0], height: 7cm)
][
  #set align(horizon)
  - Saite: lösbar *von Hand*
  - Geige, Platte, Erdbeben: *keine Formel!*

  #v(0.5em)
  #boxed[→ Der *Computer* rechnet: \ *numerische Mathematik*]
][
  #photo("images/dalembert.jpg", [Jean le Rond d'Alembert (1717--1783)], source: [M. Quentin de La Tour, gemeinfrei], height: 7cm)
]

#speaker-note[Die Wellengleichung ist fast 300 Jahre alt (d'Alembert 1747, Bernoulli, Euler). Daniel Bernoulli war Professor in Basel. Für eine Saite kann man sie von Hand lösen, aber für eine Platte mit Schraube, eine Geige, ein Erdbeben oder einen Konzertsaal gibt es keine Formel.]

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
#align(center, text(size: 16pt, style: "italic")[\"Make everything as simple as possible, but not simpler.\" -- Albert Einstein])

#speaker-note[Computational Mathematics ist der rote Bereich: aus den Gesetzen ein Modell machen (bei uns die Wellengleichung) und ein Rechenrezept, das der Computer ausführen kann. Die nächsten Folien zeigen das Rechenrezept für die Wellengleichung.]

== Idee 1: Nur endlich viele Punkte

#align(center, image("figures/discretization.svg", height: 6.2cm))

#align(center)[Statt $u(x)$ nur die Zahlen $u_0, u_1, dots, u_N$ -- wie eine *Perlenkette*]

#speaker-note[Ein Computer kann nur endlich viele Zahlen speichern. Wir merken uns die Saite nur an Gitterpunkten mit Abstand h: u_i ≈ u(x_i) mit x_i = i·h.]

== Idee 2: Steigung aus zwei Punkten

#slide(composer: (1.2fr, 1fr))[
  #image("figures/secants.svg", width: 100%)
][
  #set align(horizon)
  Wie bei der Geraden:
  $ #ort[$u'(x)$] approx (u(x + h) - u(x)) / h $

  #v(0.3em)
  Kleineres $h$ → genauer
]

#speaker-note[Erinnerung an die Geraden-Folie: Die Tangente kann der Computer nicht direkt zeichnen. Er nimmt zwei nahe Gitterpunkte und rechnet die Steigung der Geraden durch sie (Sekante): nach oben durch nach rechts. Je kleiner h, desto näher liegt diese Steigung an der Tangente (exakter Wert 0.40).]

== Idee 3: Krümmung = Abstand zu den Nachbarn

#slide(composer: (1.3fr, 1fr))[
  #image("figures/neighbours.svg", width: 100%)
][
  #set align(horizon)
  $ #ort[Krümmung] quad ~ quad (u_(i-1) + u_(i+1)) / 2 - u_i $

  #v(0.5em)
  #boxed[Jede Perle wird zum *Mittelwert ihrer Nachbarn* hin #zeit[beschleunigt].]

  #v(0.3em)
  #animation("perlen.html")[Animation: Perlenkette]
]

#speaker-note[«Mittelwert der Nachbarn minus ich»: auf einem Hügel negativ, in einem Tal positiv. Damit wird die Wellengleichung zu einer Regel, die der Computer auf jede Perle anwendet, Zeitschritt für Zeitschritt. Genauer: u_xx ≈ (u_(i-1) - 2u_i + u_(i+1)) / h² = 2/h² · (Mittelwert der Nachbarn minus u_i). In der Animation kann man die Kette mit der Maus zupfen.]

== Wie fein muss das Gitter sein?

#align(center, image("figures/refinement.svg", height: 9cm))

#speaker-note[Eine Saite der Länge 10, die links im Takt hin und her bewegt wird. Gitterabstand H: Bei grobem Gitter ist die Simulation falsch, bei feinem Gitter stimmt sie mit der exakten Lösung überein.]

== Genauigkeit kostet Rechenzeit

#slide(composer: (1fr, 1fr))[
  #set align(horizon)
  Feineres Gitter → *genauer*, \ aber auch *mehr Rechenzeit*
][
  #set text(size: 16pt)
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
]

#speaker-note[Anzahl Gitterpunkte in einem Würfel der Kantenlänge 1. In 3D wird es sehr schnell sehr teuer.]

== Komplizierte Formen: Dreiecke

#slide(composer: (1fr, 2fr))[
  #align(center, image("figures/fem_guitar.svg", height: 8cm))
][
  #set align(horizon)
  *Finite Elemente:* Objekt in kleine Dreiecke zerlegen

  #v(0.5em)
  #photo("images/cfd_delta_wing.jpg", [Simulierte Luftströmung an einem Flügel], source: [Bild: Vilhelm.s, CC0], width: 100%)
]

#speaker-note[Echte Objekte sind keine Linien oder Quadrate. Die Finite-Elemente-Methode zerlegt sie in viele kleine Dreiecke (oder Tetraeder). Die Idee bleibt dieselbe: Jedes Stück wird von seinen Nachbarn gezogen. Standard in der Technik: Autos, Brücken, Flugzeuge, Medizin, Computergrafik.]

= Chladni-Figuren

== Ernst Chladni (1756--1827)

#slide(composer: (1fr, 1fr, 1.2fr))[
  #photo("images/chladni_portrait.jpg", [Ernst Chladni], source: [Stich: F. W. Bollinger, gemeinfrei], height: 7cm)
][
  #photo("images/chladni_bow.png", [Platte mit Geigenbogen angestrichen], source: [Illustration, 19. Jh., gemeinfrei], height: 7cm)
][
  #set align(horizon)
  Sand + Platte + Geigenbogen \ → *Muster!*

  #v(0.8em)
  _\"Dieser Mann lässt die Töne sehen.\"_ \
  #text(size: 16pt)[-- Napoleon]
]

#speaker-note[Wiedereinstieg: Ab hier braucht man keine Formeln mehr. 1787: «Entdeckungen über die Theorie des Klanges». Napoleon setzte einen Preis aus für die mathematische Erklärung.]

== Stehende Wellen

#slide(composer: (1.5fr, 1fr))[
  #image("figures/standing_waves.svg", width: 100%)
][
  #set align(horizon)
  - Form bleibt, nur hin und her
  - #zeit[rote Punkte] bewegen sich *nie*: *Knoten*

  #v(0.5em)
  #animation("stehende_welle.html")[Animation: stehende Welle]
]

#speaker-note[Eine eingespannte Saite kann in ganz bestimmten Formen schwingen, die nicht weiterwandern: stehende Wellen. Die Form bleibt gleich, sie wird nur grösser, kleiner und klappt um. Zählt die Bäuche: 1, 2, 3, 4. Im Raum-Zeit-Bild (Animation, Modus «stehende Welle») sieht man die Knoten als senkrechte weisse Streifen: dort ist ∂u/∂t immer null.]

== Warum nur bestimmte Töne?

#align(center + horizon)[
  Beide Enden fest → nur *ganze* Anzahl Bäuche: 1, 2, 3, ...

  #v(0.6em)
  mehr Bäuche → *höherer Ton*

  #v(0.6em)
  #animation("stehende_welle.html")[Animation: Zwischenwerte ausprobieren]
]

#speaker-note[2½ Bäuche geht nicht, sonst wäre das rechte Ende nicht fest (in der Animation «auch Zwischenwerte erlauben» anklicken). Mehr Bäuche heisst kürzere Bäuche, schnellere Schwingung, höherer Ton. Jede Saite hat nur ganz bestimmte Frequenzen: Grundton f_1 und Obertöne 2f_1, 3f_1, ... Darum klingt eine Gitarre nach einem Ton und nicht nach Rauschen.]

== Resonanz

#align(center + horizon)[
  Richtiger Takt → *Resonanz*: die Platte schwingt stark

  #v(0.6em)
  #boxed[Am Frequenzknopf drehen = \ Frequenzen *suchen*, bei denen eine stehende Welle passt]
]

#speaker-note[Schaukel: Wer im richtigen Takt anstösst, schaukelt immer höher. Im falschen Takt passiert fast nichts. Chladni-Platte: Der Lautsprecher schüttelt die Schraube in der Mitte mit der Frequenz f. Passt f zu keiner stehenden Welle, bewegt sich die Platte kaum. Passt f, schwingt die Platte stark, in der Form dieser stehenden Welle. Bei jeder Resonanz erscheint ein anderes Muster.]

== Von der Saite zur Platte

#slide(composer: (1.6fr, 1fr))[
  #image("figures/plate_3d_and_sand.png", width: 100%)
][
  #set align(horizon)
  Saite: Knoten-*Punkte* \
  Platte: Knoten-*Linien*

  #v(0.5em)
  #boxed[Sand sammelt sich dort, wo die Platte *still* steht.]
]

#speaker-note[Der Sand wird von den bewegten Stellen weggeschleudert und bleibt dort liegen, wo sich die Platte nicht bewegt: auf den Knotenlinien. Chladni-Figur = Knotenlinien einer stehenden Welle.]

== Simulierte Chladni-Figuren

#align(center)[#image("figures/chladni_gallery.png", height: 8.4cm)]

#align(center)[Höhere Frequenz → feineres Muster]

== Experiment und Simulation

#slide(composer: (1fr, 1fr))[
  #photo("images/sand_pattern_photo.png", [Experiment], source: [Foto: TecDay 2025], height: 7cm)
][
  #photo("figures/chladni_single.png", [Simulation: 925 Hz], height: 7cm)
]

== Alles zum Nachschauen

#let shown-url = if short-url == none { website } else { short-url }
#slide(composer: (1fr, 1.6fr))[
  #align(center + horizon, qrcode(website, width: 7cm))
][
  #set align(horizon)
  #boxed(text(size: if short-url == none { 17pt } else { 26pt }, weight: "bold", link(website, shown-url.trim("https://", at: start))))

  #v(0.6em)
  Animationen, Folien, Chladni-Spiel
]

== Jetzt seid ihr dran!

#slide(composer: (1.2fr, 1fr))[
  + Frequenz *langsam* hochdrehen
  + Frequenz notieren, Muster skizzieren
  + Mit der *Simulation* vergleichen
  + *Knobelfrage:* Manche Muster tauchen nie auf. Warum?
][
  #photo("images/setup_diagram.png", [Versuchsaufbau], source: [Grafik: TecDay 2025])
  #speaker-note[Tipp: Lautstärke nicht zu hoch, sonst springt der Sand nur noch herum. Auflösung der Knobelfrage: Der Lautsprecher drückt nur in der Mitte. Stehende Wellen, bei denen sich die Mitte nicht bewegt (z.B. eine Knotenlinie durch die Mitte), werden dort nicht angeschoben, bekommen keine Energie und erscheinen deshalb nicht.]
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
  [Surfer, Teahupoʻo], [The Last Minute], [CC BY 2.0], commons("Teahupoo1.jpg"),
  [Signal \"Starke Steigung\"], [Bundesamt für Strassen ASTRA], [gemeinfrei], commons("CH-Gefahrensignal-Starke_Steigung.svg"),
  [Fledermaus (_Myotis bechsteinii_)], [Dietmar Nill (Schallwellen eingezeichnet)], [CC BY 2.5], commons("Myotis_bechsteinii-flying.jpg"),
  [Ultraschallbild], [Goleisureintl], [CC BY 4.0], commons("Obstetric_ultrasound_scan_monitor_showing_20-week_human_fetus_profile_in_Navi_Mumbai_2015.jpg"),
  [Daniel Bernoulli], [Stich, Wellcome Collection (V0000487)], [CC BY 4.0], commons("Daniel_Bernoulli._Engraving._Wellcome_V0000487.jpg"),
  [Jean le Rond d'Alembert], [Gemälde von M. Quentin de La Tour, Foto: Didier Descouens], [gemeinfrei], commons("Maurice_Quentin_de_La_Tour_-_Portrait_de_Jean_Le_Rond_d'Alembert.jpg"),
  [Luftströmung am Deltaflügel], [Vilhelm.s (Ausschnitt)], [CC0], commons("CFD_visualisation_of_leading-edge_vortex_breakdown_over_a_65°_delta_wing.png"),
  [Ernst Chladni], [Stich von F. W. Bollinger, Bibliothèque nationale de France (Ausschnitt)], [gemeinfrei], commons("Ernest_Chladni_-_Friedrich_Wilhelm_Bollinger_-_btv1b84164470.jpg"),
  [Platte mit Geigenbogen], [unbekannt (19. Jh.)], [gemeinfrei], commons("Bowing_chladni_plate.png"),
  [Chladni-Platte, Sandmuster, Versuchsaufbau], [TecDay 2025, Universität Basel], [--], [eigene Aufnahmen],
)

#v(0.3em)
#text(size: 11pt)[Alle Diagramme, Simulationen und Animationen: eigene Abbildungen (`figures/make_figures.py`, `animations/`).]

#focus-slide[
  Vielen Dank! \
  #text(size: 0.7em)[Fragen?]
]
