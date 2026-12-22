# AutoLUT — Technisches Whitepaper & Gesamtdokumentation

> **Vom einfachen Überblick bis ins tiefste mathematische Detail:** Dieses Dokument erklärt verständlich und vollständig, wie **AutoLUT** funktioniert, woher die Trainingsdaten stammen, wie Trainings- und Testdaten mathematisch verlustfrei erzeugt werden, wie das neuronale Netz aufgebaut und trainiert ist, wie die Ergebnisse in Praxis und Extremfällen einzuordnen sind — und auf welcher rechtlichen Basis das System kommerziell genutzt und unter eigener Lizenz weitergegeben werden kann.

---

## Inhaltsverzeichnis

- **Teil I — Einfach erklärt (Für alle verständlich)**
  1. [Was macht AutoLUT und warum eine 3D-LUT statt Bildgenerierung?](#1-was-macht-autolut-und-warum-eine-3d-lut-statt-bildgenerierung)
  2. [Die Kernidee: Das Invertierungsprinzip](#2-die-kernidee-das-invertierungsprinzip)
  3. [Was das System in der Praxis beherrscht](#3-was-das-system-in-der-praxis-beherrscht)
- **Teil II — Datenbasis & synthetische Trainings-/Testdaten**
  4. [Woher die Ausgangsbilder stammen (Qualität & Kuratierung)](#4-woher-die-ausgangsbilder-stammen-qualität--kuratierung)
  5. [Wie Trainings- und Testdaten erzeugt werden (Null Clipping, 100 % reversibel)](#5-wie-trainings--und-testdaten-erzeugt-werden-null-clipping-100--reversibel)
  6. [Besondere Szenarien: Kamera-Log, Gegenlicht, Teiltransparenz & Zwei-Pass](#6-besondere-szenarien-kamera-log-gegenlicht-teiltransparenz--zwei-pass)
- **Teil III — Architektur & Funktionsweise (Vom Überblick bis Deep Dive)**
  7. [Die vier Entwicklungsstufen im Überblick](#7-die-vier-entwicklungsstufen-im-überblick)
  8. [Architektur-Deep-Dive: Semantik, Raumgeometrie, Farbstatistik & 1D+3D-LUT](#8-architektur-deep-dive-semantik-raumgeometrie-farbstatistik--1d3d-lut)
  9. [Mathematik der exakten Transparenz-Invarianz (Zero Leakage)](#9-mathematik-der-exakten-transparenz-invarianz-zero-leakage)
  10. [Das Dual-Scale-Gesamtmodell (Effizienz + Tiefe im 3D-LUT-Raum)](#10-das-dual-scale-gesamtmodell-effizienz--tiefe-im-3d-lut-raum)
- **Teil IV — Training & Optimierung (Nerd-Detail)**
  11. [Die 8-Komponenten-Verlustfunktion (Loss-Suite)](#11-die-8-komponenten-verlustfunktion-loss-suite)
  12. [Trainingsverfahren, Wissenstransfer & Hardware-Effizienz](#12-trainingsverfahren-wissenstransfer--hardware-effizienz)
- **Teil V — Ergebnisse, Einordnung & Extremfälle**
  13. [Wie gemessen wird (PSNR, ΔE76, SSIM, LUT-Glattheit)](#13-wie-gemessen-wird-psnr-δe76-ssim-lut-glattheit)
  14. [Benchmarks im Überblick](#14-benchmarks-im-überblick)
  15. [Extremfälle ehrlich eingeordnet: Warum ein leichter „Touch“ logisch ist](#15-extremfälle-ehrlich-eingeordnet-warum-ein-leichter-touch-logisch-ist)
- **Teil VI — Produktivbetrieb, Apple Silicon & Einbindung**
  16. [Laufzeit, Modellgrößen & Einbindung in eigene Programme](#16-laufzeit-modellgrößen--einbindung-in-eigene-programme)
- **Teil VII — Lizenzen, Herkunft & eigene Lizenzierung**
  17. [Vollständiges Lizenz- und Herkunfts-Audit](#17-vollständiges-lizenz--und-herkunfts-audit)
  18. [Vorbereitung für die eigene Lizenz (Sichtbare Urhebernennung & Weiterentwicklung)](#18-vorbereitung-für-die-eigene-lizenz-sichtbare-urhebernennung--weiterentwicklung)

---

# Teil I — Einfach erklärt (Für alle verständlich)

## 1. Was macht AutoLUT und warum eine 3D-LUT statt Bildgenerierung?

Wenn ein Foto zu warm, zu blau, zu grün, im Gegenlicht viel zu dunkel oder in einem flachen Kamera-Log-Profil aufgenommen wurde, bieten viele moderne KI-Systeme an, das Bild Pixel für Pixel neu zu generieren. Für echte Fotografie, RAW-Workflows und professionellen Videoschnitt hat reine Bildgenerierung jedoch drei gravierende Nachteile:

1. **Verlust von Echtheit:** Generative Bildmodelle erfinden feine Texturen, Hautporen, Schrift oder Kanten neu — das Foto ist nicht mehr das echte Original.
2. **Hoher Rechen- und Energieaufwand:** Jedes einzelne 24-Megapixel-Foto oder jedes einzelne 4K-/8K-Video-Frame muss komplett durch ein großes neuronales Netz laufen.
3. **Keine Standard-Integration:** Das Ergebnis ist nur ein fertiges Pixelbild, keine wiederverwendbare Farbvorschrift für DaVinci Resolve, Final Cut Pro, Lightroom, RAW-Konverter oder Video-Pipelines.

**AutoLUT geht bewusst einen anderen Weg:** Die KI verändert das Bild nicht direkt, sondern erzeugt für ein Eingabebild eine hochauflösende **3D-Lookup-Tabelle (Adobe `.cube`, `33³` oder `65³`)**.

- **Was ist eine 3D-LUT einfach erklärt?** Man kann sich eine 3D-LUT wie ein dreidimensionales Farbwürfel-Nachschlagewerk vorstellen. Für jede mögliche Eingabefarbe `(Rot, Grün, Blau)` steht darin, welche saubere Zielfarbe herauskommen soll.
- **Warum ist das genial?**
  - **100 % echte Details:** Schärfe, Bildrauschen, Texturen, Gesichter und feine Kanten bleiben pixelgenau unverändert — es werden ausschließlich Farben, Kontraste und Helligkeitskurven transformiert.
  - **Einmal berechnen, beliebig anwenden:** Die KI analysiert das Bild einmalig auf einer kompakten Vorschaugröße (maximal `1000 px`, intern `224 px` für Semantik + volle Statistik bis `1000 px`). Die erzeugte `.cube`-Datei lässt sich anschließend nahezu ohne Energieaufwand per GPU/Metal auf ein 50-Megapixel-RAW-Foto oder auf tausende 4K-Video-Frames anwenden.
  - **Branchenstandard:** Jede `.cube`-Datei funktioniert direkt in DaVinci Resolve, Final Cut Pro, Adobe Lightroom/Photoshop, FFmpeg und eigenen Metal-/Shader-Pipelines.

---

## 2. Die Kernidee: Das Invertierungsprinzip

Wie bringt man einer KI bei, gute Farbkorrekturen zu machen, ohne tausende Fotos manuell von Coloristen bearbeiten zu lassen (was zudem bei vielen akademischen Datensätzen kommerziell verboten ist)?

AutoLUT nutzt ein **selbstüberwachtes Invertierungsprinzip**:

```text
[Sauberes Profi-Foto]
        │
        ├──(1) Erfinde eine realistische, streng umkehrbare „Verunstaltungs-LUT“ F
        ▼
[Verunstaltetes Eingabebild]  ──►  (Eingabe für die KI)
                                          │
                                          ▼
                                 [AutoLUT-KI sagt LUT voraus]
                                          │
                                          ▼  Vergleich mit exakter Umkehr-LUT F⁻¹
                                             und dem sauberen Originalfoto!
```

1. Wir starten mit einem **sehr guten, neutralen, hochwertigen Kamerafoto**.
2. Wir wenden darauf eine zufällig erzeugte, aber **mathematisch streng umkehrbare Verunstaltungs-LUT $F$** an: Mal wird das gesamte Bild viel zu warm oder zu kalt, mal bekommt es einen starken Grün- oder Lilastich, mal werden **nur** die Hauttöne violett oder **nur** das Gras giftgrün, mal wird die Helligkeit im Gegenlicht stark ins Dunkle gedrückt, mal wird das Bild in ein echtes Kamera-Log-Profil (z. B. Sony S-Log3) umgewandelt und zusätzlich verfärbt — und in einem kleinen Teil der Fälle bleibt das Bild völlig unverändert (Identitäts-Test, damit die KI lernt, bereits gute Bilder in Ruhe zu lassen).
3. Weil jede einzelne Verunstaltung **mathematisch bijektiv** (verlustfrei umkehrbar, ohne Clipping) konstruiert ist, kennen wir die **exakte Umkehrfunktion $F^{-1}$** auf Maschinengenauigkeit.
4. Aus einem einzigen guten Ausgangsfoto lassen sich so **hunderte völlig unterschiedliche, realistische Trainingsbeispiele** erzeugen. Die KI sieht immer nur das verunstaltete Bild und muss die Korrektur-LUT $F^{-1}$ rekonstruieren, die das Bild wieder natürlich und ausgewogen macht.

---

## 3. Was das System in der Praxis beherrscht

- **Globale & selektive Farbkorrektur:** Weißabgleich (warm/kalt), globale Farbstiche (Grün, Magenta, Cyan, Gelb), Split-Toning (unterschiedliche Stiche in Schatten und Lichtern) sowie gezielte Korrektur einzelner Farbbereiche (Hauttöne, Vegetation, Himmel, Wasser, neutrale Straßen/Asphalt).
- **Weltverständnis statt blinder Statistik:** Ein bloßer „Grauwelt“-Algorithmus würde ein Abendbild zerstören oder eine violette Blume grau färben. Durch ein vortrainiertes Vision-Backbone versteht AutoLUT, *was* im Bild zu sehen ist — zum Beispiel ein Gesicht, Gras, Himmel, eine große spiegelnde Wasserfläche oder ein kleiner Waldsee — und ordnet die gemessenen Rohfarben diesen Regionen zu.
- **Belichtungs- & Dynamikrettung:** Rettung stark im Gegenlicht abgesoffener Motive (dunkles Gesicht vor hellem Hintergrund), ausgewaschener Überbelichtungen und flau „zugedrückter“ Kontraste — bei gleichzeitigem Schutz authentischer Nachtaufnahmen (Nacht soll Nacht bleiben!).
- **Kamera-Log-Wiederherstellung:** Offizielle Profile (**Sony S-Log3**, **ARRI LogC3**, **Panasonic V-Log**, **Canon Log 2**, **Fujifilm F-Log2**) sowie kontinuierlich variierte, erfundene Log-Kurven — sowohl pur als auch in Kombination mit beliebigen Farbstichen.
- **Kontinuierliche Teiltransparenz (RGBA) & Zwei-Pass-Workflow:**
  - Vollständig transparente Pixel (`alpha = 0`) haben **mathematisch exakt 0,0 Einfluss** auf die berechnete LUT — selbst wenn der ausgeblendete Hintergrund extrem grellgrün oder fehlbelichtet ist.
  - Halbtransparente Bereiche (`0 < alpha < 1`) fließen gezielt gewichtet als Orientierung ein.
  - **Zwei-Pass-Verfahren mit einer recycelten Vordergrund-Maske:**
    - *Pass 1 (Vordergrund-Fokus):* `Vordergrund 100 % / Hintergrund 20 %` → optimale Helligkeit und Hauttöne fürs Hauptmotiv bei leichter Orientierung an der Umgebung.
    - *Pass 2 (Hintergrund mit Harmonisierung):* `Hintergrund 100 % / Vordergrund 60 %` → korrigiert den Hintergrund eigenständig (z. B. bei starkem Helligkeitsunterschied), orientiert sich aber farblich am Vordergrund, sodass das zusammengefügte Gesamtbild nahtlos natürlich wirkt.

---

# Teil II — Datenbasis & synthetische Trainings-/Testdaten

## 4. Woher die Ausgangsbilder stammen (Qualität & Kuratierung)

Für ein kommerziell uneingeschränkt nutzbares Modell war oberstes Gebot: **Keine akademischen Non-Commercial-Datensätze** (wie *MIT-Adobe FiveK* oder *RAISE*) und keine rechtlich eingeschränkten Stock-Quellen (wie *Unsplash*). Sämtliche **19.579 kuratierten Fotos** stammen zu **100 % aus CC0-1.0-Public-Domain-Quellen** (hauptsächlich *Spawning/megalith-cc0*, ergänzt um *KoalaAI/StockImages-CC0* und menschlich kuratierte CC0-Qualitätsbilder von *Wikimedia Commons*).

### Qualitätsfilterung & Kamera-Priorisierung
In einer frühen Bestandsaufnahme fiel auf, dass frei gemischte Bildsammlungen viele komprimierte Smartphone-Schnappschüsse enthalten. Deshalb wurde die Datenbasis gezielt mit einer automatisierten **EXIF- und Bildqualitäts-Pipeline** ausgebaut:

- **EXIF-Verifikation:** Echte DSLR-, System- und Mittelformatkameras (u. a. Canon EOS 500D/600D/5D Mark II & III/6D/7D/RP, Nikon D750/D850/D810/D7100/D3200, Fujifilm X-T1, Sony RX10M4) mit mindestens `12 MP`, klassischem `3:2`-Format und niedrigem Rauschen (`ISO <= 1600`).
- **Optische Qualitätsprüfung:** Mindestschärfe (Laplace-Varianz), Ausschluss bereits stark geclippter Lichter/Tiefen und Ausschluss von Bildern mit vorhandenem extremem Filmlook oder starkem Farbstich — schließlich soll die KI *neutrale, saubere* Referenzfarben lernen.

### Ausgewogene Motiv-Zusammensetzung (`17.599` Trainingsbilder + `1.980` strikt getrennte Validierungs-/Testbilder)

| Daten-Segment | Anzahl gesamt | Zweck & Besonderheit |
| :--- | ---: | :--- |
| **EXIF-verifizierte Profi-Kameras (Train)** | **13.537** | Kernfundament aus DSLR-/Systemkamera-Aufnahmen (übergewichtet beim Training) |
| **Saubere Stock-/DSLR-Bilder (Train)** | 1.857 | Breite Motivvielfalt über Alltag, Objekte und Innenräume |
| **Ältere Kompakt-/Alltagsbilder (Train)** | 2.205 | Bewusst erhalten, aber im Training stark heruntergewichtet |
| **Solo-DSLR-Porträts (davon enthalten)** | **1.729** | `1.569` Train + `80` Val + `80` Test; offline per Gesichtserkennung auf **genau eine** prominent fotografierte Person geprüft |
| **Authentische Nacht-/Dämmerungsbilder** | **1.200** | `960` Train + `120` Val + `120` Test — damit Nachtstimmung erhalten bleibt |
| **Bokeh- & Lichtpunkt-Aufnahmen** | **600** | `520` Train + `40` Val + `40` Test (`245` mit Bokeh-Lichtkreisen, plus `972` Solo-Porträts mit Bokeh) |
| **Tageslicht-Erweiterung (Natur/Wasser/Stadt)** | **5.200** | Breite Abdeckung von Himmel, Grün, Wasserflächen, Straßen/Asphalt, Tieren und Architektur |
| **Schnee-Aufnahmen** | **600** | Bewusst **kein** Schwerpunkt (~**3,4 %** der Trainingsdaten) |

### Hautton-Balance über die ITA°-Skala
Weil Hauttöne visuell am empfindlichsten auf Farbfehler reagieren, wurden die `1.729` Solo-Porträts objektiv nach dem **Individual Typology Angle (ITA°)** im CIELAB-Raum ausbalanciert — über alle Ethnien hinweg, mit leichtem europäischem Schwerpunkt:

- **Hell / europäisch (`light_euro`):** `760` Bilder (**44,0 %**)
- **Mittelhell (`intermediate`):** `276` Bilder (**16,0 %**)
- **Gebräunt / mittel (`tan_medium`):** `333` Bilder (**19,3 %**)
- **Braun / tief (`brown_deep`):** `360` Bilder (**20,8 %**)

### Einmalig berechnete, recycelte Vordergrund-Masken
Für **11.953 Bilder** (`11.316` im Training — rund **`64,3 %`** der Trainingsbilder — plus `637` in den Profi-, Porträt-, Bokeh- und Nacht-Testsets) wurde offline einmalig eine weiche Vordergrund-Segmentierungsmaske erzeugt und abgespeichert. Dieselbe Maske wird für alle nachfolgenden Teiltransparenz- und Zwei-Pass-Trainingsschritte wiederverwendet — das spart Rechenzeit und garantiert konsistente Trennkanten.

---

## 5. Wie Trainings- und Testdaten erzeugt werden (Null Clipping, 100 % reversibel)

> **Vertiefung / Deep Dive:** Dieser Abschnitt zeigt genau, wie sichergestellt wird, dass keine Trainings-LUT jemals Details zerstört, zwei Farben auf denselben Wert abbildet oder doppelt vorkommt.

Jede synthetische Degradation $F_\theta : [0,1]^3 \to [0,1]^3$ ist eine Verkettung dreier **streng bijektiver (glatt umkehrbarer)** mathematischer Abbildungen:

### Baustein A: Möbius-1D-Transformation
Für glatte Helligkeits-, Belichtungs- und Sättigungsverschiebungen ohne jegliches Ausbrennen an den Rändern:
$$M_\alpha(u) = \frac{u}{\alpha + (1-\alpha)u}, \qquad M_\alpha^{-1}(v) = \frac{\alpha v}{1 - (1-\alpha)v}, \qquad \alpha > 0$$
Eigenschaften: $M_\alpha(0) = 0$, $M_\alpha(1) = 1$, Ableitung überall strikt positiv → kein Clipping möglich.

### Baustein B: Rational Quadratic Splines (RQS, pro Farbkanal)
Nach *Durkan et al. (NeurIPS 2019)* wird das Intervall $[0,1]$ durch streng wachsende Stützstellen $(x_k, y_k)$ und positive Ableitungen $d_k \in [0.25, 3.8]$ in Segmente unterteilt. Im Segment $k$ mit Breite $w = x_{k+1}-x_k$, Höhe $h = y_{k+1}-y_k$, Steigung $s = h/w$ und $\xi = (x-x_k)/w$ gilt:
$$g_k(\xi) = y_k + \frac{h \left(s\xi^2 + d_k \xi(1-\xi)\right)}{s + (d_{k+1} + d_k - 2s)\xi(1-\xi)}$$
Die Umkehrfunktion $g_k^{-1}(y)$ ergibt sich in **geschlossener Form** über die numerisch stabile Lösung einer quadratischen Gleichung. Damit lassen sich Belichtung, Kontrast, Weißabgleich, globale Farbstiche und Schatten/Mitten/Lichter-Split-Toning vollkommen frei und dennoch exakt invertierbar erzeugen.

### Baustein C: Würfel-normierte zylindrische Koordinaten $(L, \theta, \rho)$
Für **selektive Farbkorrekturen** (z. B. *nur* Hauttöne ins Violette ziehen oder *nur* Gras übersättigen, ohne andere Farben zu verfälschen) wird jeder RGB-Punkt $c \in [0,1]^3$ in ein eigenes Koordinatensystem überführt:
- **Luminanz** $L = w \cdot c$ mit Rec.709-Gewichten $w = (0.2126, 0.7152, 0.0722)$
- **Orthonormalbasis** $(e_1, e_2) \perp w$ in der Farbton-Ebene → Winkel $\theta \in [-\pi, \pi)$ und Abstand $r$ von der Grauachse
- **Exakter Strahl-zu-Würfelrand-Abstand** $r_{\max}(L, \theta)$ → normierte Sättigung $\rho = r / r_{\max}(L, \theta) \in [0,1]$

Darauf wirken drei streng invertierbare Stufen:
1. **Selektive periodische Farbton-Verzerrung** $\theta' = h(\theta; L)$ mit garantierter Minimalableitung $\partial_\theta h \ge 0.35 > 0$ (exakte Newton-Raphson-Umkehrung auf Maschinengenauigkeit).
2. **Würfelrand-schützende Sättigungsverzerrung** $\rho' = M_{\beta(L', \theta')}(\rho)$: erlaubt kräftige Sättigungserhöhungen, staucht aber glatt vor dem RGB-Würfelrand $\rho = 1$ — Farben können niemals überlaufen.
3. **Farbton-selektive Helligkeit** $L'' = M_{\gamma(\theta', \rho')}(L')$ mit quadratischer Dämpfung nahe der Grauachse ($\rho \to 0$), sodass Neutralgrau niemals farbig kippt.

### Per-Image-Guard & Einmaligkeit jeder LUT
Bevor ein Trainings- oder Testpaar akzeptiert wird, prüft ein **bildspezifischer Wächter (Per-Image Guard)** das konkrete Ausgangsbild:
- **0,0 % neu ausgebrannte Lichter** (`> 0.995` aus ursprünglich `< 0.985`)
- **0,0 % neu abgesoffene Tiefen** (`< 0.005` aus ursprünglich `> 0.015`)
- **Quantisierungs-Reversibilität:** Selbst nach 8-Bit-Speicherung (Standardfotos: `PSNR >= 35,5 dB`) bzw. 10-Bit-Speicherung (Log-Material: `PSNR >= 46 dB`) muss das Original per Umkehr-LUT wieder sauber herstellbar sein.
- Verstößt eine zufällige Kurve gegen einen Grenzwert, wird ihre Stärke automatisch sanft abgeschwächt (`× 0.72`), bis alle Grenzen eingehalten sind.
- Jeder Aufruf verwendet eine eindeutige **128-Bit-Seed-Sequenz** — keine zwei nicht-leeren Trainings-LUTs sind jemals identisch.

### Konstruktion der Testdaten (Strikt ungesehen!)
Alle Testsuiten verwenden **vollständig vom Training getrennte Bilder** (keine Datenüberschneidung!) und feste, reproduzierbare Seeds. Zu jedem Testbild existieren:
1. das verunstaltete Eingabebild,
2. die **mathematisch exakte Oracle-Ziel-LUT (`65³`)** (als theoretisches Optimum — typischerweise `53–76 dB` PSNR),
3. das saubere Originalbild als Referenz.

---

## 6. Besondere Szenarien: Kamera-Log, Gegenlicht, Teiltransparenz & Zwei-Pass

- **Echte & erfundene Kamera-Log-Kurven:** Offizielle Formeln für **Sony S-Log3** (S-Gamut3.Cine), **ARRI LogC3 EI 800** (AWG3), **Panasonic V-Log** (V-Gamut), **Canon Log 2 v1.2** (Cinema Gamut) und **Fujifilm F-Log2** (F-Gamut) wurden mathematisch gegen `colour-science` auf `< 10⁻¹²` verifiziert. Zusätzlich generiert das System kontinuierlich variierte $C^1$-glatte Log-Kurven. Alle Log-Stufen treten sowohl rein als auch kombiniert mit zufälligen Farbstichen auf; das Lernziel ist stets die **kombinierte exakte Inverse**.
- **Ausbalancierte Trainings-Mischung:**
  - `5 %` unveränderte Identitäts-Bilder (inkl. echter Nachtaufnahmen!)
  - `12 %` subtile Korrekturen · `26 %` typische Alltagsfehler · `12 %` realistisch korrelierte Nuancen (symmetrische Belichtungsvariation, feine Kanal-Verschiebungen ohne unnatürliche Farbdrehung)
  - `8 %` starke Belichtungs-Extreme (`60 %` Gegenlicht / dunkel gestauchter Vordergrund, `40 %` ausgewaschene Überbelichtung)
  - `13 %` flau „zugedrückte“ Dynamik mit starkem Farbstich · `13 %` extreme Farbstiche & selektive Ausreißer
  - `5 %` reine Log-Profile · `6 %` Log-Profile + Farbstich
- **Vier Trainings-Modi für Transparenz & Zwei-Pass (`68 / 8 / 13 / 11 %`):**
  - `68 %` reguläre opake RGB-Bilder
  - `8 %` harte Teilmaskierung (`alpha = 0` im feindlich anders verfärbten Hintergrund → trainiert strikte Unabhängigkeit von ausgeblendeten Pixeln)
  - `13 %` Vordergrund-Fokus (`FG 100 % / BG 20 %`) bei gemischten Helligkeitsunterschieden (`uniform`, `mild`, `moderate`, `strong`) und sanfteren relativen Farbnuancen zwischen Vorder- und Hintergrund
  - `11 %` Hintergrund-Harmonisierung (`BG 100 % / FG 60 %`) — lehrt das Netz, den Hintergrund eigenständig zu belichten, sich farblich aber am zu 60 % sichtbaren Vordergrund zu orientieren.

---

# Teil III — Architektur & Funktionsweise (Vom Überblick bis Deep Dive)

## 7. Die vier Entwicklungsstufen im Überblick

AutoLUT wurde schrittweise ausgebaut und auf jeder Stufe objektiv gegen alle vorherigen Stände gemessen:

| Stufe | Bezeichnung | Parameter | Kern-Fortschritt |
| :--- | :--- | ---: | :--- |
| **Stufe 1** | **Kompakte Basis-Architektur** | 6,6 Mio. | Eigenständiges Faltungsnetz (*From Scratch*) mit separabler `1D + 3D`-LUT und `762`-dim Farbstatistik. Sehr schnell, aber noch begrenztes Objektverständnis. |
| **Stufe 2** | **Semantisches Vision-Modell** | 26,3 Mio. | Integration eines vortrainierten Vision-Transformers (**DINOv2-Small**, Apache-2.0) mit 16 gelernten *semantischen Farb-Sonden* und Zero-Floor-LUT-Verlust. Deutlicher Qualitätssprung auf echten Kamerabildern und bei selektiven Korrekturen. |
| **Stufe 3** | **Robustheits-Erweiterung** | 26,3 Mio. | Gezieltes Weitertraining auf extremen Farbstichen, flau zugedrückten Kontrasten und selektiven Farb-Ausreißern (+4,7 dB im Extrem-Stresstest). |
| **Stufe 4** *(aktuell)* | **Alpha-fähige Dual-Scale-Architektur** | 26,3 Mio. + 93,6 Mio. | Erweiterung um kontinuierliche **RGBA-Teiltransparenz (Zero Leakage)**, räumliche Geometrie-Sonden (`Fläche, x, y`), Hautton-/Gegenlicht-/Nacht-/Bokeh-Datenbasis sowie **Kombination aus Effizienz-Modell (`51 MB`) und Detail-Modell (`179 MB`)** im 3D-LUT-Raum. |

---

## 8. Architektur-Deep-Dive: Semantik, Raumgeometrie, Farbstatistik & 1D+3D-LUT

> **Nerd-Detail:** Exakter Datenfluss im neuronalen Netz (`AlphaSemanticColorLUTNet`).

Ein grundlegender Designfehler klassischer Bildklassifikatoren für Farbkorrektur ist **Instance Normalization** oder globale Farb-Normalisierung vor der Farbmessung: Sie würde Weißabgleichsfehler und Log-Flauheit schlicht auslöschen. AutoLUT trennt deshalb streng zwischen **semantischer Erkennung** und **unnormalisierter Farbmessung**:

```text
Eingabebild RGB(A) (beliebige Größe, Proxy <= 1000 px)
   │
   ├──► [Zweig A: Semantik (224×224)]
   │       • Alpha-sicheres Komposit: vis_rgb = rgb * alpha + 0.5 * (1 - alpha)
   │       • ImageNet-Normalisierung NUR für DINOv2 (16×16 = 256 Patch-Tokens + CLS)
   │       • Detail-Modell: DINOv2-Base (dim=768) | Effizienz-Modell: DINOv2-Small (dim=384)
   │
   ├──► [Zweig B: Unnormalisierte Patch-Farben (16×16 Patches à 14×14 px)]
   │       • 16 rohe, alpha-gewichtete Farbwerte je Patch:
   │         mean_RGB(3), std_RGB(3), mean_OKLab(3), chroma_mean/max(2),
   │         luma_min/max(2), opp_RG(1), opp_BY(1), alpha_mean(1)
   │       • K Semantische Farb-Sonden (K=24 Detail / K=16 Effizienz):
   │         Attention über Patch-Tokens + log(alpha)-Bias -> poolt Rohfarben,
   │         Kontext (64-dim) sowie Raumgeometrie: Fläche, Schwerpunkt (cx, cy) & Präsenz!
   │
   └──► [Zweig C: Hochauflösender globaler Farbdeskriptor (762-dim, <= 1000 px)]
           • 4×32 = 128 Histogramm-Bins (R, G, B, Luma)
           • 4×11 =  44 CDF-Quantile (1%, 5%, 10%, 20%, 35%, 50%, 65%, 80%, 90%, 95%, 99%)
           • 12×4 =  48 Farbton-Sektor-Statistiken (Anteil, Chroma-Mittel/P90, Luma)
           • 3×10 =  30 Tonwertzonen-Momente (Tiefen <0.33, Mitten, Lichter >0.67: Mittel/Std)
           • 8×8×8 = 512 sqrt-komprimierte 3D-RGB-Belegungsdichte
           │
           ▼
   [Fusion-MLP] → Latent-Vektor z (640-dim Detail / 512-dim Effizienz)
           │
           ├──► [Kopf 1: Streng monotone 1D-LUT (3 × 256)]
           │       Belichtung, Kontrast, Weißabgleich & steile Kamera-Log-Kurven
           │
           └──► [Kopf 2: Residual-3D-LUT (33 × 33 × 33)]
                   Identity + Basis-LUTs (17³ & 33³) + 3D-Conv-Decoder (4³→9³→17³→33³)
                   Selektive Farbmischung, Hauttöne, Vegetation, Gamut-Entzerrung
           │
           ▼
   [Analytische Komposition] → 1D ∘ 3D in eine einzelne 33³- oder 65³-Adobe-.cube-LUT
```

### Warum Raumgeometrie (`area`, `cx`, `cy`) in den Sonden wichtig ist
Jede der `K` semantischen Sonden berechnet über ihre Aufmerksamkeitsverteilung nicht nur *welche Farbe* eine Region hat, sondern auch **wie groß** sie im Bild ist (`reg_area`) und **wo** sie liegt (`reg_cx`, `reg_cy`). Dadurch kann das Netz kontextabhängige Naturgesetze abbilden — etwa dass eine große Wasserfläche typischerweise den blauen Himmel spiegelt, während ein kleiner See im unteren/mittleren Bildbereich eher das Grün der dahinterliegenden Bäume reflektiert.

### Garantiert monotone 1D-LUT & exakte Identitäts-Initialisierung
- **1D-LUT (`3 × 256`):** Der Kopf sagt `255` Logits je Farbkanal vorher. Die Schrittweiten werden streng positiv konstruiert:
  $$\Delta_i = \frac{0.005}{255} + 0.995 \cdot \operatorname{softmax}(o)_i, \qquad \text{LUT}_{1\text{D}}[k] = \sum_{i=1}^{k} \Delta_i$$
  Damit sind $0 \mapsto 0$, $1 \mapsto 1$ und strikte Monotonie architektonisch garantiert — die 1D-Stufe kann niemals umkippen oder Solarisations-Artefakte erzeugen.
- **3D-LUT (`33³`):** Kombination aus `32 × 17³` + `16 × 33³` gelernten Basis-LUTs (Effizienz-Modell: `24 × 17³` + `12 × 33³`) plus einem mehrstufigen 3D-Faltungsdecoder (`4³ → 9³ → 17³ → 33³`, Kanalbreiten `36→28→20` bzw. `28→24→16`). Alle Ausgabe-Schichten starten mit Null-Gewichten, sodass das Netz zu Trainingsbeginn **exakt die Identitäts-LUT** ausgibt.
- **Keine Custom-CUDA-Ops:** Alle Operationen (`Linear`, `LayerNorm`, `SiLU`, `Softmax`, `Conv3d`, trilineares `Upsample`) sind 100 % standardkonform für ONNX Runtime und Apple CoreML/ANE.

---

## 9. Mathematik der exakten Transparenz-Invarianz (Zero Leakage)

Eine zentrale Anforderung war: Wenn ein Bildteil per Alpha-Kanal ausgeblendet ist (`alpha = 0`), darf der Inhalt dieser ausgeblendeten Pixel **keinerlei Einfluss** auf die berechnete LUT haben — nicht einmal im Bereich von $10^{-6}$. Das wird an **vier Stellen gleichzeitig** erzwungen:

1. **Premultiplied-Alpha-Skalierung:** Beim Herunterskalieren auf den `1000 px`-Proxy und auf `224 × 224` wird immer im vormultiplizierten Raum skaliert:
   $$c_{\text{out}} = \frac{\operatorname{resize}(c \cdot \alpha)}{\max(\operatorname{resize}(\alpha), 10^{-5})} \quad \text{für } \operatorname{resize}(\alpha) > 10^{-5}, \text{ sonst } 0$$
   Ausgeblendete Randpixel (`alpha = 0`) bluten beim Resizing niemals in sichtbare Kanten hinein.
2. **Alpha-sichere DINOv2-Eingabe:** Das Vision-Backbone erhält $\text{vis\_rgb} = c \cdot \alpha + 0.5 \cdot (1 - \alpha)$. Transparente Bereiche sind exakt neutrales Mittelgrau — unabhängig davon, welche RGB-Werte ursprünglich im Hintergrund standen.
3. **Alpha-gewichtete Patch- & Global-Statistiken:** Sowohl die `16`-dim Rohfarbwerte je Patch als auch alle `762` globalen Histogramm-, Quantil-, Farbton-, Zonen- und 3D-Belegungswerte nutzen $\alpha$ direkt als Pixelgewicht (`0.0` bei Transparenz).
4. **Kontinuierlicher `log(alpha)`-Attention-Bias + Hartmaskierung:** In den semantischen Sonden werden die Aufmerksamkeits-Logits für Patch $n$ mit mittlerer Deckkraft $\bar{\alpha}_n$ gewichtet:
   $$\tilde{\ell}_{k,n} = \ell_{k,n} + \ln(\max(\bar{\alpha}_n, 10^{-4})) - 30 \cdot \mathbb{I}[\bar{\alpha}_n \le 10^{-3}]$$
   Anschließend wird der Softmax explizit mit $\mathbb{I}[\bar{\alpha}_n > 10^{-3}]$ multipliziert und renormiert.

**Verifiziertes Ergebnis:** Sowohl in PyTorch-Unit-Tests als auch im exportierten **FP16-ONNX-Modell** liegt die maximale Abweichung der ausgegebenen `65³`-LUT bei komplett ausgetauschtem, extrem verfärbtem Hintergrund (`alpha = 0`) bei exakt **`0.000e+00`** (bitgenaue Invarianz).

---

## 10. Das Dual-Scale-Gesamtmodell (Effizienz + Tiefe im 3D-LUT-Raum)

Beim Vergleich der beiden Einzelmodelle zeigte sich eine klare komplementäre Stärke:
- Das **kompakte Effizienz-Modell** (`26,3 Mio.` Parameter, `51,1 MB` FP16, per funktionserhaltendem Net2Wider-Transfer aus Stufe 3 initialisiert) ist schnell, extrem sparsam auf der Apple Neural Engine und besonders stark auf klassischen Profi-Kamera- und Extrem-Farbstich-Szenen.
- Das **tiefe Detail-Modell** (`93,6 Mio.` Parameter, `179,4 MB` FP16, `DINOv2-Base` mit `24` Sonden) löst hochkomplexe Szenen — starkes Gegenlicht, Bokeh-Spitzlichter, schwierige Nachtszenen, Halbtransparenz und Zwei-Pass-Kompositing — deutlich souveräner.

Im Standardmodus kombiniert AutoLUT beide Modelle über eine **konvexe Mischung direkt im komponierten `65³`-3D-LUT-Raum**:
$$\text{LUT}_{\text{gesamt}} = w \cdot \text{LUT}_{\text{Detail}} + (1 - w) \cdot \text{LUT}_{\text{Effizienz}}$$
mit $w = 0.50$ für reguläre RGB-Bilder und $w = 0.75$ für teiltransparente RGBA- und Zwei-Pass-Eingaben. Da jede konvexe Kombination zweier `alpha = 0`-invarianter LUTs selbst wieder exakt `0.000e+00` Leakage besitzt, bleibt die Transparenz-Garantie mathematisch erhalten. Für maximale Geschwindigkeit oder minimale Energieaufnahme lässt sich per Schalter jederzeit auch das `51 MB`-Effizienz-Modell alleine betreiben.

---

# Teil IV — Training & Optimierung (Nerd-Detail)

## 11. Die 8-Komponenten-Verlustfunktion (Loss-Suite)

Ein zentrales Problem beim direkten Trainieren auf `33³`-LUTs (`35.937` Stützstellen) ist, dass ein einzelnes Foto nur einen kleinen Bruchteil des Farbwürfels belegt. Würde man alle leeren Zellen pauschal bestrafen, würde das Modell konservativ zur Identität gezogen. AutoLUT kombiniert deshalb **acht vollständig `alpha`-gewichtete Loss-Terme**:

| Komponente | Gewicht | Aufgabe |
| :--- | ---: | :--- |
| **1. Charbonnier RGB** | `1.00` | Robuste pixelweise Farbtreue im sRGB-Raum ($\sqrt{\Delta^2 + \varepsilon^2}$, $\varepsilon = 10^{-3}$) |
| **2. Perzeptueller OKLab** | `1.50` | Wahrnehmungsgerechter Farbabstand mit **`2,2×` erhöhtem Chroma-Gewicht** `(L: 1.0, a: 2.2, b: 2.2)`, um Farbstiche konsequent zu eliminieren |
| **3. Sättigungs- & Hautton-Fokus** | `0.80` | Zusätzliche Gewichtung $0.15 + 1.0 \cdot \text{Sättigung} + \mathbf{3.2 \cdot \text{Hautton-Maske}}$ im OKLab-Raum (über den gesamten Hauttonbereich von hell bis tiefbraun) |
| **4. OKLab-Momente (Global + 3 Zonen)** | `0.60` | Gleicht globalen Mittelwert/Standardabweichung sowie die 3 Luminanzzonen (Tiefen $L<0.45$, Mitten $0.45\text{–}0.75$, Lichter $>0.75$) ab |
| **5. 8×8 Schwarz-/Weißpunkt-Range** | optional | Differenzierbarer Vergleich von lokal gepooltem Minimal- und Maximalwert gegen flaues Auswaschen |
| **6. Zero-Floor Gamut-Occupancy-LUT** | `0.35` | Direkte Supervision der komponierten `33³`-LUT **nur** dort, wo tatsächlich Bildfarben liegen (`log1p`-Belegung + 3D-Gauß-Blur; unbelegte Würfelzellen erhalten exakt Gewicht **`0.0`**!) |
| **7. 3D-Glattheit (TV + Laplacian)** | `0.03` | Erzwingt glatte, bandfreie Übergänge und saubere Extrapolation auf nicht im Bild vorkommende Farben |
| **8. Monotonie-Hinge** | `0.50` | Bestraft negative Steigungen entlang der R-, G- und B-Achsen der 3D-LUT gegen Farb-Umkippungen |

---

## 12. Trainingsverfahren, Wissenstransfer & Hardware-Effizienz

- **Trainings-Hardware:** Entwickelt und trainiert auf einer einzelnen Consumer-GPU (**NVIDIA RTX 4070, 12 GB VRAM**) mit Mixed Precision (`bf16`/`fp16`), Gradient Accumulation und vollständig auf einer zweiten Festplatte ausgelagerten Daten/Caches.
- **Unterschiedliche Lernraten & selektives Auftauen:** Die unteren Schichten des Vision-Backbones bleiben eingefroren (bewahren allgemeines Weltwissen), während die oberen Transformer-Blöcke mit kleiner Lernrate feinabgestimmt werden und die LUT-Köpfe mit höherer Lernrate konvergieren.
- **Funktionserhaltender Architektur-Transfer (*Net2Wider*):** Beim Ausbau des kompakten Effizienz-Modells von reinem RGB (Stufe 3) auf die alpha-fähige Architektur (Stufe 4) wurden sämtliche bestehenden Gewichte mathematisch exakt in die erweiterten Layer übertragen (verifizierte Start-Parität `< 10⁻⁵`), sodass das Modell sein Wissen über extreme Farbstiche direkt mitnahm und nahtlos um Alpha-Fähigkeit und die neue Datenbasis erweitert wurde.
- **Qualitätssicherung:** Eine automatisierte Test-Suite (**21 von 21 Tests bestanden**) prüft Farbmathematik, Log-Kurven-Inversion, Bijektivität, Per-Image-Guard, LUT-Komposition, FFmpeg-Parität (`max_diff = 0.00392`, entspricht ~1 LSB in 8-Bit), Funktionserhalt beim Transfer sowie bitgenaue `alpha = 0`-Invarianz.

---

# Teil V — Ergebnisse, Einordnung & Extremfälle

## 13. Wie gemessen wird (PSNR, ΔE76, SSIM, LUT-Glattheit)

Um Ergebnisse ehrlich und ohne Schönfärberei zu bewerten, werden stets vier Kennzahlen gemeinsam betrachtet:

- **PSNR (Peak Signal-to-Noise Ratio, in dB — höher ist besser):** Misst die mathematische Gesamtabweichung zum Originalbild. Grobe Orientierung: `< 20 dB` ist sichtbar stark verfälscht; `26–30 dB` ist eine deutliche, gute Wiederherstellung bei schweren Fehlern; `> 32 dB` liegt visuell sehr nah am Original; `> 40 dB` (bei Identitätsbildern) ist für das Auge praktisch nicht vom Original zu unterscheiden.
- **ΔE76 (CIELAB-Farbabstand — niedriger ist besser):** Misst den wahrgenommenen Farbunterschied. `ΔE < 2` ist kaum sichtbar; `ΔE 3–5` entspricht einem sehr guten, natürlichen Farbabgleich; `ΔE > 15–50` sind massive, sofort sichtbare Farbstiche.
- **SSIM (Strukturähnlichkeit, `0` bis `1` — höher ist besser):** Prüft, ob Kontrastverlauf und Bildstruktur sauber erhalten bleiben (`> 0.98` ist sehr hoch).
- **LUT-Regularität (`neg_det`, in % — niedriger ist besser):** Anteil der `33³`-Würfelzellen mit negativer Jacobi-Determinante. Niedrige Werte bedeuten eine besonders glatte, gutmütige LUT ohne lokale Farb-Faltungen (wichtig vor allem bei starker Nachbearbeitung oder 10-Bit-Video).

---

## 14. Benchmarks im Überblick

Alle Werte wurden konsistent über exportierte **`65³`-Adobe-`.cube`-Dateien** auf vollständig ungesehenen Testbildern gemessen:

| Entwicklungsstufe / Modell | Profi-Kamera-Benchmark (`n=251`) PSNR / ΔE / Identität / `neg_det` | Gemischter Alltags-Benchmark (`n=499`) PSNR / ΔE / Identität | Extrem-Stresstest (`n=120`) PSNR / ΔE / SSIM / `neg_det` | Praxis-Härtetest (`n=156` non-ID) / Zwei-Pass vs. 1-Pass / Leakage |
| :--- | ---: | ---: | ---: | ---: |
| **Stufe 1** (Basis-CNN, 6,6M) | — | 31,08 dB / 5,65 / 38,11 | 24,27 dB / 10,53 / — / — | — |
| **Stufe 2** (Semantik-Modell, 26,3M) | **33,18 dB** / **4,53** / 42,32 / **2,41 %** | **31,42 dB** / **5,25** / **40,67** | 24,48 dB / 9,88 / 0,9390 / 0,62 % | — |
| **Stufe 3** (Robustheits-Modell, 26,3M) | 32,77 dB / 4,64 / 39,64 / 6,47 % | 30,78 dB / 5,51 / 37,90 | **29,22 dB** / 6,31 / 0,9766 / 11,66 % | — |
| **Stufe 4 — Detail-Modell** (`179 MB`) | 31,79 dB / 4,80 / **43,65** / 6,20 % | — | 28,08 dB / 6,68 / 0,9749 / 12,72 % | **27,14 dB** / 7,18 · **26,51 vs. 25,44** · `0.0` |
| **Stufe 4 — Effizienz-Modell** (`51 MB`) | 32,44 dB / 4,69 / 41,18 / 6,93 % | 30,33 dB / 5,71 / 39,62 | 28,82 dB / 6,33 / 0,9762 / 13,52 % | 25,81 dB / 8,41 · 23,64 vs. 23,63 · `0.0` |
| **Stufe 4 — Dual-Scale-Gesamtmodell** | **32,48 dB / 4,53 / 42,88 / 5,91 %** | 30,26 dB / 5,61 / 37,89 | 28,86 dB / **6,25** / **0,9779** / **10,55 %** | 27,09 dB / 7,31 · **26,40 vs. 24,92 (+1,48 dB)** · **`0.0`** |

### Einzelergebnisse des Dual-Scale-Gesamtmodells im Praxis-Härtetest (`168` ungesehene Szenen)

| Kategorie | Ausgangs-Fehler (PSNR / ΔE76) | Ergebnis AutoLUT (PSNR / ΔE76) | Gewinn / Besonderheit |
| :--- | ---: | ---: | :--- |
| **Porträts — Hautton-Farbstiche** | 18,20 dB / ΔE 26,8 | **27,80 dB / ΔE 6,95** | `+9,60 dB`; Gesichts-ΔE von **28,8 → 8,1** reduziert |
| **Porträts — Starkes Gegenlicht** | 13,60 dB / ΔE 23,0 | **29,59 dB / ΔE 5,82** | **`+15,99 dB`**; Gesichts-ΔE von **25,4 → 7,2** gerettet |
| **Zwei-Pass (`FG 100/20` + `BG 100/60`)** | 20,06 dB / ΔE 16,5 | **26,40 dB / ΔE 7,50** | **`+1,48 dB` besser als Ein-Pass-LUT** (`24,92 dB / ΔE 8,51`) |
| **Harte Teiltransparenz (`alpha = 0`)** | 19,43 dB / ΔE 18,1 | **26,74 dB / ΔE 7,34** | `+7,31 dB` trotz extrem feindlicher Umgebung; **`0.000e+00` Leakage** |
| **Halbtransparenz-Kontext (`0 < alpha < 1`)** | 19,69 dB / ΔE 21,4 | **25,85 dB / ΔE 8,59** | `+6,16 dB`; weiche Kontext-Orientierung ohne Übersteuern |
| **Gegenlicht / dunkel gestaucht** | 15,09 dB / ΔE 19,1 | **26,73 dB / ΔE 6,80** | **`+11,64 dB`** Schattenrettung ohne Ausbrennen |
| **Überbelichtet / ausgewaschen** | 13,96 dB / ΔE 22,0 | **26,53 dB / ΔE 7,15** | **`+12,57 dB`** Kontrast- und Farb-Rückgewinnung |
| **Realistische korrelierte Nuancen** | 20,94 dB / ΔE 17,2 | **28,04 dB / ΔE 6,44** | `+7,10 dB` bei fein gemischten Kanalverschiebungen |
| **Nacht — Verfärbt** | 20,85 dB / ΔE 20,4 | **27,55 dB / ΔE 8,50** | `+6,70 dB`; Farbstich entfernt, Nachthimmel bleibt dunkel |
| **Nacht — Unverändert (Identität)** | 100,0 dB / ΔE 0,0 | **40,63 dB / ΔE 2,43** | Authentische Nachtstimmung bleibt zuverlässig erhalten |
| **Bokeh & Spitzlicht-Stress** | 16,98 dB / ΔE 19,7 | **24,82 dB / ΔE 9,25** | `+7,84 dB`; Lichtkreise behalten ihre saubere Brillanz |
| **Kamera-Log pur (Profi-Benchmark)** | 16,46 dB / ΔE 15,9 | **32,47 dB / ΔE 3,79** | **`+16,01 dB`** (S-Log3, LogC3, V-Log, C-Log2, F-Log2 & Varianten) |

---

## 15. Extremfälle ehrlich eingeordnet: Warum ein leichter „Touch“ logisch ist

Wenn man sich stark verunstaltete Testbilder — etwa ein komplett orangefarbenes, giftgrünes, stark magentastichiges oder völlig flau zugedrücktes Bild — neben dem Original ansieht, erkennt man zwei Dinge sofort:

1. **Der Fehler schrumpft dramatisch:** Im Extrem-Stresstest sinkt der durchschnittliche Farbabstand von **`ΔE76 = 30,63`** (massiv unbrauchbar) auf **`ΔE76 = 6,25`** (`+11,00 dB` PSNR-Gewinn, `SSIM 0,8709 → 0,9779`, `0,0 %` Clipping). In nahezu allen Fällen entsteht wieder ein stimmiges, neutral wirkendes Foto mit sauberen Hauttönen, natürlichem Himmel und realistischem Grün.
2. **Ein minimaler „Touch“ zum Original ist physikalisch unvermeidbar — und sinnvoll:**
   Ein einzelnes fertiges Foto enthält keine Information darüber, *welche Lichtquelle* am Aufnahmeort tatsächlich herrschte. Ist ein sehr warmes Gebäude bei tiefstehender Sonne aufgenommen worden oder nur mit falschem Weißabgleich? Ist eine kühle, pastellfarbene Blumenszene bewölktes Tageslicht oder ein Cyan-Farbstich? War eine sehr dunkle Schlucht bei Nacht fotografiert oder stark unterbelichtet?
   - **Was die KI tut:** Da das Problem physikalisch mehrdeutig (*ill-posed*) ist, schätzt AutoLUT aus Bildinhalt, Hauttönen, Himmel, Schatten und Farbverteilung die **plausibelste natürliche Lichtsituation**.
   - **Was das für die Bewertung bedeutet:** Ein Rest-Unterschied von `ΔE ≈ 5–8` in einem Extremfall bedeutet meist nicht, dass das Bild „falsch“ aussieht — sondern oft, dass die KI eine minimal wärmere, kühlere oder hellere, aber in sich völlig stimmige Lichtinterpretation gewählt hat als der ursprüngliche Kameramoment.

### Transparente Einordnung bekannter Grenzen
- **Extrem-Stresstest vs. reine Spezialisierung:** Im reinen PSNR-Mittel liegt das Dual-Scale-Gesamtmodell minimal (`-0,37 dB`) hinter dem rein auf Extrem-RGB spezialisierten Modell der Stufe 3 (`28,86` vs. `29,22 dB`, am deutlichsten bei starken Cyan-Stichen auf kühlen Motiven), übertrifft dieses jedoch beim wahrgenommenen **Farbabstand (`ΔE76 = 6,25` vs. `6,31`)**, bei der **Strukturähnlichkeit (`SSIM 0,9779` vs. `0,9766`)** und bei der **LUT-Glattheit (`neg_det 10,55 %` vs. `11,66 %`)** — und beherrscht zusätzlich Alpha-Transparenz, Zwei-Pass, Nachtschutz und Gegenlicht-Porträts.
- **Gemischter Alltags-Benchmark (`30,26 dB`):** Auf älteren, teils nebligen oder kontrastarmen Kompakt-/Smartphone-Bildern neigt Stufe 4 eher dazu, flaue Originale leicht aufzufrischen (Identität `37,89 dB`), während es auf echten Profi-Kameras nahezu unverändert bleibt (`42,88 dB / ΔE 1,69`).
- **Einzelne visuelle Randfälle:** Bei extrem dunklen, stark flau zugedrückten Nacht-Landschaften ohne klare Lichtquellen sowie bei extrem hellen, kontrastarmen Zwei-Pass-Szenen (sehr helles Motiv vor blassem Gras) kann noch eine leichte Über-Aufhellung auftreten.

---

# Teil VI — Produktivbetrieb, Apple Silicon & Einbindung

## 16. Laufzeit, Modellgrößen & Einbindung in eigene Programme

AutoLUT läuft im Produktivbetrieb **komplett ohne PyTorch** auf Basis von **ONNX Runtime** (auf Apple Silicon M1–M4 hardwarebeschleunigt über den `CoreMLExecutionProvider` für **Apple Neural Engine + GPU** mit automatischem CPU-Fallback; optional lassen sich am Mac auch native CoreML-`.mlpackage`-Dateien erstellen).

| Modell | ONNX FP32 | ONNX FP16 | Max. Abweichung FP16 vs. Referenz | Latenz CPU (x86) | Latenz GPU (RTX 4070) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Effizienz-Modell** (`DINOv2-Small`) | 101,99 MB | **51,12 MB** | `0.000378` | 72,5 ms | 12,7 ms |
| **Detail-Modell** (`DINOv2-Base`) | 358,63 MB | **179,44 MB** | `0.000274` | 205,5 ms | 15,1 ms |

### Exakte Modell-Schnittstelle (für native Einbindung in Swift, C++, C#, Rust oder Python)
Jedes exportierte ONNX- oder CoreML-Modell besitzt exakt dieselbe klare Tensor-Signatur:

- **Eingaben:**
  - `rgba_224`: `float32[1, 4, 224, 224]` — Werte in `[0, 1]`, premultiplied-skaliert (`alpha = 1.0` bei regulären RGB-Bildern)
  - `stats_762`: `float32[1, 762]` — der alpha-gewichtete Farbdeskriptor vom Proxy (`<= 1000 px`)
- **Ausgaben:**
  - `lut_1d`: `float32[1, 3, 256]` — streng monotone 1D-Vorstufen-Kurve je Farbkanal
  - `lut_3d`: `float32[1, 3, 33, 33, 33]` — nachgeschaltete 3D-Farbtabelle (Achsenordnung `C, B, G, R` bzw. nach Transposition `B, G, R, C`)
- **Nachbearbeitung:** Analytische Komposition `1D → 3D` auf ein `33³`- oder `65³`-Gitter (im Dual-Scale-Modus anschließend konvexe Mischung beider Gitter) und Export als Standard-Adobe-`.cube` oder direkte trilineare Anwendung auf das Originalbild/Video.

Die vollständige, kompakte Referenz-Implementierung für Vorverarbeitung (`stats_762` + Premultiplied-Resize), Komposition, `.cube`-Export und 16-Bit-Bildspeicherung liegt im Auslieferungspaket in `autolut_mac_core.py` (348 Zeilen reines NumPy/OpenCV) sowie in `run_autolut_mac.py` (fertiges CLI & importierbare Klasse `MacAutoLUTRunner`).

---

# Teil VII — Lizenzen, Herkunft & eigene Lizenzierung

## 17. Vollständiges Lizenz- und Herkunfts-Audit

Sämtliche Bausteine von AutoLUT wurden von Anfang an gezielt nach **kommerzieller Rechtssicherheit** ausgewählt (keine GPL-/AGPL-Copyleft-Abhängigkeiten, keine Non-Commercial-Datensätze):

| Kategorie | Komponente | Lizenz | Mit ausgeliefert? | Hinweis für Weitergabe |
| :--- | :--- | :--- | :--- | :--- |
| **Trainingsdaten** | *Spawning/megalith-cc0*, *KoalaAI/StockImages-CC0*, *Wikimedia Commons (CC0)* (`19.579` Bilder) | **CC0 1.0 Universal** (Public Domain) | Nein (nur trainierte Gewichte) | Keine Pflichten, weltweit kommerziell frei |
| **Vision-Backbone** | **Meta AI `DINOv2`** (`Small` & `Base`) via `timm` | **Apache-2.0** | **Ja** (in den Gewichten enthalten) | Apache-2.0-Copyright-Hinweis in `THIRD_PARTY_NOTICES.txt` beilegen |
| **Eigener Code & LUT-Köpfe** | AutoLUT-Architektur, Sonden, LUT-Köpfe, Vor-/Nachverarbeitung, trainierte Gesamtgewichte | **Eigene Lizenz des Urhebers** | **Ja** | Siehe Abschnitt 18 & `LICENSE_TEMPLATE.md` |
| **Laufzeit (Inferenz)** | `ONNX Runtime` (MIT), `OpenCV` (Apache-2.0), `NumPy` (BSD-3-Clause) | **MIT / Apache-2.0 / BSD-3** | Als Laufzeit-Abhängigkeit | Permissive Open-Source-Lizenzen; in `THIRD_PARTY_NOTICES.txt` dokumentiert |
| **Offline-Kuration** | `YuNet` (Gesichtsfilter, **MIT**), `DeepLabV3-ResNet50` (Masken, **BSD-3-Clause**) | **MIT / BSD-3-Clause** | **Nein** (nur offline bei Datenaufbereitung) | Nicht Teil des Modells oder Pakets |
| **Training (nur PC)** | `PyTorch`, `colour-science`, `SciPy`, `Pillow`, `PyYAML` | **BSD-3 / MIT / Apache-2.0** | **Nein** | Nur für erneutes Training oder optionalen CoreML-Export nötig |

### Bewusst ausgeschlossene Quellen (nicht verwendet)
- *MIT-Adobe FiveK* & *RAISE* (nur nicht-kommerzielle Forschung)
- *Unsplash Dataset* (Nutzungsbedingungen schränken kommerzielles ML-Training/Weitergabe ein)
- *DINOv3* (restriktivere Custom-Lizenz — stattdessen explizit **`DINOv2` unter Apache-2.0**)

---

## 18. Vorbereitung für die eigene Lizenz (Sichtbare Urhebernennung & Weiterentwicklung)

> **Wichtiger Hinweis:** Die folgende Erläuterung und die beiliegende Datei `LICENSE_TEMPLATE.md` sind eine sorgfältig ausgearbeitete, praxistaugliche Strukturvorlage zur Vorbereitung deiner eigenen Lizenz — sie ersetzen im Streitfall oder vor einer großen kommerziellen Veröffentlichung keine förmliche anwaltliche Prüfung.

### Warum nicht einfach eine Standard-Creative-Commons-Lizenz?
Creative Commons (z. B. *CC BY-ND* oder *CC BY-SA*) wurde für Texte, Fotos und Musik entworfen — die Creative-Commons-Organisation selbst rät ausdrücklich davon ab, CC-Lizenzen für **Software-Code oder ML-Pipelines** einzusetzen. Zudem deckt Standard-CC eine für dich zentrale Bedingung nicht präzise genug ab:

- Bei Standard-CC reicht es oft aus, den Namen irgendwo im Impressum oder in einer versteckten Textdatei zu nennen.
- **Deine gezielte Anforderung ist stärker und klarer:** Der Endanwender, der den Algorithmus tatsächlich ausführt, muss deinen Namen **sichtbar direkt an der Stelle der Ausführung** sehen (z. B. in der Bedienoberfläche neben dem Auto-Korrektur-Button/Dialog, im Plugin-Panel, in der Web-App, in der CLI-Ausgabe oder im Export-Hinweis).

### Wie deine eigene Lizenz sauber mit Apache-2.0 (`DINOv2`) zusammenspielt
- Die Apache-2.0-Lizenz ist **permissiv** (kein Copyleft). Sie erlaubt ausdrücklich, darauf aufbauende eigene Software, neue Architekturschichten und neu trainierte Modellgewichte unter einer **eigenen, strengeren Lizenz** (kommerziell, mit sichtbarer UI-Namensnennungspflicht und Kontrolle über Weiterentwicklungen) zu veröffentlichen — solange die beiliegende **`THIRD_PARTY_NOTICES.txt`** mit den Apache-2.0-Hinweisen für Meta AI (`DINOv2`) und `timm` mitgegeben wird.

### Die Kernpunkte der vorbereiteten `LICENSE_TEMPLATE.md`
1. **Freie private & kommerzielle Nutzung:** Jeder darf AutoLUT privat und kommerziell in eigenen Programmen, Plugins, Apps oder Diensten einsetzen und ausführen — ohne Lizenzgebühr.
2. **Sichtbare Urhebernennung am Ausführungsort (Kernbedingung):** Überall dort, wo ein Endanwender den Algorithmus auslöst oder nutzt, muss der Urheber klar lesbar und sichtbar genannt werden (nicht versteckt in Untermenüs oder reinen Textdateien). In `LICENSE_TEMPLATE.md` ist dies für Desktop-Apps, Web-Apps, Plugins, CLI-Tools und Dienste konkret ausformuliert.
3. **Weiterentwicklungen & Derivate (zwei vorbereitete Varianten):**
   - **Standard-Fassung (Variante A — Weiterentwicklungen erstmal nicht ohne Zustimmung, aber offen nach Absprache):** Eigene Änderungen am Algorithmus, Finetuning oder Weitertrainieren der Gewichte sind ohne vorherige schriftliche Einwilligung zunächst nicht gestattet. Gleichzeitig enthält die Lizenz eine ausdrückliche Öffnungsklausel: Der Urheber ist offen für Weiterentwicklungen nach Rücksprache, sofern die sichtbare Namensnennung am Ausführungsort und diese Lizenz unverändert weitergegeben werden.
   - **Alternative Klausel (Variante B — Direkt erlaubte Weiterentwicklung mit Share-Alike):** Falls du Weiterentwicklungen später pauschal ohne vorherige Anfrage erlauben möchtest, kannst du Abschnitt 4 einfach gegen die beiliegende Alternativklausel austauschen (erlaubt Weiterentwicklungen direkt, verpflichtet aber zwingend zur Beibehaltung der sichtbaren Namensnennung am Ausführungsort und zur Weitergabe unter exakt derselben Lizenz).

Die fertige Vorlage liegt direkt neben diesem Whitepaper in **`LICENSE_TEMPLATE.md`**, zusammen mit der auslieferfertigen **`THIRD_PARTY_NOTICES.txt`**. Du musst dort lediglich noch die markierten Platzhalter (`<DEIN NAME / FIRMA>`, `<DEINE WEBSITE / KONTAKT>`, `<JAHR>`) eintragen.
