# February 2027 GEN4 Group Meeting: General PXRD Model to PIEZO Domain Gap

**Recorded:** 2026-12-13
**Status:** Owner-confirmed presentation outline; meeting provisionally planned for late February 2027, subject to the advisor's schedule.

## Core narrative

Explain the mismatch between a general-purpose PXRD model and the target electroceramics domain through diffraction patterns and material-facing evidence, rather than internal ML diagnostics.

### 1. RRUFF and PIEZO pattern characteristics

Show representative patterns side by side. RRUFF examples tend to have denser and sharper diffraction features, while some PIEZO laboratory scans have fewer, broader and more overlapping features. Use actual examples and do not imply this applies to every sample.

### 2. GEN4 failure mode

Show the measured change in classification accuracy as peak width increases. The controlled broadening diagnostic indicates reduced recognition stability for broad-peak patterns. Relate this to the broader features observed in PIEZO scans, while avoiding the unsupported claim that peak width alone explains the entire RRUFF-to-PIEZO performance gap.

### 3. Next-stage objective

**Build a dedicated simulated database for ferroelectric and piezoelectric materials, then adapt the training objective and evaluation priorities toward crystal-system recognition on the target measured domain.**

Keep encoder drift, cosine similarity, gradients and other internal ML diagnostics out of the main presentation narrative.

## Connection to the final pre-graduation meeting

- **Late February 2027, GEN4:** show representative RRUFF/PIEZO pattern differences, the broad-peak failure mode and the rationale for a dedicated electroceramics database.
- **Late May 2027, provisional GEN4 V3 / PiezoAI:** show the dedicated simulated database, domain adaptation, measured-data evaluation and the resulting PiezoAI system.

## Presentation style

Address materials scientists. Prioritize real diffraction patterns, peak-shape differences, accuracy-versus-broadening plots and the material application. The intended storyline is: general training data differ from target measurements; GEN4 degrades on broad peaks; a dedicated ferroelectric/piezoelectric database and target-oriented adaptation are needed; the resulting system is PiezoAI.
