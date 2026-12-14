# Design fonts (optional, recommended)

Drop the following font files here for full design fidelity; they are
loaded automatically at startup (gui/calibration_style.py):

- Geist        (headings)  - SIL OFL 1.1 - https://github.com/vercel/geist-font
- Inter        (body text) - SIL OFL 1.1 - https://github.com/rsms/inter
- JetBrains Mono (data)    - SIL OFL 1.1 - https://github.com/JetBrains/JetBrainsMono

The sign-in window uses these, bundled here with their licences
(*-OFL.txt), static weights only because Qt 5 cannot select weights from a
variable font:

- Bricolage Grotesque SemiBold, Bold (headings) - SIL OFL 1.1 - https://github.com/ateliertriay/bricolage
- IBM Plex Sans Regular, Medium, SemiBold (text) - SIL OFL 1.1 - https://github.com/IBM/plex

Any .ttf/.otf placed in this folder is registered. Without them the UI
falls back to Segoe UI / Consolas - layout is unaffected.
