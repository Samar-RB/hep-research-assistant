"""
Visual design of the web app: colours, fonts and the event-display illustration.

Palette taken from particle-detector event displays:
  ink      #172338  detector drawing lines, all text
  paper    #F5F7FA  background
  panel    #FFFFFF  answer and result surfaces
  track    #A35F00  particle tracks -> buttons, answer bar
  calo     #1F7A74  calorimeter energy -> links, "Cited" marker
  rule     #D9DEE6  thin separators
"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');

:root {
  --ink: #172338;
  --ink-soft: #4A5568;
  --paper: #F5F7FA;
  --panel: #FFFFFF;
  --track: #A35F00;
  --track-dark: #7F4A00;
  --calo: #1F7A74;
  --rule: #D9DEE6;
}

/* ---------- base ---------- */
html, body, [class*="css"], .stApp, .stMarkdown, button, input, label {
  font-family: 'Atkinson Hyperlegible', system-ui, sans-serif;
}
.stApp { background: var(--paper); color: var(--ink); }
.block-container { max-width: 1080px; padding-top: 2.5rem; }

/* hide Streamlit's own deploy button and menu so the page reads as a standalone site,
   but keep the button that opens and closes the sidebar */
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"],
[data-testid="stDecoration"], footer { display: none; }
[data-testid="stHeader"] { background: transparent; }

/* ---------- hero ---------- */
.hero h1 {
  font-size: clamp(2.1rem, 4.2vw, 3.1rem);
  line-height: 1.08;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: var(--ink);
  margin: 0.4rem 0 1rem 0;
  padding: 0;
}
.hero p {
  font-size: 1.12rem;
  line-height: 1.55;
  color: var(--ink-soft);
  max-width: 34em;
}
.event-display { width: 100%; max-width: 300px; display: block; margin-left: auto; }
.event-display .track {
  fill: none; stroke-width: 2.2; stroke-linecap: round;
}
@media (prefers-reduced-motion: no-preference) {
  .event-display .track {
    stroke-dasharray: 260; stroke-dashoffset: 260;
    animation: draw 1.4s cubic-bezier(.3,.7,.3,1) forwards;
  }
  .event-display .deposit { opacity: 0; animation: appear .4s ease-out 1.1s forwards; }
}
@keyframes draw { to { stroke-dashoffset: 0; } }
@keyframes appear { to { opacity: 1; } }

/* ---------- example questions (pills) ---------- */
.examples-label { color: var(--ink-soft); font-size: .95rem; margin: .6rem 0 .3rem 0; }
[class*="st-key-example_"] button {
  background: transparent; border: 1px solid var(--rule); border-radius: 999px;
  color: var(--ink); font-size: .9rem; padding: .3rem .9rem; min-height: 0;
}
[class*="st-key-example_"] button:hover { border-color: var(--track); color: var(--track-dark); }
[class*="st-key-example_"] button p {            /* show the whole question, not "..." */
  white-space: normal; overflow: visible; text-overflow: clip; line-height: 1.3;
}
[class*="st-key-example_"] button { height: 100%; border-radius: 14px; }

/* ---------- question + actions ---------- */
.stTextInput input {
  font-size: 1.1rem; padding: .8rem 1rem; background: var(--panel);
  border: 1.5px solid var(--rule); border-radius: 8px; color: var(--ink);
}
.stTextInput input:focus { border-color: var(--track); box-shadow: none; }
.stButton > button[kind="primary"] {
  background: var(--track); border: 1px solid var(--track); color: #fff; font-weight: 700;
  border-radius: 8px;
}
.stButton > button[kind="primary"]:hover { background: var(--track-dark); border-color: var(--track-dark); }
.stButton > button[kind="secondary"] { border-radius: 8px; border-color: var(--ink); color: var(--ink); font-weight: 700; }
.stButton > button:focus-visible { outline: 3px solid var(--calo); outline-offset: 2px; }

/* ---------- section headings ---------- */
h2.section { font-size: 1.35rem; font-weight: 700; color: var(--ink); margin: 2rem 0 .2rem 0; }
p.section-note { color: var(--ink-soft); margin: 0 0 .8rem 0; font-size: .95rem; }

/* ---------- answer ---------- */
.st-key-answer {
  background: var(--panel); border-left: 4px solid var(--track);
  padding: 1.2rem 1.5rem; border-radius: 0 8px 8px 0;
}
.st-key-answer p, .st-key-answer li {
  font-family: 'Source Serif 4', Georgia, serif; font-size: 1.12rem; line-height: 1.7; color: var(--ink);
  max-width: 42em;
}

/* ---------- source check ---------- */
[class*="st-key-flag-"] {
  background: var(--panel); padding: .7rem 1rem; border-radius: 0 6px 6px 0; margin-bottom: .2rem;
}
[class*="st-key-flag-partly"]      { border-left: 4px solid var(--track); }
[class*="st-key-flag-unsupported"] { border-left: 4px solid #B3261E; }
[class*="st-key-flag-"] p { font-family: 'Source Serif 4', Georgia, serif; max-width: 42em; }

/* ---------- papers ---------- */
.paper { display: grid; grid-template-columns: 2.4rem 1fr; gap: .2rem .6rem;
         padding: 1rem 0; border-top: 1px solid var(--rule); }
.paper:last-child { border-bottom: 1px solid var(--rule); }
.paper .num { color: var(--ink-soft); font-weight: 700; font-size: 1.05rem; padding-top: .1rem; }
.paper .title { font-size: 1.08rem; font-weight: 700; line-height: 1.35; }
.paper .title a { color: var(--ink); text-decoration: none; }
.paper .title a:hover, .paper .title a:focus-visible { color: var(--calo); text-decoration: underline; }
.paper .meta { color: var(--ink-soft); font-size: .92rem; margin-top: .2rem; }
.paper .cited { color: var(--calo); font-weight: 700; margin-left: .5rem; }
.paper details { grid-column: 2; margin-top: .3rem; }
.paper summary { cursor: pointer; color: var(--calo); font-size: .92rem; }
.paper details p { font-family: 'Source Serif 4', Georgia, serif; font-size: 1rem; line-height: 1.65;
                   color: var(--ink); max-width: 46em; margin: .5rem 0 0 0; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: var(--panel); border-right: 1px solid var(--rule); }
[data-testid="stSidebar"] h3 { font-size: 1.05rem; color: var(--ink); }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] li { font-size: .95rem; color: var(--ink-soft); line-height: 1.5; }
</style>
"""

# A simplified collider event display: beam pipe, tracker layers, calorimeter,
# muon system, and curved particle tracks leaving energy deposits.
EVENT_DISPLAY_SVG = """
<svg class="event-display" viewBox="0 0 320 320" role="img"
     aria-label="Drawing of a particle collision: curved tracks leaving the centre of a detector">
  <g fill="none" stroke="#172338">
    <circle cx="160" cy="160" r="10" stroke-width="1.5"/>
    <circle cx="160" cy="160" r="38" stroke-width=".8" opacity=".55"/>
    <circle cx="160" cy="160" r="54" stroke-width=".8" opacity=".55"/>
    <circle cx="160" cy="160" r="70" stroke-width=".8" opacity=".55"/>
    <circle cx="160" cy="160" r="96" stroke-width="1.2" opacity=".8"/>
    <circle cx="160" cy="160" r="122" stroke-width="1.2" opacity=".8"/>
    <circle cx="160" cy="160" r="146" stroke-width="1" stroke-dasharray="3 5" opacity=".6"/>
  </g>
  <g class="tracks">
    <path class="track" stroke="#A35F00" d="M160 160 Q 196 118 214 64"/>
    <path class="track" stroke="#A35F00" d="M160 160 Q 120 142 52 150"/>
    <path class="track" stroke="#1F7A74" d="M160 160 Q 190 190 248 236"/>
    <path class="track" stroke="#1F7A74" d="M160 160 Q 150 214 112 262"/>
    <path class="track" stroke="#172338" d="M160 160 Q 226 168 276 136" opacity=".75"/>
    <path class="track" stroke="#172338" d="M160 160 Q 128 114 120 52" opacity=".75"/>
  </g>
  <g class="deposit">
    <rect x="203" y="52" width="14" height="22" fill="#A35F00" opacity=".85" transform="rotate(20 210 63)"/>
    <rect x="42" y="141" width="22" height="14" fill="#A35F00" opacity=".85"/>
    <rect x="236" y="226" width="16" height="16" fill="#1F7A74" opacity=".8" transform="rotate(38 244 234)"/>
    <rect x="102" y="250" width="14" height="20" fill="#1F7A74" opacity=".8" transform="rotate(-30 109 260)"/>
  </g>
</svg>
"""
