# Historical empirical system evaluation (persona-based)

This archive preserves Melody's original automated QA source and outputs, plus an independent audit. The real application generated the logged assignments against DEAM annotations, as described in the team report. Persona inputs and responses are scripted; no human listening or outcome was measured. Do not combine these IDs with human study data. 126 distinct song IDs occur in the output, not the full catalog.

Run `python audit_persona.py source_persona_test.zip results` with pandas, numpy and scipy installed. Derived skip and transition-naturalness fields come from session log JSON. Playback duration is deliberately unknown. Historical `run_personas.py` should only be run against an isolated disposable copy of the historical app, never a live study directory; its instructions switch to formal mode and write to study/data. This audit does not rerun the app or claim that new app fixes have been validated.
