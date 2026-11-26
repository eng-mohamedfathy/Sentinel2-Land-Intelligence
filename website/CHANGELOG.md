# Changelog

## Website V2

- Added a three-page Streamlit application landing directly on Classification.
- Addressed supervisor feedback with automatic E1, U1 and U3 routing based
  on the chosen classification system and verified image format.
- Connected classification to the project's original CPU inference module,
  with checkpoint integrity checks and bounded lazy caching.
- Added project samples, model-score results, CSV download and optional
  gradient-based explanations.
- Added verified dataset and model dashboards, controlled experimental
  comparisons, and provenance for notebook evidence and local exports.
- Added Windows launchers, runtime tests and a local checkpoint verifier.
- Runtime availability depends on the user's existing project artifacts.
  Some detailed plots depend on their corresponding saved exports.
