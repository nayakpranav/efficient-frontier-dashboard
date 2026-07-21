# Validation Report

## Source conversion

The calculation engine was extracted from `Efficient_Frontier_Colab_Dashboard.ipynb` rather than rewritten from scratch. The Colab `input()` workflow and `google.colab.files.download()` behaviour were replaced by a Streamlit form, session-isolated temporary outputs, browser download buttons, and tabbed results.

## Corrections made during conversion

1. Same-listing-currency assets are now converted when the selected base currency differs from their listing currency. The original engine could label USD prices as EUR without performing FX conversion when every asset shared USD as its listing currency.
2. Auto currency mode now converts whenever any known listing currency differs from the selected base currency.
3. Quick, Standard and Full Research presets use fixed compute settings. Custom values are used only when the user selects Custom.
4. Export files are read into each Streamlit user session before temporary server files are removed.
5. Error details are hidden in an expandable panel rather than displayed as an uncontrolled traceback.

## Tests completed

- Python compilation passed for `analysis_engine.py`, `streamlit_app.py`, and `tests/smoke_test.py`.
- Network-free synthetic calculation/export smoke test passed.
- The smoke test created valid non-empty HTML, Excel, JSON and ZIP outputs.
- Streamlit testing API loaded the application with zero initial exceptions.
- A local Streamlit server started successfully and returned HTTP 200.

## Live-data limitation in the build environment

The build container could not resolve Yahoo consent/data hosts, so a live KO/PEP download could not be validated here. The application retains the notebook's Yahoo Finance download implementation and shows readable failures when the provider is unavailable or rate-limited. The first deployed test should use KO and PEP in Quick mode.

## Hosting limits

Streamlit Community Cloud has finite CPU and memory. Quick and Standard are the intended public defaults. Full Research can be slow for five securities, many horizons, 50,000 Monte Carlo simulations, and 1,000 bootstrap samples.
