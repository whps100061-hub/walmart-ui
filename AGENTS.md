# Project maintenance

- The canonical repository is `whps100061-hub/walmart-ui`. Make UI, model, result-publishing, and deployment changes here.
- Implement application and maintenance logic in Python. Streamlit renders the web UI; do not reintroduce a separate JavaScript frontend or Node server.
- `streamlit_app.py` is the full import/training interface. `public_app/streamlit_app.py` is the lightweight presentation of precomputed results. Both share `forecasting/`.
- Preserve model/data provenance. Never substitute synthetic results or interpolate an untrained alpha. Supported presentation levels are 0.1, 0.2, 0.3, 0.4, 0.5.
- Keep MIS and legend annotations on all twelve panels; verify scope and alpha changes with `tests/mis_test.py`.
- Use `run_ui.py` to launch locally and `scripts/publish_prepared_levels.py` to validate/publish data in this repository.
- Never commit credentials, raw user uploads, `.runs`, or virtual environments. Public result packages belong in `public_app/data`.
- Run relevant Python tests before publishing. Keep GitHub visibility, committed code, and actual Streamlit deployment status distinct in reports.
