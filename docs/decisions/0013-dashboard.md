# 0013. Business dashboard

Status: accepted (Phase 5F); the Streamlit UI was replaced by the Next.js web app in Phase 6D. The
principles below (API only, plain text, honest wording) carried over unchanged.

## Decision
Five more Streamlit pages (Dataset analysis, Experiments, Model performance, Model
management, Predictions) next to the existing three. Each page is a `*_view.py` module with
`render(call, me)` and a three-line `*_page.py`, the same shape as the Settings and intent
pages, so a page is tested without a server.

## Why
- **API only.** Pages call the REST API through `studio.ui.client.call`. Tenant isolation and
  roles are enforced once, in the API; the UI hides controls a member cannot use but is not
  what protects them.
- **Native charts.** `st.bar_chart` and `st.line_chart` only. No new dependency.
- **Plain text.** Anything from the API or the data goes through `plain()`, which escapes
  markdown, so a column called `[click](http://...)` cannot become a link.
- **Honest wording.** Each page states what a number means and where it stops being
  reliable (memorising gap, calibration, range coverage, PSI thresholds). A failed gate is a
  red banner, not a footnote.
- **No automatic actions.** Promote, roll back, retrain and acknowledge are buttons for
  people. Retrain is disabled unless the retrain check says so.

## Tests
`tests/test_ui_dashboard.py` drives every page with Streamlit's `AppTest` against the real
API and real trained models, so a changed response shape fails a test instead of the page.

## Limits
- There is no endpoint that lists datasets, so Dataset analysis works on the dataset
  uploaded in this session.
- Batch CSV prediction is not covered by `AppTest` (it cannot upload files); the single-case
  path and the API are.
- Charts are not interactive beyond Streamlit's defaults.
