# Smoke test

Run at 2026-12-24T21:01:00.952086+00:00
API: https://ames-house-price-api-auvb.onrender.com
UI: https://projectba20261-hpl8mddzujoq4tw5k5rkzf.streamlit.app/

| Check | Result | Detail | Time |
|---|---|---|---|
| health (includes cold start) | PASS | HTTP 200 | 0.5s |
| valid prediction | PASS | HTTP 200 | 0.8s |
| invalid input rejected | PASS | HTTP 422 | 0.5s |
| UI reachable (form not exercised) | PASS | HTTP 200 | 3.1s |

Manual check still needed: submit the form in the UI from another device.
