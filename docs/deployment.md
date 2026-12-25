# Deployment steps (T042)

## 1. API on Render

1. Sign in at https://render.com with GitHub.
2. New > Web Service, pick this repository (or paste its public URL), branch `task/module7-monitoring`.
3. Language Python 3, instance type Free.
   - Build: `pip install -r requirements.txt`
   - Start: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
   - Environment variable: `PYTHON_VERSION` = `3.14.6`
4. Deploy, then open `https://<service>.onrender.com/health`.

## 2. UI on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with GitHub.
2. Create app: repository, branch `task/module7-monitoring`, main file `app/Home.py`.
3. Advanced settings: Python 3.14; Secrets: `API_URL = "https://<service>.onrender.com"`.

## 3. Check and collect evidence

```bash
python scripts/smoke_test.py https://<service>.onrender.com --ui https://<app>.streamlit.app
python -m src.replay --url https://<service>.onrender.com
python -m src.monitor
```

Commit the smoke test, replay manifest and aggregate monitoring reports. Keep the replay feedback
and prediction logs in the ignored `data/monitoring/` directory. Replay uses historical prices and
simulates the times at which they become available.
