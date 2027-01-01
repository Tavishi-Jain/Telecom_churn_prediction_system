# Streamlit client

The client collects one customer record using the shared feature and category
definitions in `telecom_features.py`. If the FastAPI health check succeeds, it
sends the request to `POST /predict` with `X-API-Key` from the repository
root `.env`. If the API is offline, it loads the local model artifact and
predicts directly.

The client displays churn probability, predicted class, and risk level. It
does not provide batch uploads, feature explanations, or a separate model
leaderboard.

## Run

From the repository root, install `requirements.lock`, configure `API_KEY` in
the root `.env` using `.env.example`, start FastAPI as described in the root
README, and run:

```powershell
python -m streamlit run streamlit_app/app.py
```

Set `API_URL` in the root `.env` if the API is hosted at a different address.
