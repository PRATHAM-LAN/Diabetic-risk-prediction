# Diabetic Risk Prediction (Streamlit)

HTML UI (`ui/index.html`) + trained SVM model + MongoDB, all running inside Streamlit.

```
app.py          Streamlit entry point (hosts the UI, passes requests to backend.py)
backend.py      register / login / predict / history  (MongoDB + model)
ui/index.html   the UI
diabetes_model.pkl, scaler_svm.pkl   your trained model
```

## Run on your computer
1. `pip install -r requirements.txt`
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and put your MongoDB URI in it.
3. `streamlit run app.py`

## Deploy on Streamlit Community Cloud
1. Push this folder to GitHub (`.streamlit/secrets.toml` is in `.gitignore`, so the password is NOT uploaded).
2. share.streamlit.io -> New app -> select the repo, main file = `app.py`. In *Advanced settings* choose Python 3.11 or newer.
3. In *Advanced settings -> Secrets* paste the two lines from `secrets.toml.example` with your real URI.
4. MongoDB Atlas -> Network Access -> allow `0.0.0.0/0` (Streamlit Cloud has no fixed IP), otherwise the app cannot reach the database.

## Notes
- Risk levels follow your original Streamlit app: Low < 30%, Moderate 30-69%, High 70%+.
- Passwords are stored hashed. Accounts created by the old Streamlit app have no password, so those users must register again.
- Refreshing the browser tab signs you out (the login lives in the Streamlit session).
- Collections used: `registered_users`, `predictions` (same names as before).
