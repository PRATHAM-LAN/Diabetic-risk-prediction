"""
Backend logic for the Diabetic Risk Prediction app.

Everything the HTML UI needs lives here: register / login / profile /
predict / history.  It talks to MongoDB and uses the trained SVM model.
It has no Streamlit code in it, so it can be tested on its own.
"""
import re
import uuid
from datetime import datetime

import pandas as pd
import phonenumbers
import pytz
from pymongo import ASCENDING, DESCENDING
from pymongo.errors import DuplicateKeyError
from werkzeug.security import check_password_hash, generate_password_hash

IST = pytz.timezone("Asia/Kolkata")

# (key sent by the UI, min, max) - same order the model was trained on
FEATURES = [
    ("pregnancies", 0, 20),
    ("glucose", 0, 300),
    ("bp", 0, 200),
    ("skin", 0, 100),
    ("insulin", 0, 900),
    ("bmi", 10, 70),
    ("dpf", 0, 2.5),
    ("age", 21, 100),
]
INT_KEYS = ("pregnancies", "glucose", "bp", "skin", "insulin", "age")
EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")


class ApiError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


def tier_for(prob_pct):
    """Same thresholds as the original Streamlit app (30 / 70)."""
    if prob_pct < 30:
        return "Low Risk"
    if prob_pct < 70:
        return "Moderate Risk"
    return "High Risk"


def to_e164(raw, default_region=None):
    """Return the +E164 form of a phone number, or None if it is not valid."""
    try:
        num = phonenumbers.parse(raw, default_region)
    except phonenumbers.NumberParseException:
        return None
    if not phonenumbers.is_valid_number(num):
        return None
    return phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.E164)


class Backend:
    def __init__(self, db, model, scaler):
        self.users = db["registered_users"]
        self.predictions = db["predictions"]
        self.model = model
        self.scaler = scaler
        self.columns = list(getattr(scaler, "feature_names_in_", []))
        try:
            self.users.create_index([("email_lower", ASCENDING)], unique=True, sparse=True)
            self.users.create_index([("phone_norm", ASCENDING)])
            self.predictions.create_index([("patient_id", ASCENDING), ("created_ts", DESCENDING)])
        except Exception as e:  # DB unreachable at startup: errors will surface per request
            print("WARNING: could not create indexes:", e)

    # ------------------------------------------------------------------
    def handle(self, action, payload, session):
        """Run one UI request. `session` is a dict-like (st.session_state)."""
        fn = {
            "me": self.me,
            "register": self.register,
            "login": self.login,
            "logout": self.logout,
            "profile": self.update_profile,
            "predict": self.predict,
            "history_list": self.history_list,
            "history_save": self.history_save,
        }.get(action)
        if fn is None:
            return {"error": "Unknown action.", "status": 400}
        try:
            return fn(payload or {}, session)
        except ApiError as e:
            return {"error": e.message, "status": e.status}
        except Exception as e:  # DB down, bad data, ...
            print("Unhandled error in", action, repr(e))
            return {"error": "Server error. Please try again "
                             "(check that MongoDB is reachable).", "status": 500}

    # ---- helpers -------------------------------------------------------
    @staticmethod
    def _public(u):
        return {k: u.get(k, "") for k in ("name", "email", "phone", "location", "origin")}

    def _current(self, session):
        uid = session.get("uid")
        u = self.users.find_one({"_id": uid}) if uid else None
        if not u:
            raise ApiError("Not signed in.", 401)
        return u

    @staticmethod
    def _parse_values(d):
        sex = "Female" if d.get("sex") == "Female" else "Male"
        out = {}
        for key, lo, hi in FEATURES:
            try:
                v = float(d.get(key))
            except (TypeError, ValueError):
                raise ApiError(f"'{key}' must be a number")
            if v != v:
                raise ApiError(f"'{key}' must be a number")
            out[key] = min(hi, max(lo, v))
        if sex != "Female":
            out["pregnancies"] = 0  # same rule as the original Streamlit app
        for k in INT_KEYS:
            if float(out[k]).is_integer():
                out[k] = int(out[k])
        return sex, out

    def _prob(self, vals):
        row = [[vals[k] for k, _, _ in FEATURES]]
        X = pd.DataFrame(row, columns=self.columns) if self.columns else row
        return float(self.model.predict_proba(self.scaler.transform(X))[0][1]) * 100.0

    @staticmethod
    def _row(r):
        row = {k: r.get(k) for k, _, _ in FEATURES}
        row["sex"] = r.get("sex", "")
        row["date"] = r.get("created_at", "")
        row["prob"] = int(round(r.get("probability", 0)))
        row["tier"] = r.get("prediction", "")
        return row

    # ---- auth ----------------------------------------------------------
    def register(self, d, session):
        name = str(d.get("name", "")).strip()
        phone = str(d.get("phone", "")).strip()
        location = str(d.get("location", "")).strip()
        origin = str(d.get("origin", "")).strip()
        email = str(d.get("email", "")).strip()
        password = str(d.get("password", ""))

        if not all([name, phone, location, origin, email, password]):
            raise ApiError("Please fill all fields.")
        if not EMAIL_RE.match(email):
            raise ApiError("Please enter a valid email address.")
        e164 = to_e164(phone)
        if not e164:
            raise ApiError("Invalid phone number for the selected country.")
        if len(password) < 6:
            raise ApiError("Password must be at least 6 characters.")

        pid = "PAT" + uuid.uuid4().hex[:8].upper()
        doc = {
            "_id": pid,
            "name": name,
            "email": email,
            "email_lower": email.lower(),
            "phone": phone,
            "phone_norm": e164,
            "location": location,
            "origin": origin,
            "password_hash": generate_password_hash(password),
            "created_at": datetime.now(IST).strftime("%d-%m-%Y %I:%M:%S %p"),
        }
        try:
            self.users.insert_one(doc)
        except DuplicateKeyError:
            raise ApiError("An account with this email already exists. Please sign in.", 409)
        session["uid"] = pid
        return {"user": self._public(doc)}

    def login(self, d, session):
        ident = str(d.get("identifier", "")).strip()
        password = str(d.get("password", ""))
        if not ident or not password:
            raise ApiError("Please enter your login details.")
        if "@" in ident:
            u = self.users.find_one({"email_lower": ident.lower()})
        else:
            e164 = to_e164(ident, "IN") or re.sub(r"[\s\-()]", "", ident)
            u = self.users.find_one({"phone_norm": e164})
        if not u or not u.get("password_hash") or not check_password_hash(u["password_hash"], password):
            raise ApiError("Incorrect email/phone or password.", 401)
        session["uid"] = u["_id"]
        return {"user": self._public(u)}

    def logout(self, d, session):
        session.pop("uid", None)
        return {"ok": True}

    def me(self, d, session):
        return {"user": self._public(self._current(session))}

    def update_profile(self, d, session):
        u = self._current(session)
        upd = {}
        for k in ("name", "location", "origin", "phone"):
            v = str(d.get(k, "")).strip()
            if not v:
                raise ApiError("Please fill all profile fields.")
            upd[k] = v
        e164 = to_e164(upd["phone"])
        if not e164:
            raise ApiError("Invalid phone number for the selected country.")
        upd["phone_norm"] = e164
        self.users.update_one({"_id": u["_id"]}, {"$set": upd})
        u.update(upd)
        return {"user": self._public(u)}

    # ---- prediction ----------------------------------------------------
    def predict(self, d, session):
        self._current(session)
        _, vals = self._parse_values(d)
        p = self._prob(vals)
        return {"prob": int(round(p)), "prob_exact": round(p, 2), "tier": tier_for(p)}

    def history_list(self, d, session):
        u = self._current(session)
        cur = self.predictions.find({"patient_id": u["_id"]}).sort("created_ts", DESCENDING).limit(200)
        return {"history": [self._row(r) for r in cur]}

    def history_save(self, d, session):
        u = self._current(session)
        sex, vals = self._parse_values(d)
        p = self._prob(vals)
        ts = datetime.now(IST)
        doc = {
            "patient_id": u["_id"],
            "patient_name": u.get("name", ""),
            "sex": sex,
            **vals,
            "probability": round(p, 2),
            "prediction": tier_for(p),
            "created_at": ts.strftime("%d-%m-%Y %H:%M"),
            "created_ts": ts,
        }
        self.predictions.insert_one(doc)
        self.users.update_one({"_id": u["_id"]}, {"$set": {"gender": sex}})
        return {"record": self._row(doc)}
