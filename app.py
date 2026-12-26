import json
import os
import secrets
from functools import lru_cache
from pathlib import Path

import pandas as pd
from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for
from flask_bcrypt import Bcrypt
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.exc import IntegrityError

from forecasting import get_forecaster, get_loads
from fraud_balance.Fraud_Detection import CATEGORICAL, LABELS, NUMERIC, get_model
from generate_data import ZONES
from load_bal.policy import agent, no_control, simulate, summarise
from load_bal.train_agent import RESULTS, blocks, split_days

ROOT = Path(__file__).resolve().parent

app = Flask(__name__)
app.config.update(
    # Set SECRET_KEY when deploying. A random one signs everyone out on restart.
    SECRET_KEY=os.getenv("SECRET_KEY") or secrets.token_hex(32),
    SQLALCHEMY_DATABASE_URI=os.getenv("DATABASE_URL", "sqlite:///powergrid.db"),
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_HTTPONLY=True,
)
bcrypt = Bcrypt(app)
db = SQLAlchemy(app)


# ---------- Accounts ----------

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)
    created_at = db.Column(db.DateTime, server_default=db.func.now())


class BillCheck(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    units = db.Column(db.Float, nullable=False)
    percentile = db.Column(db.Integer, nullable=False)
    created_at = db.Column(db.DateTime, server_default=db.func.now())


with app.app_context():
    db.create_all()


def current_user():
    return db.session.get(User, session["user_id"]) if "user_id" in session else None


@app.context_processor
def shared_values():
    return {"user": current_user(), "zones": list(ZONES)}


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name, password = request.form.get("username", "").strip(), request.form.get("password", "")
        if not 3 <= len(name) <= 80:
            flash("Choose a username of at least 3 characters.")
        elif len(password) < 8 or len(password.encode()) > 72:
            flash("Choose a password of 8 to 72 characters.")
        else:
            user = User(username=name, password=bcrypt.generate_password_hash(password).decode())
            db.session.add(user)
            try:
                db.session.commit()
            except IntegrityError:
                db.session.rollback()
                flash("That username is taken.")
            else:
                session.clear()
                session["user_id"] = user.id
                return redirect(url_for("fraud_detection"))
    return render_template("account.html", mode="signup")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = User.query.filter_by(username=request.form.get("username", "").strip()).first()
        password = request.form.get("password", "")
        if user and len(password.encode()) <= 72 and bcrypt.check_password_hash(user.password, password):
            session.clear()
            session["user_id"] = user.id
            return redirect(url_for("fraud_detection"))
        flash("That username and password don't match.")
    return render_template("account.html", mode="login")


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


# ---------- For households ----------

@lru_cache(maxsize=1)
def honest_homes():
    homes = pd.read_csv(ROOT / "data" / "households.csv")
    return homes[homes["fraudulent"] == 0]


def number(source, name, low, high, default=None):
    """Read a number from a form, or raise ValueError with a message to show."""
    raw = source.get(name, default)
    label = LABELS.get(name, name.replace("_", " ")).capitalize()
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number.") from None
    if not low <= value <= high:
        raise ValueError(f"{label} must be between {low:g} and {high:g}.")
    return value


@app.route("/")
@app.route("/home")
def home():
    results = json.loads(RESULTS.read_text())
    return render_template("home.html", results=results, fraud=get_model().metrics)


@app.route("/fraud-detection", methods=["GET", "POST"])
def fraud_detection():
    """Compare a bill with similar simulated homes."""
    result = None
    if request.method == "POST":
        try:
            units = number(request.form, "units", 1, 5000)
            people = int(number(request.form, "people", 1, 20))
        except ValueError as error:
            flash(str(error))
        else:
            homes = honest_homes()
            similar = homes[(homes["household_type"] == request.form.get("home"))
                            & (homes["appliance_usage_category"] == request.form.get("appliances"))]
            similar = similar[(similar["occupancy_level"] - min(people, 8)).abs() <= 1]
            if len(similar) < 20:
                similar = homes
            monthly = similar["load_demand_kwh"] * 30
            percentile = round(float((monthly < units).mean()) * 100)
            result = {
                "units": round(units), "percentile": percentile, "typical": round(monthly.median()),
                "low": round(monthly.quantile(0.1)), "high": round(monthly.quantile(0.9)), "homes": len(similar),
            }
            if user := current_user():
                db.session.add(BillCheck(user_id=user.id, units=units, percentile=percentile))
                db.session.commit()
    user = current_user()
    history = (BillCheck.query.filter_by(user_id=user.id).order_by(BillCheck.id.desc()).limit(6).all() if user else [])
    return render_template("bill.html", result=result, history=history, form=request.form)


@app.route("/load-balancing", methods=["GET", "POST"])
def load_balancing():
    """Find the easiest hours for the grid to run an appliance."""
    zone = request.form.get("zone") if request.form.get("zone") in ZONES else list(ZONES)[0]
    day = get_forecaster().zone(zone)
    loads = day["forecast"].round(3).tolist()
    result = None
    if request.method == "POST":
        try:
            hours = int(number(request.form, "hours", 1, 12))
            usual = int(number(request.form, "usual", 0, 23))
        except ValueError as error:
            flash(str(error))
        else:
            def average(start):
                return sum(loads[(start + i) % 24] for i in range(hours)) / hours

            best = min(range(24), key=average)
            result = {
                "start": best, "end": (best + hours) % 24, "hours": hours, "usual": usual,
                "best_load": round(average(best) * 100), "usual_load": round(average(usual) * 100),
                "window": [(best + i) % 24 for i in range(hours)],
            }
    return render_template("shift.html", loads=loads, result=result, zone=zone, form=request.form)


# ---------- The grid ----------

@app.route("/forecast")
def forecast():
    forecaster = get_forecaster()
    zone = request.args.get("zone") if request.args.get("zone") in ZONES else list(ZONES)[0]
    day = forecaster.zone(zone)
    return render_template(
        "forecast.html", zone=zone, metrics=forecaster.metrics, date=forecaster.today,
        predicted=day["forecast"].round(3).tolist(), actual=day["actual_load"].round(3).tolist(),
    )


def zone_status():
    rows = []
    for name, info in ZONES.items():
        day = get_forecaster().zone(name)
        peak = float(day["forecast"].max())
        rows.append({
            "name": name, "lat": info["lat"], "lng": info["lng"], "peak": round(peak * 100),
            "hour": int(day.loc[day["forecast"].idxmax(), "hour_of_day"]),
            "level": "High" if peak >= 0.95 else "Raised" if peak >= 0.85 else "Normal",
            "theft": round(float(day["fraud_share"].mean()) * 100, 1),
        })
    return sorted(rows, key=lambda row: -row["peak"])


@app.route("/dashboard")
def dashboard():
    return render_template("map.html", status=zone_status(), date=get_forecaster().today)


@app.route("/alerts")
def alerts():
    return redirect(url_for("dashboard"))


@app.route("/renewables")
def renewables():
    loads = get_loads()
    by_zone = loads.groupby("zone")["renewable_contribution_percent"].mean().sort_values(ascending=False)
    by_hour = loads.groupby("hour_of_day")["renewable_contribution_percent"].mean()
    return render_template(
        "renewables.html", names=by_zone.index.tolist(), values=by_zone.round(1).tolist(),
        hours=by_hour.round(1).tolist(), average=round(float(by_zone.mean()), 1),
    )


# ---------- For utility staff ----------

@app.route("/professional")
def professional():
    return redirect(url_for("fraud_detection_pro"))


READING_LIMITS = {
    "voltage_v": (150, 300), "current_a": (0, 200), "active_power_kw": (0, 60), "reactive_power_kvar": (0, 60),
    "load_demand_kwh": (0, 500), "occupancy_level": (1, 20), "deviation_neighborhood_ratio": (0, 20),
    "load_spike_flag": (0, 1),
}
EXAMPLES = {
    "Ordinary home": {"current_a": 5.2, "active_power_kw": 1.1, "reactive_power_kvar": 0.4, "load_demand_kwh": 8.4, "deviation_neighborhood_ratio": 1.0},
    "Bypassed meter": {"current_a": 8.6, "active_power_kw": 1.8, "reactive_power_kvar": 0.7, "load_demand_kwh": 3.1, "deviation_neighborhood_ratio": 0.35},
    "Empty home": {"current_a": 0.6, "active_power_kw": 0.12, "reactive_power_kvar": 0.05, "load_demand_kwh": 0.8, "deviation_neighborhood_ratio": 0.1},
}


@app.route("/fraud-detection-pro", methods=["GET", "POST"])
def fraud_detection_pro():
    model = get_model()
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        try:
            reading = {name: number(data, name, *limits, model.typical[name]) for name, limits in READING_LIMITS.items()}
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        reading["zero_consumption_flag"] = int(reading["load_demand_kwh"] < 1)
        for name in CATEGORICAL:
            reading[name] = str(data.get(name) or model.typical[name])
        return jsonify(model.check(reading))
    return render_template(
        "fraud_pro.html", labels=LABELS, typical=model.typical, metrics=model.metrics, limits=READING_LIMITS,
        fields=[name for name in NUMERIC if name in READING_LIMITS], examples=EXAMPLES,
    )


@lru_cache(maxsize=1)
def stressful_periods():
    """The most overloaded three-day periods that the agent was not trained on."""
    _, test = split_days(get_loads())
    periods = sorted(blocks(test), key=lambda rows: -sum(max(r["actual_load"] - 1, 0) for r in rows))[:8]
    return [
        {"label": f"{rows[0]['zone']}, from {rows[0]['timestamp']:%-d %B}" if os.name != "nt"
         else f"{rows[0]['zone']}, from {rows[0]['timestamp']:%#d %B}", "rows": rows}
        for rows in periods
    ]


@app.route("/load-balancing-pro")
def load_balancing_pro():
    periods = stressful_periods()
    chosen = min(max(request.args.get("period", 0, type=int), 0), len(periods) - 1)
    rows = periods[chosen]["rows"]
    runs = {"before": simulate(rows, no_control), "after": simulate(rows, agent)}
    return render_template(
        "balance_pro.html", periods=[p["label"] for p in periods], chosen=chosen,
        hours=[f"{row['timestamp']:%a %H}:00" for row in rows],
        before=runs["before"]["load"].round(3).tolist(), after=runs["after"]["load"].round(3).tolist(),
        backlog=runs["after"]["backlog"].round(3).tolist(),
        summary={name: summarise(run) for name, run in runs.items()}, results=json.loads(RESULTS.read_text()),
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
