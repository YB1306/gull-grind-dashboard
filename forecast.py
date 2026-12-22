"""One log-sales regression per store, in end-of-2025 prices."""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

GROWING = ["S02", "S03", "S04"]  # stores where extending the trend improved the 2025 test
NEW = "S05"
START = pd.Timestamp("2022-01-01")
# every dummy level is kept, so statsmodels notes redundant columns; predictions are unaffected
warnings.filterwarnings("ignore", message=".*rank-deficient.*")


def load():
    daily = pd.read_csv("data/gull_grind_daily_sales.csv", parse_dates=["date"])
    stores = pd.read_csv("data/gull_grind_stores.csv")
    calendar = pd.read_csv("data/gull_grind_calendar_2026.csv", parse_dates=["date"])
    return daily, stores, calendar


def price_index(daily, end):
    """Estimate past April price rises from spend per customer; 1.0 = latest prices."""
    d = daily[(daily.open == 1) & (daily.date < end)].dropna(
        subset=["total_sales", "customers", "temp_high_c"])
    x = pd.get_dummies(d.store_id + "_" + d.date.dt.month.astype(str), dtype=float)
    x["temp"] = d.temp_high_c
    years = [y for y in range(2022, 2026) if pd.Timestamp(y, 4, 1) < pd.Timestamp(end)]
    for y in years:
        x[f"rise{y}"] = (d.date >= pd.Timestamp(y, 4, 1)).astype(float)
    coef = sm.OLS(np.log(d.total_sales / d.customers), x).fit().params
    index = pd.Series(1.0, index=daily.index)
    for y in years:
        index[daily.date < pd.Timestamp(y, 4, 1)] /= np.exp(max(coef[f"rise{y}"], 0))
    return index


def features(f, store, opened):
    x = pd.DataFrame(index=f.index)
    groups = {"dow": f.date.dt.dayofweek, "month": f.date.dt.month,
              "holiday": f.holiday.fillna("none"), "event": f.event.fillna("none"),
              "session": f.brock_session}
    for name, values in groups.items():
        x = x.join(pd.get_dummies(values, prefix=name, dtype=float))
    x["promo"] = f.promo
    x["temp"] = f.temp_high_c
    x["temp_sq"] = f.temp_high_c ** 2
    x["rain"] = np.log1p(f.precip_mm)
    if store in GROWING:
        x["trend"] = (f.date - START).dt.days / 365
    if store == "S01":  # customer traffic fell in autumn 2024
        x["after_oct_2024"] = (f.date >= "2024-10-01").astype(float)
    if store == NEW:
        x["opening_buzz"] = np.exp(-(f.date - opened).dt.days / 90)
    return x


def typical_weather(daily, dates):
    by_day = daily.groupby(daily.date.dt.dayofyear).temp_high_c.mean()
    wrapped = pd.concat([by_day, by_day, by_day]).rolling(15, center=True, min_periods=1).mean()
    smooth = wrapped.iloc[len(by_day):2 * len(by_day)]
    rain = np.log1p(daily.drop_duplicates("date").precip_mm.dropna()).mean()
    return dates.dt.dayofyear.map(smooth), np.expm1(rain)


def fit(daily):
    """Return {store: (model, opening date)} fitted on open days with complete values."""
    d = daily.assign(sales=daily.total_sales / price_index(daily, daily.date.max()))
    models = {}
    for store, g in d[d.open == 1].groupby("store_id"):
        opened = g.date.min()
        g = g.dropna(subset=["sales", "temp_high_c", "precip_mm"])
        models[store] = (sm.OLS(np.log(g.sales), features(g, store, opened)).fit(), opened)
    return models


def predict(models, daily, calendar, temp_change=0.0, rain_mm=None):
    """Forecast 2026. Weather changes apply to June-August only."""
    f = calendar.copy()
    temp, rain = typical_weather(daily, f.date)
    summer = f.date.dt.month.isin([6, 7, 8])
    f["temp_high_c"] = temp + summer * temp_change
    f["precip_mm"] = rain
    if rain_mm is not None:
        f.loc[summer, "precip_mm"] = rain_mm
    f["forecast_total_sales"] = 0.0
    for store, (model, opened) in models.items():
        rows = f[(f.store_id == store) & (f.open == 1)]
        x = features(rows, store, opened).reindex(columns=model.params.index, fill_value=0)
        f.loc[rows.index, "forecast_total_sales"] = np.exp(model.predict(x))
    f.loc[f.date >= "2026-04-01", "forecast_total_sales"] *= 1.03
    return f


if __name__ == "__main__":
    daily, _, calendar = load()
    out = predict(fit(daily), daily, calendar)
    out[["date", "store_id", "forecast_total_sales"]].to_csv(
        "forecast_2026.csv", index=False, float_format="%.2f")
