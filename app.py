import altair as alt
import pandas as pd
import streamlit as st
import forecast as fc

st.set_page_config(page_title="Gull & Grind", layout="wide")
MEASURES = {"Total sales": "total_sales", "Customers": "customers", "Coffee sales": "coffee_sales",
            "Ice-cream sales": "ice_cream_sales", "Food sales": "food_sales"}


@st.cache_data
def load():
    daily, stores, calendar = fc.load()
    daily["store"] = daily.store_id.map(dict(zip(stores.store_id, stores.store_name)))
    return daily, stores, calendar


@st.cache_resource
def models():
    return fc.fit(load()[0])


def bars(data, x, y, title, unit, note, color=None):
    enc = {"x": alt.X(f"{x}:N", sort=None, title=x, axis=alt.Axis(labelAngle=-30, labelLimit=250)), "y": alt.Y(f"{y}:Q", title=unit)}
    if color:
        enc.update(color=f"{color}:N", xOffset=f"{color}:N")
    st.subheader(title)
    st.altair_chart(alt.Chart(data).mark_bar().encode(**enc), width="stretch")
    st.caption(note)


def ratio(d, top, bottom):
    d = d.dropna(subset=[top, bottom])
    return d[top].sum() / d[bottom].sum() if d[bottom].sum() else float("nan")


def overview(d, earlier, stores, column, label, unit):
    cards = {"Total sales": lambda x: x.total_sales.sum(), "Customers": lambda x: x.customers.sum(),
             "Sales per customer": lambda x: ratio(x, "total_sales", "customers"),
             "Customers per staff hour": lambda x: ratio(x, "customers", "staff_hours")}
    for box, (name, calc) in zip(st.columns(4), cards.items()):
        now, before = calc(d), calc(earlier) if len(earlier) else 0
        money = "$" if "ales" in name else ""
        fmt = ",.2f" if "per" in name else ",.0f"
        box.metric(name, f"{money}{now:{fmt}}",
                   f"{now / before - 1:+.1%} vs a year earlier" if before else None)
    table = pd.DataFrame({"This period": d.groupby("store")[column].sum(),
                          "A year earlier": earlier.groupby("store")[column].sum()})
    table["Change %"] = (table["This period"] / table["A year earlier"] - 1) * 100
    long = table[["This period", "A year earlier"]].reset_index().melt(
        "store", var_name="Period", value_name="value").rename(columns={"store": "Store"})
    bars(long, "Store", "value", f"{label} by store", unit,
         "Compare each pair of bars; a newly opened store has less to compare with.", "Period")
    st.dataframe(table.round(1))
    st.subheader("Where the stores are (latitude and longitude, degrees)")
    st.map(stores[stores.store_name.isin(d.store)], latitude="latitude", longitude="longitude", size=300)
    st.caption("Each dot is one selected store.")


def trends(d, column, label, unit):
    step = st.radio("Show totals by", ["Day", "Week", "Month"], index=1, horizontal=True)
    rule = {"Day": "D", "Week": "W-SUN", "Month": "MS"}[step]
    wide = d.set_index("date").groupby("store")[column].resample(rule).sum(min_count=1).unstack(0)
    st.subheader(f"{label} by {step.lower()}")
    st.line_chart(wide, x_label="Date", y_label=unit)
    st.caption("Each line is a store; the first and last week or month may be partial.")


def patterns(d, column, label, unit):
    choice = st.selectbox("Compare by", ["Day of week", "Month", "Holiday", "Festival", "Brock calendar"])
    key = {"Day of week": d.date.dt.day_name(), "Month": d.date.dt.month_name(),
           "Holiday": d.holiday.fillna("Not a holiday"), "Festival": d.event.fillna("No festival"),
           "Brock calendar": d.brock_session.str.replace("_", " ").str.capitalize()}[choice]
    order = {"Day of week": d.date.dt.dayofweek, "Month": d.date.dt.month}.get(choice, key)
    g = d.assign(group=key, order=order).sort_values("order", kind="stable")
    g = g.groupby(["group", "store"], sort=False)[column].mean().reset_index()
    g.columns = [choice, "Store", "value"]
    bars(g, choice, "value", f"Average open day: {label.lower()} by {choice.lower()}", unit,
         "Taller bars are busier; holidays and festivals are based on only a few days.", "Store")


def weather(d, column, label, unit):
    low, high = st.slider("Daily high temperature (°C)", -20, 40, (-20, 40))
    d = d[d.temp_high_c.between(low, high)].dropna(subset=[column])
    st.subheader(f"{label} and temperature")
    for name, g in d.groupby("store"):
        st.markdown(f"**{name}**")
        st.scatter_chart(g, x="temp_high_c", y=column, x_label="Daily high (°C)", y_label=unit, height=250)
        st.caption("Each dot is one open day; an upward drift means warmer days bring more.")
    d = d.dropna(subset=["precip_mm"])
    wet = d.assign(kind=(d.precip_mm > 0).map({True: "Rain or snow", False: "Dry"}))
    g = wet.groupby(["store", "kind"])[column].mean().reset_index()
    g.columns = ["Store", "Day type", "value"]
    bars(g, "Store", "value", "Dry days compared with rainy or snowy days", unit,
         "Average open day; season also differs between these groups, so read gaps as a guide.", "Day type")


def efficiency(d):
    for title, top, bottom, unit in [
            ("Sales per customer", "total_sales", "customers", "Dollars per customer"),
            ("Customers per staff hour", "customers", "staff_hours", "Customers per hour")]:
        c = d.dropna(subset=[top, bottom]).set_index("date").groupby("store")[[top, bottom]].resample("MS").sum()
        st.subheader(f"{title} by month")
        st.line_chart((c[top] / c[bottom]).unstack(0), x_label="Month", y_label=unit)
        st.caption("Higher means more from each customer or staff hour.")
    st.subheader("Do promotion days pay off?")
    rows = []
    for column, name in [("total_sales", "Total sales ($)"), ("customers", "Customers")]:
        g = d.assign(month=d.date.dt.month, day=d.date.dt.dayofweek)
        m = g.groupby(["store", "month", "day", "promo"])[column].mean().unstack("promo")
        if {0, 1} <= set(m.columns):
            m = m.dropna()
            n = g[g.promo == 1].groupby(["store", "month", "day"]).size().reindex(m.index)
            for store in m.index.get_level_values(0).unique():
                change = (m.loc[store][1] * n.loc[store]).sum() / (m.loc[store][0] * n.loc[store]).sum() - 1
                rows.append({"Store": store, "value": change * 100, "Measure": name})
    if rows:
        bars(pd.DataFrame(rows), "Store", "value", "Promotion days vs ordinary days", "Difference (%)",
             "Compared within the same weekday and month; above zero means promotion days did more. "
             "This is sales, not profit.", "Measure")
    else:
        st.info("No matching promotion and ordinary days. Widen the date range.")


def outlook(daily, calendar, names, picked):
    temp = st.slider("Summer (June to August) warmer or cooler than typical (°C)", -6, 6, 0)
    rain = st.selectbox("Summer rain", ["Typical", "Dry every day", "Rainy every day (10 mm)"])
    fitted = models()
    amount = {"Typical": None, "Dry every day": 0.0}.get(rain, 10.0)
    f = fc.predict(fitted, daily, calendar, temp, amount)
    base = fc.predict(fitted, daily, calendar)
    ids = [i for i in names if names[i] in picked]
    step = st.radio("Show totals by", ["Day", "Week", "Month"], index=2, horizontal=True)
    rule = {"Day": "D", "Week": "W-SUN", "Month": "MS"}[step]

    def total(x, col):
        return x[x.store_id.isin(ids)].set_index("date")[col].resample(rule).sum()

    actual = total(daily[daily.date.dt.year == 2025], "total_sales")
    future = total(f, "forecast_total_sales")
    both = pd.concat([actual.rename("2025 actual"), future.rename("2026 forecast")], axis=1)
    st.metric("2026 forecast, selected stores", f"${future.sum():,.0f}",
              f"${future.sum() - total(base, 'forecast_total_sales').sum():+,.0f} from your weather choice")
    st.subheader("2025 actual and 2026 forecast")
    st.line_chart(both, x_label="Date", y_label="Sales ($)")
    st.caption("2025 is on the left and 2026 on the right; closed days count as zero.")
    split = f[f.store_id.isin(ids)].pivot_table("forecast_total_sales", "date", "store_id", "sum")
    split = split.resample(rule).sum().rename(columns=names)
    st.subheader("2026 forecast for each store")
    st.line_chart(split, x_label="Date", y_label="Sales ($)")
    st.caption("Each line is one store's forecast; the table below gives the same numbers in dollars.")
    st.dataframe(split.rename(index=lambda t: t.strftime("%Y-%m-%d")).round(0))
    st.dataframe(both.rename(index=lambda t: t.strftime("%Y-%m-%d")).round(0))
    by_store = f[f.store_id.isin(ids)].groupby("store_id").forecast_total_sales.sum()
    st.dataframe(by_store.rename(index=names).rename("2026 forecast ($)").round(0))
    st.subheader("How well the model fits")
    st.table(pd.DataFrame({"R-squared": {names[i]: f"{fitted[i][0].rsquared:.2f}" for i in ids}}))
    st.write("R-squared is the share of day-to-day ups and downs (in percentage terms) the model explains: "
             "1.00 would be all of them. It describes past fit, not guaranteed accuracy.")
    st.info("Past sales are restated in end-2025 prices (past April rises are estimated from spend per "
            "customer), then 3% is added once, to days from 1 April 2026.")


def about(d):
    st.write(f"**Closed store-days:** {(d.open == 0).sum():,}. They are left out of averages and forecast as zero "
             "when the 2026 calendar says closed.")
    st.write("**Missing values** are left blank, never treated as zero. Charts and ratios skip them, so totals "
             "can be slightly low. The forecast model skips days missing sales or weather.")
    cols = list(MEASURES.values()) + ["temp_high_c"]
    gaps = d[(d.open == 1) & d[cols].isna().any(axis=1)]
    listing = pd.DataFrame({"Date": gaps.date.dt.date, "Store": gaps.store,
                            "Missing": gaps[cols].isna().apply(
                                lambda r: ", ".join(c.replace("_", " ") for c in r.index[r]), axis=1)})
    st.dataframe(listing, hide_index=True)


def main():
    daily, stores, calendar = load()
    names = dict(zip(stores.store_id, stores.store_name))
    st.title("Gull & Grind sales planner")
    page = st.sidebar.radio("Page", ["Overview", "Trends", "Patterns", "Weather", "Efficiency",
                                     "2026 forecast", "About the data"])
    if page == "About the data":
        return about(daily)
    picked = st.sidebar.multiselect("Stores", list(names.values()), list(names.values()))
    if not picked:
        return st.info("Choose at least one store.")
    if page == "2026 forecast":
        return outlook(daily, calendar, names, picked)
    first, last = daily.date.min().date(), daily.date.max().date()
    span = st.sidebar.date_input("Date range", (pd.Timestamp("2025-01-01").date(), last), first, last)
    if len(span) != 2:
        return st.info("Choose an end date.")
    label = "Total sales" if page == "Efficiency" else st.sidebar.selectbox("Measure", list(MEASURES))
    column, unit = MEASURES[label], "Customers" if label == "Customers" else "Sales ($)"
    start, end = map(pd.Timestamp, span)
    chosen = daily[daily.store.isin(picked)]
    d = chosen[chosen.date.between(start, end) & (chosen.open == 1)]
    if d.empty:
        return st.info("No open days in this selection. Widen the dates.")
    if page == "Overview":
        shift = pd.Timedelta(days=364)
        earlier = chosen[chosen.date.between(start - shift, end - shift) & (chosen.open == 1)]
        if start - shift < daily.date.min():
            earlier = chosen.iloc[0:0]
            st.info("There is no full year of earlier data for this range, so no comparison is shown.")
        overview(d, earlier, stores, column, label, unit)
    elif page == "Efficiency":
        efficiency(d)
    else:
        {"Trends": trends, "Patterns": patterns, "Weather": weather}[page](d, column, label, unit)


main()
