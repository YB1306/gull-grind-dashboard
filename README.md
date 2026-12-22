# Gull & Grind Sales Dashboard

## What the app does
Explores 2022–2025 daily sales for five stores and forecasts every day of 2026.
Run with `pip install -r requirements.txt`, then `streamlit run app.py`.

## How to use each page
Pick a page, stores, dates and a measure in the sidebar.
- **Overview:** headline numbers against a year earlier, store comparison and map.
- **Trends:** daily, weekly or monthly totals.
- **Patterns:** the average open day by weekday, month, holiday, festival or Brock calendar.
- **Weather:** sales or customers against temperature; dry and wet days.
- **Efficiency:** sales per customer, customers per staff hour and promotion days.
- **2026 forecast:** 2025 actual beside the 2026 forecast, with summer weather controls.
- **About the data:** closed days and missing values.

## Forecast method and model fit
Each store has its own regression of log daily sales on weekday, month, holiday, event, Brock session, promotion, temperature and rain.
- Niagara-on-the-Lake, Port Dalhousie and Brock also have a growth trend. Downtown and Niagara Falls do not.
- Downtown has a term for the fall in customers from October 2024. Niagara Falls has a fading opening effect.
- Past April price rises are estimated from spend per customer, and history is restated in end-2025 prices. The planned 3% is then added once, from 1 April 2026.
- 2026 uses typical temperature (2022–2025 average by time of year) and typical rain.

**Test:** fitted on 2022–2024 and compared with 2025 using typical weather, the average store-week error was about 11%. Niagara Falls was weakest (about 21%), with little history. Method choices were made using this same test, so real 2026 error may be higher. The app shows R-squared for each store.

## Closed days and missing values
Closed days are excluded from averages and forecast as zero. Missing values are never treated as zero: charts skip them, and the model drops days missing sales or weather. The About the data page lists them.

## AI-use statement
I used Claude and ChatGPT to write the code, choose and test the forecasting method and also helped in draft this README. 
