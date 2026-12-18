# Call Center Dashboard

A Streamlit dashboard for call centre performance, built from a call log CSV.

## What it does

You upload a CSV of call records with the columns the app expects (date, hour, agent, team, channel, call type, issue category and call volumes). The app validates the file and reports any missing columns before it charts anything.

## What you get

- Call volume by hour, day and channel
- Agent and team comparison
- Issue category breakdown and call type mix
- Charts built with Plotly, with the whole view laid out for a wide screen

## Running it

```
pip install -r requirements.txt
streamlit run CallCenter.py
```

It also runs as a single Windows EXE when frozen with PyInstaller, and keeps uploaded data in a `callcenter_data` folder next to the executable.
