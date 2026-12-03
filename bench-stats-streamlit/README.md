# Bench Stats (Streamlit)

A Streamlit app for a high school basketball team. A coach on the bench enters stats during the game on a tablet or laptop, and the app keeps the roster and adds up season stats from every game. Data is saved in a free Supabase database, so everyone using the app sees the same roster, games and season stats.

It's the Streamlit version of [`../bench-stats`](../bench-stats), the single-page version published as a Claude artifact.

## Pages

- **Roster & season:** edit the roster like a spreadsheet (number, name, position, grade). The season table has the team spreadsheet's columns: GP, FG, FGA, FG%, 3PT, 3PTA, 3PT%, eFG%, FT, FTA, FT%, PTS, PPG, OREB, OREB/G, DREB, DREB/G, TREB, REB/G, AST, AST/G, TO, TO/G, STL, STL/G, BLK, BLK/G, then MIN/G, PF and +/-, with a Team row and a CSV download. **Earlier-season totals** add stats from games played before the app was in use.
- **Games:** start a game live, or enter its box score afterward. Any game can be reopened in the box score editor to fix mistakes.
- **Live game:** scoreboard and game clock, opponent scoring buttons, undo, and end game. Pick who's on the floor, tap a player, then tap a stat (made or missed 2s, 3s and FTs, OREB, DREB, AST, STL, BLK, TO, foul). The player stays picked, so free throws are one tap each. A box score for the game updates underneath.
- **Colors** (sidebar): presets or your own header, accent and scoreboard colors, saved for everyone.

## Run it on your computer

```bash
cd bench-stats-streamlit
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Without Supabase settings it saves to `local_data.json` in this folder, which is fine for trying it out. To use the real database locally, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill it in (step 2 below). That file is git-ignored.

## Set up Supabase and Streamlit Community Cloud

1. **Create the database.** Sign up at [supabase.com](https://supabase.com) (the free plan is plenty) and create a project. Open **SQL Editor → New query**, paste the contents of [`schema.sql`](schema.sql), and click **Run**. This creates the `players`, `games` and `settings` tables and locks them so only the app can reach them.
2. **Get the two connection values.** In Supabase, open **Project Settings**:
   - **Project URL** (under Data API), like `https://abcd1234.supabase.co`.
   - **service_role key** (under API Keys). It's secret: it goes only into Streamlit's secrets, never into the code or GitHub.
3. **Deploy the app.** At [share.streamlit.io](https://share.streamlit.io), click **Create app**, pick this GitHub repo and branch, and set the main file path to `bench-stats-streamlit/app.py`.
4. **Add the secrets.** Under **Advanced settings → Secrets** (or later under the app's **Settings → Secrets**), paste:

   ```toml
   SUPABASE_URL = "https://abcd1234.supabase.co"
   SUPABASE_KEY = "your-service-role-key"
   APP_PASSWORD = "pick-a-team-password"   # optional
   ```

5. **Decide who can open it.** The app has a public URL. Either set `APP_PASSWORD` (everyone types it once per visit), or in the app's **Settings → Sharing** make it private and invite the coaches' email addresses. It holds students' stats, so use at least one of the two.

The header band says "Saving to Supabase" when the connection works. If it says "local file", the secrets are missing or misspelled.

## How stats are counted

- Season stats count games marked **Final** plus earlier-season totals. A live game counts once someone taps **End game** (or saves its box score).
- A player gets a game played when they were on the floor or recorded a stat, or when **Played** is ticked in the box score editor.
- FG and FGA include 2s and 3s. eFG% = (FG + 0.5 × 3PT) ÷ FGA.
- Minutes count for the players on the floor while the game clock runs. +/- comes from points scored by either team while the player was on the floor.
- Overtime periods are 4 minutes.

## Notes

- Each tap reruns the Streamlit script and saves to Supabase, so there's a short pause after each button. It's built for one person entering stats at a time; others can watch by reloading.
- The gym needs internet. A phone hotspot works.
- Free Supabase projects pause after a week with no activity. Open the Supabase dashboard and click **Restore** if that happens; no data is lost.

## Tests

```bash
.venv/bin/python -m pytest -q
```

The tests cover the stat formulas (including eFG%), live entry, +/-, undo, the game clock, season totals, and the box score editor.
