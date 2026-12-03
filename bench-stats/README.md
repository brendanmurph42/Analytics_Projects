# Bench Stats

A single-page stat tracker for a high school basketball team. A coach on the bench taps stats in during the game on a tablet or laptop. The page keeps the roster and adds up season stats from every game.

It's one HTML file (`index.html`) published as a Claude artifact. Data is saved to the artifact's shared storage, so everyone the page is shared with sees the same roster, games and season stats. Opened as a local file, it still works for trying things out, but nothing is saved.

## Pages

- **Roster & season:** add, edit or remove players (number, name, position, grade). The season table shows GP, FG, FGA, FG%, 3PT, 3PTA, 3PT%, eFG%, FT, FTA, FT%, PTS, PPG, OREB, OREB/G, DREB, DREB/G, TREB, REB/G, AST, AST/G, TO, TO/G, STL, STL/G, BLK, BLK/G, MIN/G, PF and +/-, with a team row. **Earlier-season totals** add stats from games played before the page was in use.
- **Games:** start a game live, or enter a box score afterward. Any game can be reopened in the box score editor to fix mistakes.
- **Live game:** scoreboard with game clock, periods and opponent scoring buttons; one row per player with buttons for made and missed 2s, 3s and FTs, OREB, DREB, AST, STL, BLK, TO and fouls; sub in and out to track minutes (while the clock runs) and +/-; undo.

A **Colors** button sets the header, accent and scoreboard colors for everyone.

## How stats are counted

- Season stats count games marked **Final** plus any earlier-season totals.
- A player gets a game played when they were subbed in or recorded a stat, or when "Played" is ticked in the box score editor.
- FG and FGA include 2s and 3s. eFG% = (FG + 0.5 × 3PT) ÷ FGA.
- +/- comes from points scored by either team while the player was on the floor.
