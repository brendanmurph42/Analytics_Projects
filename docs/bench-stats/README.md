# Bench Stats (web)

The original Bench Stats page, hosted free on GitHub Pages so anyone on the team can keep stats from any laptop, tablet or phone browser. Same screens as the Claude artifact: one row of stat buttons per player, scoreboard and clock, box score editor, season stats with the team spreadsheet's columns, and team colors.

It saves to the same Supabase database as the Streamlit app ([`../../bench-stats-streamlit`](../../bench-stats-streamlit)), so stats entered in either show up in both.

## What a scorekeeper does

1. Open the page and sign in with the team login. The device stays signed in after that.
2. **Games → Start live game**, tap **Sub in** for the starting five, and start the clock.
3. Tap stats as they happen. If the gym wifi drops, keep going: stats are kept on the device and save by themselves when the connection comes back.
4. Tap **End game** twice at the final buzzer.

## One-time setup

### 1. Supabase

1. In the Supabase **SQL Editor**, run [`bench-stats-streamlit/schema.sql`](../../bench-stats-streamlit/schema.sql) again (it's safe to re-run). It adds the team-login access rules and turns on live updates.
2. **Authentication → Sign In / Providers:** turn **off** "Allow new users to sign up". Without this, anyone could create an account and see or change the stats.
3. **Authentication → Users → Add user → Create new user:** enter the team email and password, and tick **Auto Confirm User**. This is the login you give to whoever keeps stats.
4. **Project Settings → API Keys:** copy the **publishable** key (starts with `sb_publishable_`; older projects call it **anon**). This one is safe to put in the page. Never use the secret / service_role key here.

### 2. Put the URL and key in the page

In [`index.html`](index.html), near the top of the script, fill in:

```js
const SUPABASE_URL='https://abcd1234.supabase.co';
const SUPABASE_KEY='sb_publishable_...';
```

### 3. Turn on GitHub Pages

In the GitHub repo: **Settings → Pages → Build and deployment**, set **Source** to "Deploy from a branch", pick the branch (`bench-stats` until the pull request is merged, then `main`) and the **/docs** folder, and **Save**. After a minute the page is at:

`https://brendanmurph42.github.io/Analytics_Projects/bench-stats/`

## Notes

- The page's code is public (the repo is public), but the stats aren't: reading or changing them needs the team login.
- To lock out someone who had the login, change the password in **Authentication → Users**.
- Other people can watch a game live from their own device; scores update within a second or two.
- Free Supabase projects pause after a week with no activity. Restore from the Supabase dashboard if that happens; no data is lost.
