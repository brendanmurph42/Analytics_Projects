-- Bench Stats tables. Paste into Supabase: SQL Editor → New query → Run.

create table if not exists players (
  id text primary key,
  num text not null,
  name text not null,
  pos text default '',
  grade text default '',
  active boolean default true,
  created_at timestamptz default now()
);

-- One row per game. Player stats live in `box` as {player_id: {stat: number}}.
-- The row with id 'prior' holds earlier-season totals.
create table if not exists games (
  id text primary key,
  kind text not null default 'game',
  mode text,
  date text,
  opp text,
  site text,
  len int default 8,
  period int default 1,
  rem double precision,
  running boolean default false,
  tick_at double precision,
  status text,
  opp_score int default 0,
  box jsonb default '{}'::jsonb,
  on_court jsonb default '[]'::jsonb,
  log jsonb default '[]'::jsonb,
  created_at timestamptz default now()
);

create table if not exists settings (
  key text primary key,
  value jsonb
);

-- Let the app's key use the tables. Newer Supabase projects (2026 on) don't grant API
-- access to new tables automatically; without this, requests fail with
-- "permission denied" (42501). Only service_role gets access, never anon.
grant usage on schema public to service_role;
grant select, insert, update, delete on table public.players, public.games, public.settings to service_role;

-- Lock the tables to the public API. The app connects with the service_role key,
-- which bypasses row level security, so only the app can read or write.
alter table players enable row level security;
alter table games enable row level security;
alter table settings enable row level security;

-- ---------- For the web page (docs/bench-stats) ----------
-- The web page runs in the browser with the publishable key and a team login, so it is
-- the "authenticated" role. These lines let signed-in users read and write the three
-- tables, keep everyone else (the "anon" role) out, and turn on live updates.
-- Also turn OFF "Allow new users to sign up" in Supabase (Authentication → Sign In / Providers),
-- or anyone could make an account and get in.
grant usage on schema public to authenticated;
grant select, insert, update, delete on table public.players, public.games, public.settings to authenticated;

drop policy if exists "team login can read and write" on players;
drop policy if exists "team login can read and write" on games;
drop policy if exists "team login can read and write" on settings;
create policy "team login can read and write" on players for all to authenticated using (true) with check (true);
create policy "team login can read and write" on games for all to authenticated using (true) with check (true);
create policy "team login can read and write" on settings for all to authenticated using (true) with check (true);

-- Live updates for people watching from another device. Skips tables already added.
do $$
declare t text;
begin
  foreach t in array array['players', 'games', 'settings'] loop
    if not exists (select 1 from pg_publication_tables where pubname = 'supabase_realtime' and schemaname = 'public' and tablename = t) then
      execute format('alter publication supabase_realtime add table public.%I', t);
    end if;
  end loop;
end $$;
