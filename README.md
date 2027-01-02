# ACPS-HUB FOOTBALL PREDICTOR

Predicts home / draw / away probabilities, expected goals and likely scorelines for football matches worldwide (national teams and club leagues), and lists each day's matches with the predicted outcome. It runs free on GitHub Pages, installs as an app on PC, Android and iPhone, and supports optional user accounts.

Two models are blended:

| Component | What it does |
|---|---|
| **Ratings model** | Elo ratings (tournament-weighted, goal-difference-aware, home advantage) plus opponent-adjusted attack/defence ratings feed a Poisson goals model with a Dixon-Coles low-score correction. |
| **ML model** | Gradient-boosted classifier on Elo, attack/defence expected goals, recent form, goals for/against, rest days, head-to-head, venue and competition importance. |
| **Blend** | Weight between the two is tuned on a time-ordered validation slice. It can be zero when the ML model does not help. |
| **Injuries** | Each absence has an importance (0-1) and a status (out / doubtful / minor). The total becomes an Elo penalty applied to **both** models. |

## Features

- **Daily matches:** today's and the coming week's fixtures across leagues, grouped by country and league (each group folds open and shut), with search, the predicted outcome, most likely score, each team's last five results and recent meetings.
- **Top picks of the day:** up to five of the most confident forecasts that have not started (55% or higher).
- **Final scores:** a *Yesterday* tab (and finished matches today) shows the score next to the forecast we saved before kick-off, with a tick or cross. Matches we never forecast show the score only.
- **Share:** every match has a Share button (phone share sheet, or copy) and a WhatsApp link.
- **Kenya and other African leagues:** Kenyan Premier League plus Uganda, South Africa, Egypt, Nigeria and Ghana, from TheSportsDB (see below).
- **Visitor counter (optional):** cookie-free GoatCounter.
- **Predict any match:** pick any two teams, set the venue and add injuries.
- **Track record:** the site saves its forecasts before kick-off and later compares them with the final scores.
- **Install as an app:** works on PC, Android and iPhone from the website (no app store).
- **Accounts (optional):** sign up / sign in with email or Google, saved favourite teams and prediction history.
- **Accuracy section:** shows how well the models did on matches they were not trained on.

## Quick start

```bash
pip install -r requirements.txt
python fetch_data.py      # downloads real results into data/matches.csv
python fetch_fixtures.py  # downloads upcoming fixtures
python train.py           # trains, prints a hold-out evaluation, saves model/
python app.py             # open http://localhost:5000
python -m unittest discover -s tests
```

Requires Python 3.10+. The dev server (`python app.py`) binds to 127.0.0.1; set `HOST=0.0.0.0` to expose it, or use Docker (below).

Without `data/matches.csv`, `train.py` uses a synthetic **demo** dataset with fictional teams so you can try the pipeline offline. The UI shows a banner when demo data is in use.

## Daily matches

Dates and times show in the viewer's time zone.

- `python fetch_fixtures.py` downloads fixtures into `data/fixtures.csv`.
- **Club fixtures** come from football-data.co.uk `fixtures.csv` (21 divisions at the time of writing: England to the National League, Scotland's four divisions, Germany, Italy, Spain, France, Netherlands, Belgium, Portugal, Turkey and Greece). The source adds matches roughly on Tuesdays and Fridays, so a day can legitimately be empty. The "extra" leagues (Brazil, USA and so on) are **not** in that feed.
- **Internationals** appear only when the international results file lists them without a score.
- **Your own matches:** add them to `fixtures_manual.csv` (`date` as `YYYY-MM-DD`, `kickoff_utc` as `HH:MM` in UTC and optional, `home_team`, `away_team`, `tournament`, `neutral`). Team names must match the results data exactly.
- A team with **fewer than five past matches gets no prediction**; the page says which team lacks history rather than guessing.
- `fetch_data.py` downloads history for every division in a fixed list **plus any division that appears in the fixtures feed**, so a new league there gets its history and predictions automatically.
- If the list on the page is more than 30 hours old, the page shows a warning.

## Tabs, league tables and team pages

The page has four tabs: **Matches**, **Tables**, **My teams** and **Predict**.

- **Tables:** `predictor/tables.py` works out each club league's current-season table from the downloaded results (a season starts after the last gap of 60+ days with no matches). It is saved as `tables.json`. Leagues with no match in the last 150 days are left out. Because the tables come from results we hold, a missing match makes them differ from official tables.
- **Team pages:** tap a team in a table, a match card or My teams to see its position, form, home and away record, next matches with our prediction, and its last 10 results.
- **My teams:** follow teams (saved on the device, merged with account favourites when signed in) to see their next match and latest result in one place.
- **Theme:** the Light/Dark button at the top remembers your choice.

## Live scores and match alerts

The **Live** tab shows scores for matches in play, finished today and coming up. A website on GitHub Pages cannot hold a secret key or poll a data provider by itself, so a small free relay on Cloudflare does that and caches the answer for 30 seconds. The page asks the relay every 30 seconds while it is open, and the match minute ticks every second between updates. No provider updates faster than this, and the free football-data.org plan covers only the main competitions (no Kenyan league).

**One-time setup (about 15 minutes, all free):**
1. Register at football-data.org and copy your free API key. Never paste it into GitHub or into a chat.
2. Sign up at cloudflare.com. Go to **Workers & Pages → Create → Hello World**, name it `acps-live`, click **Deploy**, then **Edit code**. Delete the sample and paste the whole of `worker/live-worker.js`. Click **Deploy**.
3. In the worker, open **Settings → Variables and Secrets → Add**. Type `Secret`, name `FOOTBALL_DATA_KEY`, value your key. Save and deploy.
4. Copy the worker address (it ends in `.workers.dev`). Open it in a browser: you should see JSON with `matches`.
5. On GitHub, edit `static/live-config.js` and change `window.LIVE_URL = null;` to `window.LIVE_URL = "https://acps-live.YOURNAME.workers.dev";`. Commit. Do not re-upload this file afterwards or it will reset.

**Alerts:** on the **My teams** tab, follow teams and press *Turn on alerts*. The site shows a message (and a phone or desktop notification if allowed) 30 minutes before kick-off and when the match starts. This only works while the site or the installed app is open; real background push notifications need a paid server. On iPhone, install the app from Safari first (Share, then Add to Home Screen).

## Kenyan and other African leagues

`fetch_africa.py` downloads these from [TheSportsDB](https://www.thesportsdb.com) (credit shown in the page footer) because football-data.co.uk has none.

- The leagues are listed in `africa_leagues.csv` (`code`, `sportsdb_id`, `country`, `league`, `enabled`). Set `enabled` to `no` to switch one off. To add a league, add a row with a new short code, then add the same code to `LEAGUE_NAMES` in `predictor/fixtures.py` (for example `"TZA1": "Tanzania: Premier League"`).
- It saves `data/africa_matches.csv` and `data/africa_fixtures.csv`, which `fetch_data.py` and `fetch_fixtures.py` merge in. It downloads the current and two earlier seasons plus the latest and next events.
- The free key `123` is used unless you create a GitHub secret named `SPORTSDB_KEY` (Settings, Secrets and variables, Actions). The free plan is rate limited (30 requests a minute; the script waits between requests) and may return only part of a season, so check how many matches each league got in the Actions log (lines such as `KEN1: 120 finished matches, 6 upcoming`).
- A failure here never stops the site update. Check TheSportsDB's terms before commercial use.

## Visitor counter (optional)

Create a free site at goatcounter.com, then set your code in `static/site-config.js` (`goatcounter: "yourcode"`). It uses no cookies and stores no personal data. With the code left as `null`, nothing is counted.

## Track record

The page's *Yesterday* tab reads the saved forecasts from here. Each site build saves forecasts for upcoming matches to `history/forecasts.csv` (never edited afterwards; matches that had already kicked off are not saved). When the result appears in the results data, the forecast is scored and the page's **Track record** section shows how often the top pick was right, log loss, how stated chances compare with reality, and the latest results. Percentages appear after 10 played matches. The workflow commits the file back to the repository, so it needs `contents: write` permission (already set in `pages.yml`).

## Install as an app (PC, Android, iPhone)

The site is a progressive web app: `static/manifest.webmanifest` and `static/sw.js` let browsers install it and open it offline (with the last saved data).

- **Android / PC (Chrome, Edge):** use the **Install** button on the page, or the browser's install option.
- **iPhone / iPad:** in Safari tap **Share → Add to Home Screen** (Apple has no install button).

This is a web app, not a Play Store / App Store listing. Store versions would need developer accounts and a separate build.

## Accounts (optional, Firebase)

Sign-up and sign-in use Firebase Authentication (email and password, Google) and Firestore for each user's saved data. Predictions stay open to everyone; signing in adds favourite teams, an "only my teams" filter and a history of the user's own predictions. Accounts are off until you add your settings.

1. Create a Firebase project (free plan is enough). **Authentication → Sign-in method:** enable **Email/Password** and **Google**. **Settings → Authorized domains:** add `<username>.github.io`.
2. **Firestore Database → Create database** (production mode). In **Rules**, paste the contents of `firestore.rules` and publish. Each user can then read and write only their own small profile document.
3. **Project settings → Your apps → Web:** register an app and copy the config values.
4. Paste them into `static/firebase-config.js` (`window.FIREBASE_CONFIG = {...}`) and commit. These are public identifiers, not secrets. Never commit a service-account key.
5. After the next build a **Sign in** button appears. With the config left as `null`, the site works exactly as before.

Privacy: accounts store the user's email, favourite teams and prediction history. Check what your local rules require (for example a privacy policy). Anyone can create an account; enable Firebase App Check if spam becomes a problem. Sign-in is not access control: the match data and predictions are public files.

## Branding

The ACPS Hub logo, favicons and social-share card live in `static/assets/`. The Flask app serves them at `/assets/...` and `export_static.py` copies them into `site/assets/`. For link previews on social media, change the `og:image` URL in `static/index.html` to the full address of your site.

## Free hosting on GitHub Pages (static edition)

The same predictor runs entirely in the browser, hosted free by GitHub Pages. `export_static.py` writes `site/` (`index.html`, `engine.js`, `model.json`, `fixtures.json`, app and account files): the ratings model, the exported gradient-boosted trees, the blend and the injury adjustment all run in JavaScript, and `tools/verify_static.js` checks them against the Python models.

The workflow `.github/workflows/pages.yml` downloads fresh data and fixtures, runs tests, trains, exports, verifies, saves the forecast record and deploys:

- on every push to `main`;
- four times a day (03:17, 09:17, 15:17 and 21:17 UTC) and on Tuesday and Friday afternoons, because GitHub can start scheduled runs late or skip one;
- on demand from **Actions → Deploy website (GitHub Pages) → Run workflow**.

One-time setup: **Settings → Pages → Build and deployment → Source: GitHub Actions**, then run the workflow once. The site appears at `https://<username>.github.io/<repository>/`.

Notes: on a free GitHub account Pages needs a **public** repository; GitHub may pause scheduled runs after 60 days without repository activity (the forecast record commits count as activity, but check Actions occasionally); stored injury lists (`data/injuries.json`, the PUT endpoint) don't exist in the static edition, but injuries entered on the page work; the export refuses to publish models trained on demo data. The workflow file must be at `.github/workflows/pages.yml` (a copy in the main folder does nothing). To try the site locally: `python train.py && python export_static.py --allow-demo`, then serve `site/` with `python -m http.server -d site`.

## Deploy with Docker (auto-refreshing)

```bash
docker compose up -d --build
```

- `web`: gunicorn serving the site on port 5000. On first boot with an empty volume it tries `fetch_data.py` and `fetch_fixtures.py`, and falls back to demo data if the download fails.
- `retrainer`: runs `refresh.py --loop --hour 3`, so every day at 03:00 UTC it downloads fresh results and fixtures, retrains and swaps the model in atomically. The web service hot-reloads it with no restart.
- A failed or partial download (under 80% of the existing row count) is rejected and the current data and model keep serving.
- Data, injuries and models live in Docker volumes and survive rebuilds. Health check: `/healthz`.
- Force a refresh now: `docker compose exec retrainer python refresh.py`.
- Put a reverse proxy (Caddy, nginx) with HTTPS in front for a public site.
- Writing stored injury lists (`PUT /api/injuries/<team>`) is **disabled unless you set `ADMIN_TOKEN`** (copy `.env.example` to `.env`), then send `Authorization: Bearer <token>`. Predictions and per-request injuries need no token.

## Data

`fetch_data.py` pulls international results (martj42/international_results on GitHub, from 1872) and club leagues from football-data.co.uk. Check their terms before commercial use. To use your own data, write `data/matches.csv` with columns:

`date, home_team, away_team, home_score, away_score, tournament, neutral`

Options: `--since 2014` (first year of club matches), `--intl-since 1960` (first year of internationals), `--no-clubs`. International history is kept long on purpose: ratings are computed in date order over all of it, while the models train on matches from 2000 onwards.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/teams` | Teams with Elo |
| GET | `/api/rankings?top=50` | Elo leaderboard |
| GET | `/api/fixtures` | Upcoming matches (next 7 days) with predictions, recent results and meetings |
| POST | `/api/predict` | `{"home","away","neutral","injuries":{"home":[...],"away":[...]}}` |
| GET | `/api/injuries` | Stored injury lists |
| PUT | `/api/injuries/<team>` | `{"players":[...]}`; needs `ADMIN_TOKEN` bearer token |
| GET | `/api/model` | Hold-out evaluation and calibration |

Injuries not passed in the request fall back to the lists in `data/injuries.json`. The static site has no API; it reads `fixtures.json` and `model.json` instead.

## Testing and backtesting

- `python -m unittest discover -s tests` runs the unit tests (parsing, fixtures, track record, models). Remove stray copies of test files from the main folder first, or run the modules by name, e.g. `python -m unittest tests.test_fixtures tests.test_trackrecord tests.test_predictor`.
- `python backtest.py` forecasts each recent year using only earlier years for model training, and prints accuracy, log loss, Brier score and ranked probability score. Run it before and after any model change and keep the change only if the scores improve (lower is better for all but accuracy). `--years 2019 2023` picks the range. Tune on one range and confirm on a later one.
- **Club accuracy test:** `python club_test.py --old-dir PATH_TO_OLD_CODE` compares an older version of the code with the current one on the same club matches (each version in its own process, scored with a bootstrap interval, by year and by league). On GitHub, run **Deploy website (GitHub Pages)** manually and tick *Also compare old and new models on club matches*; the table appears on the run's summary page.

## Data sources and licences

This repo contains **no match data**; `fetch_data.py` downloads it at run time from third-party sources (martj42/international_results, football-data.co.uk, TheSportsDB). Those sources have their own licences and terms, so check them before redistributing the data or using it commercially. The licence in this repository covers this code only. The forecast record (`history/forecasts.csv`) contains only this project's own predictions.

## Honest limitations

- **Injuries are an assumption, not a learned effect.** No free historical injury dataset exists, so the penalty size (`ELO_PER_IMPACT` in `predictor/injuries.py`, and `XG_PER_ELO` for goals) is hand-set. If you get historical injury data (e.g. from a paid API), add it to the feature builder to learn the real effect. Injury lists must be entered manually or fed from an API you license, and the daily list on GitHub Pages does not include them.
- **Football is noisy.** On real data, good models reach roughly 50-55% three-way accuracy on club matches (international matches are somewhat more predictable); treat output as probabilities, not certainties. Check `train.py`'s hold-out table against the baselines (class prior, Elo-only) to see whether the ML model adds value on your data.
- **The accuracy improvement was measured on international matches** (walk-forward tests on 2024-2026, settings chosen on 2019-2023). Club accuracy should be confirmed with the club accuracy test above, and the track record builds that evidence over time.
- **Coverage depends on free data.** Only leagues in the fixtures feed appear in the daily list; teams without five past matches get no prediction; team names must match between fixtures and results.
- **Scheduled runs are best-effort.** GitHub may delay or skip them, so the page warns when its list is old.
- Not betting advice.

## Ideas for next steps

Confirmed lineups, injuries, xG and squad market values (from a licensed source), league-specific home advantage, match odds as a benchmark, more leagues (for example from a licensed fixtures API), filters by league on the daily list, store-published mobile apps.

## Contributing

Contributions are by arrangement with ACPS HUB (see [LICENSE](LICENSE)). If you have been invited to contribute, please run `python train.py && python -m unittest discover -s tests` before submitting; CI runs the same on Python 3.10 and 3.12.

## Licence

© 2026 ACPS HUB. All rights reserved. See [LICENSE](LICENSE).

---

**© 2026 ACPS HUB. All rights reserved.**  
Developed by Allan.  
*Building smart solutions for better communities through technology and innovation*
