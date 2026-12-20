name: Deploy website (GitHub Pages)

on:
  push:
    branches: [main]
  schedule:
    # Twice a day, 12 hours apart (UTC; Nairobi is UTC+3): about 08:17 and 20:17 local time.
    # The minutes are off the hour on purpose, because GitHub is busiest at :00.
    - cron: "17 5,17 * * *"
  workflow_dispatch:
    inputs:
      club_test:
        description: "Also compare old and new models on club matches (slow)"
        type: boolean
        default: false

permissions:
  contents: write              # lets the build save the forecast record
  pages: write
  id-token: write

concurrency:
  group: pages
  cancel-in-progress: false

jobs:
  build:
    runs-on: ubuntu-latest
    timeout-minutes: 45          # a stuck download can never block later runs for hours
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
      - uses: actions/setup-node@v4
        with:
          node-version: "20"
      - run: pip install -r requirements.txt
      - name: Download African leagues (Kenya and others; never stops the update)
        continue-on-error: true
        env:
          SPORTSDB_KEY: ${{ secrets.SPORTSDB_KEY }}
        run: python fetch_africa.py
      - name: Download real match data
        run: python fetch_data.py
      - name: Download upcoming fixtures
        run: python fetch_fixtures.py
      - name: Run tests (a failing test is reported but never stops the daily update)
        continue-on-error: true
        run: python -m unittest tests.test_fixtures tests.test_trackrecord tests.test_finals_africa
      - name: Train models
        run: python train.py
      - name: Create site-config.js if it was not uploaded yet
        run: |
          test -f static/site-config.js || printf 'window.SITE_CONFIG = {goatcounter: null};\n' > static/site-config.js
      - name: Export static site (refuses demo data)
        run: python export_static.py
      - name: Verify the browser engine matches Python
        run: node tools/verify_static.js
      - name: Save the forecast record
        continue-on-error: true
        run: |
          git config user.name "github-actions"
          git config user.email "actions@users.noreply.github.com"
          git add history
          git diff --cached --quiet || (git commit -m "Update forecast record" && git push)
      - name: Club accuracy test (only when requested)
        if: ${{ inputs.club_test }}
        continue-on-error: true
        run: |
          git worktree add ../old 1994323
          python club_test.py --old-dir ../old
      - uses: actions/configure-pages@v5
      - uses: actions/upload-pages-artifact@v3
        with:
          path: site

  deploy:
    needs: build
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - id: deployment
        uses: actions/deploy-pages@v4
