#!/usr/bin/env bash
# 모의매매 봇 설치: 가상환경을 만들고 매시 2분 cron을 등록한다. sudo 불필요, 재실행해도 안전.
set -euo pipefail
cd "$(dirname "$0")"
DIR=$PWD
PY=${PYTHON:-python3}
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 9))' || {
  echo "Python 3.9 이상이 필요합니다. 예: PYTHON=python3.11 ./install_bot.sh"; exit 1; }
command -v crontab >/dev/null || {
  echo "cron이 없습니다. Ubuntu: sudo apt install cron / Oracle Linux: sudo dnf install cronie"; exit 1; }
"$PY" -m venv .venv
.venv/bin/pip install -q -r requirements.txt
.venv/bin/python test_backtest.py
mkdir -p paper
.venv/bin/python bot.py
.venv/bin/python bot.py status
LINE="2 * * * * cd '$DIR' && .venv/bin/python bot.py >> paper/bot.log 2>&1 # upbit-paper-bot"
{ crontab -l 2>/dev/null | grep -v '# upbit-paper-bot$' || true; echo "$LINE"; } | crontab -
echo "설치 완료. 로그: $DIR/paper/bot.log"
