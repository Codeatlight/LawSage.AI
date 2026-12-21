#!/bin/bash
# Update LawSage.AI on the Azure VM and build the law library.
#
# Paste into Azure portal -> the VM -> Run command -> RunShellScript (it runs as root).
# Set BRANCH below first. The library build downloads the law text (about 30 MB) and
# embeds it, which takes 15-30 minutes on the VM; later runs skip it unless the code that
# builds it changed. If the app does not come back up, the old version is restored.
# Nothing here reads or prints the keys in /etc/lawsage.env.

BRANCH=main
APP=/home/azureuser/projects/LawSage.AI
USER_NAME=azureuser
as_user() { sudo -u "$USER_NAME" -H bash -c "cd '$APP' && $1"; }

echo "== Current version"
cd "$APP" || { echo "No folder $APP"; exit 1; }
OLD=$(as_user "git rev-parse HEAD")
as_user "git log --oneline -1"
if [ -n "$(as_user 'git status --porcelain --untracked-files=no')" ]; then
    echo "The VM copy has local changes; stopping without changing anything:"
    as_user "git status --short --untracked-files=no"
    exit 1
fi

echo "== Fetching $BRANCH"
as_user "git fetch --tags origin && git checkout '$BRANCH' && git pull --ff-only origin '$BRANCH'" || { echo "Fetch failed; nothing changed"; exit 1; }
as_user "git log --oneline -1"

rollback() {
    echo "== Rolling back to $OLD"
    as_user "git checkout -q '$OLD'"
    as_user "backend/env/bin/pip install -q -r backend/requirements.txt"
    systemctl restart lawsage
    sleep 15
    systemctl is-active lawsage
    echo "Rolled back. Logs: journalctl -u lawsage -n 50"
    exit 1
}

echo "== Installing packages"
as_user "backend/env/bin/pip install -q -r backend/requirements.txt" || rollback

echo "== Law library"
CHANGED=$(as_user "git diff --name-only '$OLD' HEAD -- backend/services/statutes/build.py backend/services/statutes/sources.py backend/services/statutes/gazette.py")
if [ ! -f "$APP/backend/law_data/vectors.npy" ] || [ -n "$CHANGED" ]; then
    echo "Building (15-30 minutes)..."
    # Text read from the PDFs by an older build is read again.
    [ -n "$CHANGED" ] && rm -f "$APP"/backend/law_data/downloads/*.txt "$APP"/backend/law_data/downloads/*.sections.json
    as_user "cd backend && set -o pipefail && env/bin/python -m services.statutes.build 2>&1 | tail -5" || rollback
    [ -f "$APP/backend/law_data/vectors.npy" ] || rollback
else
    echo "Up to date; not rebuilt."
fi
sudo -u "$USER_NAME" python3 -c "import json; m=json.load(open('$APP/backend/law_data/meta.json')); print(m['sections'], 'sections from', len(m['acts']), 'Acts, built', m['built'])"

echo "== Restarting"
systemctl restart lawsage
for i in $(seq 1 30); do
    code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:5000/login)
    [ "$code" = "200" ] && break
    sleep 3
done
if [ "$code" != "200" ]; then
    echo "The app did not answer (HTTP $code)."
    journalctl -u lawsage -n 20 --no-pager
    rollback
fi
echo "== Done: the app answers on port 5000"
as_user "git log --oneline -1"
