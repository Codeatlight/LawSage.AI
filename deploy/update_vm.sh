#!/bin/bash
# Update LawSage.AI on the Azure VM and build the law library.
#
# Paste into Azure portal -> the VM -> Run command -> RunShellScript (it runs as root).
# Set BRANCH below first. The library build downloads the law text (about 50 MB) and
# embeds it, which takes about 30 minutes on the VM; later runs skip it unless the code that
# builds it changed. If a test fails or the app does not come back up, the old version is
# restored. Nothing here prints a key.

BRANCH=main
# Only when the VM has no Groq key yet: type it between the quotes in the Azure box, never in
# this file. Leave it empty to keep the one that is there.
GROQ_KEY=''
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

echo "== Groq key"
SETTINGS=/etc/lawsage.env
case "$GROQ_KEY" in
    gsk_*)
        ( umask 077; { grep -sv '^GROQ_API_KEY=' "$SETTINGS"; echo "GROQ_API_KEY=$GROQ_KEY"; } > "$SETTINGS.new" ) && mv "$SETTINGS.new" "$SETTINGS"
        echo "Saved (not shown)." ;;
    '')
        if ! grep -qs '^GROQ_API_KEY=.' "$SETTINGS" "$APP/backend/.env"; then
            echo "The VM has no Groq key yet, and nothing can be answered without one."
            echo "Type it on the GROQ_KEY line and run this again. Nothing changed."
            exit 1
        fi
        echo "Already there." ;;
    *)
        echo "That is not a Groq key (they start with gsk_). Nothing changed."
        exit 1 ;;
esac

echo "== Fetching $BRANCH"
# Quietly: Azure shows only the last 4 KB of what is printed.
as_user "git fetch -q --tags origin && git checkout -q '$BRANCH' && git pull -q --ff-only origin '$BRANCH'" || { echo "Fetch failed; the code is unchanged."; exit 1; }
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

echo "== Tests"
# They use their own temporary database and send nothing to Groq.
as_user "set -o pipefail; backend/env/bin/pip install -q pytest && cd backend && env/bin/python -m pytest -q -p no:cacheprovider ../tests 2>&1 | tail -15" || rollback

echo "== Law library"
CHANGED=$(as_user "git diff --name-only '$OLD' HEAD -- backend/services/statutes/{__init__,build,sources,gazette,amend,changes}.py")
if [ ! -f "$APP/backend/law_data/vectors.npy" ] || [ -n "$CHANGED" ]; then
    echo "Building (about 30 minutes)..."
    # Version 1 keeps 6 GB of models in memory; when little is left, it makes room for the build.
    [ "$(free -m | awk '/^Mem:/ {print $7}')" -lt 2500 ] && systemctl stop lawsage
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
