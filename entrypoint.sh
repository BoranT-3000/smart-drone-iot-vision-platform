#!/usr/bin/env sh
set -eu

if [ "$#" -gt 0 ]; then
  case "$1" in
    web_app|simple_terminal|termus_maxiumus)
      APP="$1"
      shift
      ;;
    *)
      exec "$@"
      ;;
  esac
else
  APP="${APP_MODE:-web_app}"
fi

case "$APP" in
  web_app)
    exec python -u web_app/app.py "$@"
    ;;
  simple_terminal)
    exec python -u simple_terminal/terminal.py "$@"
    ;;
  termus_maxiumus)
    exec python -u termus_maxiumus/termux.py "$@"
    ;;
  *)
    echo "Unknown APP mode: $APP" >&2
    exit 1
    ;;
esac
