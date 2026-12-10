#!/bin/sh
# Load the Chinook sample database into PostgreSQL on first container start.
set -eu

URL="https://raw.githubusercontent.com/lerocha/chinook-database/v1.4.4/ChinookDatabase/DataSources/Chinook_PostgreSql.sql"
TMP_FILE="/tmp/chinook_postgres.sql"

echo "Downloading Chinook PostgreSQL dump..."
wget -qO "$TMP_FILE" "$URL"

echo "Loading Chinook into PostgreSQL..."
# The pinned v1.4.4 dump contains only CREATE TABLE/INSERT statements (unlike
# newer dumps, which create a database and reconnect with \c). Load it into the
# database created by the official postgres entrypoint.
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" -f "$TMP_FILE"

rm -f "$TMP_FILE"
echo "Chinook loaded."
