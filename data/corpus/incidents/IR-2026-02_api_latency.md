# Incident Report IR-2026-02: Fleet API Dispatch Queue Degradation

- **Date:** 11 February 2026
- **Duration:** 03:20 to 04:12 UTC (52 minutes)
- **Severity:** Critical
- **Affected sites:** 14 hospital sites in North America

## Summary and root cause

At 03:20 UTC, p99 latency on `POST /v2/deliveries` rose from 140 ms to 6.8 seconds and 11 percent of requests timed out with HTTP 504. A schema migration deployed 18 minutes earlier added a status filter query on the 42-million-row `delivery_events` table without a composite index on `(site_id, created_at)`, triggering sequential table scans under load.

## Resolution and preventive changes

On-call engineering acknowledged the page in 6 minutes, rolled back the query change at 03:58 UTC, and created the missing index concurrently (`CREATE INDEX CONCURRENTLY`), restoring normal latency by 04:12 UTC. All database migrations now require an automated `EXPLAIN ANALYZE` plan check in CI rejecting sequential scans on tables exceeding 100,000 rows.
