-- Run with psql on a local development cluster before the first Django migration.
-- Migrations grant privileges to these roles even with the graph overlay off.
-- Never change a role that the database administrator has already provisioned.
\set ON_ERROR_STOP on
SELECT format('CREATE ROLE %I NOLOGIN', role_name)
FROM (VALUES ('aquillm_projection_source'), ('aquillm_projection_state')) AS needed(role_name)
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = role_name)
\gexec
