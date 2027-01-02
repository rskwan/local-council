# Migration Plan: Replace `plan_code` with `plan_tier`

## Goal
Migrate `subscriptions.plan_code` (`'starter' | 'pro' | 'ent'`) to a normalized integer `subscriptions.plan_tier` (`1 | 2 | 3`) with zero downtime.

## Rollout Steps (Single Release v2.14)
1. Run `migration.sql` Step 1 (`ADD COLUMN plan_tier SMALLINT`) before deploying v2.14.
2. Run the backfill script (`UPDATE subscriptions SET plan_tier = ... WHERE plan_tier IS NULL`) in batches of 10,000 rows until 0 rows remain.
3. Deploy v2.14 (rolling deploy across 6 instances). v2.14 reads and writes `plan_tier` only.
4. Immediately after `migration.sql` backfill finishes and deployment starts, run `migration.sql` Step 3 (`ALTER TABLE subscriptions ALTER COLUMN plan_tier SET NOT NULL; ALTER TABLE subscriptions DROP COLUMN plan_code;`) to keep the schema clean.
