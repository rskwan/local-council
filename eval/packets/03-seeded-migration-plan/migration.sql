-- Step 1: Add new column
ALTER TABLE subscriptions ADD COLUMN plan_tier SMALLINT;

-- Step 2: Backfill (run in batches by script until 0 rows updated)
UPDATE subscriptions
SET plan_tier = CASE plan_code
    WHEN 'starter' THEN 1
    WHEN 'pro' THEN 2
    WHEN 'ent' THEN 3
    ELSE 1
END
WHERE id IN (
    SELECT id FROM subscriptions
    WHERE plan_tier IS NULL
    LIMIT 10000
);

-- Step 3: Enforce constraint and clean up legacy column
ALTER TABLE subscriptions ALTER COLUMN plan_tier SET NOT NULL;
ALTER TABLE subscriptions DROP COLUMN plan_code;
