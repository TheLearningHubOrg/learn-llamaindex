# Deployment Runbook

Production deploys run through the release pipeline only. Nobody deploys from
a laptop. A deploy needs a green CI run on the main branch and one approving
review on the release pull request.

Deploys are frozen from Friday 15:00 until Monday 09:00 local time, and during
the last week of December. Hotfixes during a freeze need sign-off from the
on-call engineering manager.

Every deploy uses a canary: 5 percent of traffic for 15 minutes, then 50
percent for 15 minutes, then 100 percent. The pipeline rolls back on its own
when the canary error rate rises above 2 percent.
