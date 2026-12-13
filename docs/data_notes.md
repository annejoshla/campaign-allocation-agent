# Dataset discovery notes

## Join keys and record ownership

- A request supplies `case_id` and `campaign_id`. The campaign brief is a static Markdown file named for the campaign brand; its front matter/body identifies the campaign ID.
- `case_scopes.case_id` selects the case's scopes. Eligible client scope rows have `eligible = 1`; peer/reference scopes have `case_id IS NULL` and `eligible IS NULL`. `scope_id` joins a scope to `delivery_report.scope_id`.
- `delivery_report.delivery_id` is the shared key into outcome, secondary, A/B-test, and video-segment records. `delivery_report.ad_id` joins `ads.ad_id`.
- `ads.campaign_id` and `ads.ad_source` distinguish client campaign ads (`campaign`) from competitor ads (`peer`). A peer ad may be a benchmark, never an allocation candidate.
- `ad_limits` constrains the `(scope_id, ad_id)` pair. Scope-level spend caps come from `case_scopes.max_spend_usd`.
- `ab_tests` records one row per comparison arm and delivery; aggregate metrics must be recomputed by arm from those delivery IDs and their reports.
- Creative media paths in `ads.media_path` are relative to the repository's `dataset/` directory.

## Date cutoff

Treat the request's `as_of` date as inclusive. Keep only records published on or before that date:

| Evidence | Date fields and cutoff use |
| --- | --- |
| Delivery | `delivery_report.delivery_date <= as_of`; it is a delivery date, not a report publication date. |
| Outcome/funnel | `outcome_reports.reported_on <= as_of`. A non-null `settles_on` after `as_of` means the result is still pending; the schema requires `count IS NULL` in that case. Do not treat it as a confirmed zero. |
| Secondary metric | `secondary_reports.reported_on <= as_of`; likewise treat a future `settles_on` as pending, not as a value. |
| Ad-specific limits | Both `effective_on <= as_of` and `reported_on <= as_of` are needed for a limit usable at the decision date. |
| Completed comparison | `ab_tests.reported_on <= as_of`. Arm deliveries still need to be evaluated against the cutoff and their own settled reports. |
| Video segments | `video_segment_metrics.reported_on <= as_of`. Segment timestamps are offsets from the original media start, in milliseconds. |
| Scope and brief | Scope eligibility/caps and campaign briefs have no dated version fields; the supplied records are the available snapshot. |

For versioned outcome and secondary reports, select the latest eligible publication for the requested event/metric, but preserve a pending state when its settlement date is after the cutoff. Never query a later report as evidence for the current plan.

## Units and interpretation

- `secondary_reports.numerator / denominator` is a proportion. Output and request limits use **percent units**: multiply the raw proportion by 100. For example, 1/25 is 4%, and a limit of 10 means 10%, not 0.10.
- `secondary_limit_pct` therefore represents percentage points. Apply the request's operator to the metric value in percent. For denominators below 20, use the conservative 95% Wilson bound in the direction that makes a limit harder to pass; for 20 or more, use the observed proportion. The 20-observation threshold preserves the sample plans' treatment of reviewed cohorts of 20+ while flagging smaller cohorts as uncertain.
- `delivery_report.spend_usd`, scope/ad `max_spend_usd`, and request `budget_usd` are USD.
- Outcome `count` is the count for the named `event`; only the request's `success_event` is the primary qualifying outcome. Rates and cost-per-outcome must be recomputed from counts and delivery spend, not inferred from clicks or precomputed values.
- Ad-specific `remaining_capacity` is a count, while `max_spend_usd` is a USD cap. Do not convert either into a percentage.

## SQLite inventory

Each database contains one table. Discovery printed each table's complete `.schema`, row count, and three sample rows.

| Database | Table | Rows | Important identifiers |
| --- | --- | ---: | --- |
| `ab_tests.sqlite` | `ab_tests` | 210 | `comparison_id`, `arm_id`, `delivery_id`, `reported_on` |
| `ad_limits.sqlite` | `ad_limits` | 792 | `limit_id`, `scope_id`, `ad_id`, effective/publication dates |
| `ads.sqlite` | `ads` | 221 | `ad_id`, `campaign_id`, `ad_source`, copy, CTA, media path |
| `case_scopes.sqlite` | `case_scopes` | 1,239 | `scope_id`, `case_id`, eligibility, spend cap, audience dimensions |
| `delivery_report.sqlite` | `delivery_report` | 2,155 | `delivery_id`, `scope_id`, `ad_id`, delivery date, counts, spend |
| `outcome_reports.sqlite` | `outcome_reports` | 4,571 | `report_id`, `delivery_id`, event/stage/count, publication/settlement dates |
| `secondary_reports.sqlite` | `secondary_reports` | 2,193 | `report_id`, `delivery_id`, metric/counts/window, publication/settlement dates |
| `video_segment_metrics.sqlite` | `video_segment_metrics` | 594 | `segment_report_id`, `delivery_id`, millisecond range, playbacks, CTA clicks |

The request files contain 500 scored rows and 37 sample rows. `sample_output.csv` has 37 worked rows; `dataset/output.csv` is an empty template with the required eight-column header. Its JSON field guide requires every `_json` cell to be an array of objects.

## Ambiguities to handle conservatively

- A case scope has no date/version field, and a brief has no effective date. They are treated as the supplied case snapshot, not historical time series.
- A report's publication date and `settles_on` are distinct. A published row can exist by `as_of` while its value is still unsettled; retain the record ID but mark its result pending.
- A secondary report's `window_days` describes its review window, while `reported_on` controls availability. Do not treat a partially observed window as a fully settled rate.
- The request may say a creative is “under review” while an outcome or secondary report is pending. Pending evidence cannot qualify a placement for funding under the conservative policy.
- Request text may specify special test prices, one-time fees, or result deadlines. These are case-specific inputs in `question`; do not assume the campaign brief's total/testing budgets are the current remaining budget.
