| Metric (mean, min-max over runs) | prompt | grammar |
|---|---|---|
| Valid JSON rate | 100.0% (100.0%-100.0%) | 100.0% (100.0%-100.0%) |
| Schema-valid rate | 54.3% (53.0%-56.0%) | 100.0% (100.0%-100.0%) |
| Invalid rate | 45.7% (44.0%-47.0%) | 0.0% (0.0%-0.0%) |
| Field accuracy (invalid = 0) | 44.4% (43.6%-45.4%) | 75.3% (74.4%-76.5%) |
| Notional cost / run, no cache | $0.1340 (0.0805-0.1609) | $0.1522 (0.1345-0.1613) |
| Notional cost / run, with measured cache hits | $0.1340 (0.0805-0.1609) | $0.1522 (0.1345-0.1613) |
| Seconds / run | 934 | 24232 |
|   field: domain | 49.7% | 90.2% |
|   field: notice_type | 40.0% | 66.5% |
|   field: expires_on | 45.3% | 70.7% |
|   field: registrar | 31.0% | 49.5% |
|   field: amount_due | 51.0% | 86.3% |
|   field: currency | 49.0% | 76.8% |
|   field: action_required | 45.0% | 87.2% |
|   type: expiry | 22.3% | 66.3% |
|   type: other | 56.6% | 64.6% |
|   type: payment | 24.5% | 79.3% |
|   type: renewal | 40.8% | 76.9% |
|   type: suspension | 67.1% | 83.7% |
|   type: transfer | 77.2% | 91.2% |
