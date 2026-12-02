# Backtest results (kept for good)

Every monthly forecast run writes the rolling backtest of each model here and commits it to `main`
(pull it with GitHub Desktop to keep a copy on your computer).

`backtests/<task>/<model>/<site>.csv`, one row per origin and step:

| column | meaning |
| --- | --- |
| origin | first month (Task 1) or day (Task 1B) of the forecast |
| step | 1 = that month/day, 2 = the next, ... |
| p10, p50, p90 | the forecast made at that origin (P50 is the one scored) |
| actual | the recorded inflow known when the file was written (empty = not recorded yet) |
| h | hash of everything that forecast was made from (data up to the origin + model code) |

How it is used: Task 1 models are refitted at every origin (as the live forecast is refitted every run).
A cell whose hash did not change is reused, so each monthly run only computes the new month, and the
actuals of older cells are filled in as they are recorded. The champion is chosen from the MAE of steps 1-3.
Changing a model's code (or the data before an origin) makes the next monthly run compute those cells again.
Deleting a file makes the next monthly run compute that model and site from scratch.
Models too slow to compute from scratch in one job (Task 1B, Chronos-2 fine-tune) are filled by the
"Backtest backfill" workflow (Actions > Backtest backfill > Run workflow; type model folders to redo only those),
which splits each model and site over parallel jobs.

ภาษาไทย: ไฟล์ผลทดสอบย้อนหลังของทุกโมเดล รอบรายเดือน (วันที่ 2) จะเพิ่มเฉพาะเดือนใหม่ แล้ว commit ขึ้น main
ให้ Pull ใน GitHub Desktop เพื่อเก็บไว้ในเครื่อง
