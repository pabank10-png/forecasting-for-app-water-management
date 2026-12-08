# Snapshot collector (เก็บข้อมูลที่ API ให้แค่ค่าล่าสุด)

API บางตัว เช่น `api_service` ของ สสน. (HII) ให้แค่ค่าล่าสุดของแต่ละสถานี ขอย้อนหลังไม่ได้ ถ้าไม่เก็บเองทุกรอบ ข้อมูลจะหายไป
งานนี้ดึงทุก 10 นาที (`.github/workflows/wi-snapshots.yml`, สั่งจาก cron-job.org) แล้วเก็บทุกค่าที่ยังไม่เคยเก็บลง GitHub Releases ของ repo นี้ ไม่ใช้ Supabase

## ไฟล์ที่ได้

Release `snapshots-YYYY-MM` (หนึ่ง Release ต่อเดือน)

| ไฟล์ | เนื้อหา |
| --- | --- |
| `hii-waterlevel-YYYY-MM-DD.csv.gz` | ระดับน้ำ m MSL + discharge ของสถานีโทรมาตร สสน. ทุก 10 นาที (mid=103) |
| `hii-rain-hourly-YYYY-MM-DD.csv.gz` | ฝน 10 นาที / 1 ชม. / 24 ชม. / วันนี้ (mid=98) |
| `hii-rain-daily-YYYY-MM-DD.csv.gz` | ฝนสะสมวันนี้ ทุก 10 นาที (mid=97) ผลต่างระหว่างแถว = ฝนช่วง 10 นาทีนั้น |
| `hii-metadata-YYYY-MM-DD.json.gz` / `hii-metadata-latest.json.gz` | ข้อมูลสถานี (mid=105) เก็บใหม่เฉพาะวันที่เปลี่ยน |

- 1 แถว = 1 สถานี × 1 เวลาที่วัด (ซ้ำไม่เก็บ) วันที่ในชื่อไฟล์คือวันของเวลาที่วัด ตามเวลาไทย
- คอลัมน์ตรงกับที่ API ส่งมา + `fetched_at` (UTC)
- จับคู่สถานี: `tele_station_id` ของข้อมูล = `id` ของ metadata
- สถานีที่ไม่ส่งค่ามาเกิน `max_age_days` (ค่าเก่าค้าง) ไม่เก็บ

## เพิ่มแหล่งข้อมูลใหม่

1. เพิ่ม 1 รายการใน `sources.json`
   - `mode: "rows"` สำหรับข้อมูลรายสถานี ต้องมี `id_field` และ `time_field`
   - `mode: "reference"` สำหรับข้อมูลทั้งก้อนที่เปลี่ยนไม่บ่อย (เช่น metadata) ใส่ `every_hours` เพื่อไม่ต้องดึงทุก 10 นาที
   - `url` ใส่ `{key}` ตรงที่ต้องใช้รหัส และ `key_env` = ชื่อ Secret
2. ใส่รหัสเป็น GitHub Secret ชื่อเดียวกับ `key_env` (Settings → Secrets and variables → Actions) ห้ามใส่รหัสลงในไฟล์ เพราะ repo นี้เป็น public
3. เพิ่มบรรทัด `ชื่อSecret: ${{ secrets.ชื่อSecret }}` ใน `wi-snapshots.yml`

แหล่งที่ไม่ต้องใช้รหัส ไม่ต้องใส่ `key_env`

## ทดสอบ

```
python3 tests/test_snapshots.py
HII_EID_WATERLEVEL=... python3 collectors/snapshots/collect.py --work /tmp/snap --dry-run --only hii-waterlevel
```
`--dry-run` ไม่โหลดหรืออัปโหลด Release เขียนแค่ไฟล์ใน `--work`

## ใช้ในโมเดล

`common/hii_snapshots.py` อ่านไฟล์ใน Release เป็นตารางรายชั่วโมง (เวลาไทย) ให้ Task 2 ใช้คู่กับข้อมูลย้อนหลังรายชั่วโมงเดิม
`hourly_level()` ระดับน้ำ, `hourly_rain()` ฝนต่อชั่วโมงจากผลต่างของฝนสะสมทุก 10 นาที, `metadata()` ข้อมูลสถานี
