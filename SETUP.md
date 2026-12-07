# ตั้งค่าให้รันพยากรณ์จริงบน GitHub Actions

ทำครั้งเดียว ทุกค่าเป็นความลับ ใส่เองในหน้าตั้งค่า ห้าม commit ลง repo นี้ (Public)

## 1. Supabase: สร้างตาราง

เปิด Supabase › SQL Editor แล้ววางไฟล์ `supabase/migrations/20261027000100_forecast_runs.sql` จาก repo เว็บ (flood-intelligence) กด Run
ได้ตาราง `forecast_runs`, `forecast_run_steps`, `forecast_values`, `forecast_plans`

## 2. GitHub repo นี้: Settings › Secrets and variables › Actions › New repository secret

| ชื่อ | ค่า |
| --- | --- |
| `SUPABASE_URL` | ค่าเดียวกับใน repo เว็บ |
| `SUPABASE_BACKEND_KEY` | ค่าเดียวกับใน repo เว็บ (sb_secret_…) |
| `DATA_REPO_TOKEN` | Fine-grained token: github.com › Settings › Developer settings › Fine-grained tokens › Generate · Repository access: เฉพาะ `flood-intelligence` · Permissions: Contents = Read and write |

`DATA_REPO_TOKEN` ใช้อ่านข้อมูลจาก repo private, บันทึกชุดข้อมูลที่อัปเดตแล้วกลับเข้า `forecasting/1-reservoir-inflow/data` ทุกรอบที่ดึงข้อมูลครบ (ถ้ารอบไหนดึงไม่ได้ จะได้ถอยไปใช้ข้อมูลเมื่อวาน) และเป็นกุญแจเข้ารหัสข้อมูลที่ส่งต่อระหว่างงาน (artifact ของ repo public ใครก็โหลดได้ จึงเข้ารหัสไว้)
ถ้ายังไม่ใส่ cron จะข้ามไปเฉย ๆ ไม่ error

## 3. Cloudflare Pages (เว็บ): Settings › Variables and Secrets › Production › Add (Type: Secret)

| ชื่อ | ค่า |
| --- | --- |
| `GITHUB_DISPATCH_TOKEN` | Fine-grained token อีกอัน · Repository access: เฉพาะ `forecasting-for-app-water-management` · Permissions: Actions = Read and write |

ปุ่ม Run ใน Forecast HQ ใช้ token นี้สั่ง workflow และใช้ `ADMIN_PASSWORD`, `SUPABASE_URL`, `SUPABASE_BACKEND_KEY` ที่มีอยู่แล้ว

## รอบที่รัน

| รอบ | เวลา (ไทย) | ทำอะไร | ใช้เวลาโดยประมาณ |
| --- | --- | --- | --- |
| รายวัน | ทุกวัน 01:17 (สำรอง 04:47 ถ้ารอบหลักไม่เริ่ม) | Nowcast สิ้นเดือน + 1–3 เดือน (โจทย์ 1), Inflow 1–7 วันด้วยฝนพยากรณ์ ECMWF/GFS/ICON/JMA (โจทย์ 1B) ใช้คะแนนและแชมป์จากรอบรายเดือนล่าสุด | 10–20 นาที |
| รายเดือน | วันที่ 2 เวลา 02:37 (สำรอง 06:07) | 12 เดือน + Backtest ทุกโมเดล แล้วเลือก Gate / น้ำหนัก / แชมป์ใหม่ | 1–3 ชั่วโมง (โมเดลรันขนานกัน) |
| กดเอง | ปุ่ม Run ใน Forecast HQ หรือ Actions › Forecast run › Run workflow | เลือกรายวันหรือรายเดือน | ตามชนิด |

**รอบรายวันและการกด Run รายวัน** ดึงข้อมูลใหม่ก่อนทุกครั้ง แล้วเทียบกับรอบที่เสร็จล่าสุด โมเดลกับอ่างคู่ไหนข้อมูลไม่เปลี่ยนจะใช้ผลเดิม (Animation ยังเล่นให้ดูกระบวนการ) รันใหม่เฉพาะคู่ที่ข้อมูลเปลี่ยน โมเดลที่ใช้ฝนพยากรณ์รันใหม่อย่างน้อยวันละครั้ง เพราะฝนพยากรณ์เปลี่ยนทุกรอบ รอบรายเดือนรันครบเสมอ

**รอบแรกให้กดรายเดือน** เพราะรอบรายวันต้องใช้คะแนน Backtest จากรอบรายเดือน

## ข้อมูลและโมเดลอยู่ที่ไหน

- ข้อมูล: ดึงจาก repo private ทุกครั้งที่รัน แล้วอัปเดต RID รายวันและฝนสถานี ThaiWater ล่าสุด (รอบรายเดือนอัปเดตความชื้นดินและ ENSO/IOD ด้วย) ไม่เก็บใน repo นี้
- torch รุ่น CPU และแพ็กเกจ: cache ของ pip บน GitHub
- weights ของ Chronos-2, TimesFM, Moirai: โหลดจาก Hugging Face ครั้งแรก แล้วเก็บใน cache ของ GitHub Actions (ฟรี สูงสุด 10 GB ต่อ repo; cache ที่ไม่ได้ใช้ 7 วันจะถูกลบแล้วโหลดใหม่เอง)
- ผล: Supabase ตาราง `forecast_runs.summary` (ทุกอย่างที่ HQ แสดง) และ `forecast_values` (P10/P50/P90 ทุกโมเดล)
- รายงาน Excel (zip): ทุกรอบสร้างไฟล์สรุป + ไฟล์แยกทุกโมเดล เก็บใน Supabase Storage bucket `forecast-reports` (private, สร้างเองครั้งแรก) ดาวน์โหลดจากปุ่ม 📦 รายงาน ในหน้า HQ (ใช้รหัส admin) เก็บแค่รอบรายวันล่าสุด 1 ไฟล์ และรอบรายเดือน 12 ไฟล์ล่าสุด รวมไม่เกิน ~200 MB (zip เป็นสำเนาที่อ่านง่ายของ dataset ใน Git และผลใน `forecast_values` ลบได้โดยไม่เสียข้อมูล)
- ผลพยากรณ์ (`forecast_runs` + `forecast_values`): Supabase เก็บแค่รอบของเดือนนี้และเดือนก่อน (เวลาไทย) บวกรอบรายเดือนล่าสุดและรอบล่าสุด ส่วนที่เก่ากว่าย้ายเป็นไฟล์ `apps/web/public/hq/archive/forecast_results_YYYY-MM.zip` (values.csv + runs.jsonl, ~4 MB/เดือน) ใน repo private `flood-intelligence` พร้อม `index.json` (`pipeline/results_archive.py`) เว็บ deploy ไฟล์เอง เปิดได้เฉพาะผู้ดูแลที่ล็อกอิน และโหลดได้จากปุ่ม 📦 รายงาน ลบออกจาก Supabase ก็ต่อเมื่อ commit แล้วอ่านไฟล์กลับมาครบทุกรอบทุกแถว (ต้องใช้ `DATA_REPO_TOKEN` สิทธิ์ Contents: Read and write ถ้าเป็น Read-only จะไม่ย้ายและไม่ลบอะไร)
- 3 อ่างรวมพยากรณ์ 2 แบบแข่งกัน: แบบรวม (THREE) และแบบแยกดอกกราย/คลองใหญ่/หนองปลาไหลแล้วบวก (ชื่อโมเดลลงท้าย `+sum`) Backtest เลือกเอง
- Chronos-2 fine-tune เทรนเฉพาะรอบรายเดือน (ครั้งละ ~13 นาที) รอบรายวันใช้ผลรายเดือนล่าสุด

## License ของ weights

Chronos-2 และ TimesFM 2.5: Apache-2.0 · Moirai 2.0: **CC BY-NC 4.0 (ห้ามใช้เชิงพาณิชย์)** ถ้าระบบนี้ใช้ในงานขององค์กรที่เป็นธุรกิจ ให้ตัด `12_moirai` ออกจาก `pipeline/plan.py`
