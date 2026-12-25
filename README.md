It looks like you accidentally pasted the extra line at the bottom (`Once you've pushed README.md...`) and the trailing triple backticks (`````) into your `README.md`—and you're missing the teammates' credit bullet.

Here is the clean, final version ready to copy and overwrite your entire `README.md`:

```markdown
# Dual-Factor Biometric Attendance System

A dual-factor biometric attendance terminal that combines **contactless facial recognition for check-in (entrance)** and **optical fingerprint verification for check-out (exit)**. An **ESP32-S3-CAM** serves as the Wi-Fi hardware node (camera stream, fingerprint API, and OLED feedback), while a **Python** backend handles deep-learning inference, sequential validation, SQLite logging, and CSV reporting.

## How It Works

1. **Setup (`enroll`):** Student reference photos are converted into 128-D facial embeddings (`embeddings.npz`) using YuNet and SFace, and linked to each student's fingerprint ID (`fp_id`) in a local SQLite database (`attendance.db`).
2. **Check-In (Entrance):** The ESP32-S3-CAM streams live video (`/stream`) over Wi-Fi. When a student's face matches across 3 consecutive frames, Python logs `Time In` and updates the OLED screen (`/oled`).
3. **Check-Out (Exit):** Python polls the AS608 fingerprint sensor (`/fp/scan`). When an enrolled finger matches a student who has already checked in, Python logs `Time Out` and updates the OLED. Unchecked-in exits are rejected (`NO ENTRANCE LOG`).
4. **Report (`report`):** Attendance records export to a session CSV sheet categorizing every student as `Checked Out`, `Checked In`, or `Absent`.

## Hardware Wiring (ESP32-S3-CAM)

### SSD1306 0.96" I2C OLED Display
| OLED Pin | ESP32-S3-CAM Pin | Function |
| :--- | :--- | :--- |
| **GND** | **GND** | Common ground |
| **VCC** | **3V3** | Power supply |
| **SDA** | **GPIO 21** | I2C data line |
| **SCL** | **GPIO 47** | I2C clock line |

### AS608 Optical Fingerprint Sensor
| AS608 Pin | Wire Color | ESP32-S3-CAM Pin | Function |
| :--- | :--- | :--- | :--- |
| **Pin 1 (VCC)** | Red | **5V** | Power supply |
| **Pin 2 (RX)** | Yellow | **GPIO 44** (`PIN_RX`) | UART1 Receive |
| **Pin 3 (TX)** | White | **GPIO 43** (`PIN_TX`) | UART1 Transmit |
| **Pin 4 (GND)** | Black | **GND** | Common ground |

> **Note:** Because `GPIO 43` and `GPIO 44` are shared with the onboard USB-to-serial chip, disconnect the USB cable and power the ESP32-S3-CAM via an external 5V supply during live polling.

## Project Structure

```text
├── attendance.py          # Main Python app (enrollment, face/fingerprint tracking, reporting)
├── requirements.txt       # Python dependencies
├── esp32_firmware/        # ESP32-S3-CAM firmware (PlatformIO / Arduino)
└── .gitignore             # Excludes private photos, DBs, embeddings, CSVs, and build caches

```

## Setup & Usage

### 1. ESP32-S3-CAM Firmware

1. Open `esp32_firmware/` in PlatformIO (or Arduino IDE).
2. Set your Wi-Fi credentials (`WIFI_SSID` and `WIFI_PASS`) in `src/main.cpp`.
3. Flash the board, then power it from an external 5V supply and note the printed IP address.

### 2. Python Backend

Install dependencies:

```bash
pip install -r requirements.txt

```

Prepare your local files (kept out of version control by `.gitignore`):

* `students.csv` with student metadata (`reg_no`, `name`, `department`, `level`, `fp_id`)
* `photos/` containing reference portraits named to match `students.csv`
* OpenCV ONNX models (`face_detection_yunet_2023mar.onnx` and `face_recognition_sface_2021dec.onnx`)

Run the workflow:

```bash
python attendance.py enroll
python attendance.py run
python attendance.py report

```

*(Add `--headless` to `run` if you don't need the live video window.)*

## Credits

Completed as an undergraduate Electrical Engineering group project.

* **My contributions:** ESP32-S3-CAM firmware & peripheral integration (UART1/I2C/HTTP APIs), hardware troubleshooting, and the Python biometric/SQLite backend.
* **Teammates:** Physical hardware coupling and enclosure assembly (mounting the components into the casing).

```

