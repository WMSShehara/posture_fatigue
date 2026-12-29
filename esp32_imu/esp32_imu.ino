/*
  esp32_imu.ino  -  MPU6050 -> ESP32 -> USB cable to the PC at 100 Hz
                    + I2C LCD and 3 posture LEDs        (single file)

  Tools > Board: "ESP32 Dev Module"  (NOT Arduino Uno, NOT Arduino Nano ESP32)

  Wiring:
     LCD (I2C, 0x27)    SDA GPIO21, SCL GPIO22   (Wire)
     MPU6050 (0x68)     SDA GPIO25, SCL GPIO26   (Wire1, its own bus)
     LEDs to GND via ~220 ohm: green GPIO12, blue GPIO13, red GPIO14
     (GPIO12 is a boot pin: its LED must go to GND, not 3V3)

  Output (USB serial, 115200 baud):  seq,millis,ax,ay,az,gx,gy,gz
  Commands:  z = re-zero angle (sit upright),  f = feedback on/off (OFF at start)

  Feedback OFF (recording): green blinks, LCD "REC" + count, no angle shown.
  Feedback ON (demo): green OK, blue above FLEX_WARN_DEG, red above it > WARN_HOLD_S.
  Red + "MPU ERROR": MPU6050 not answering on GPIO25/26.

  Library: LiquidCrystal_I2C (Frank de Brabander), Library Manager.
*/
#ifndef ARDUINO_ARCH_ESP32
#error "Wrong board: choose Tools > Board > ESP32 Arduino > ESP32 Dev Module"
#endif
#ifdef ARDUINO_NANO_ESP32
#error "Wrong board: Arduino Nano ESP32 selected. Choose ESP32 Dev Module"
#endif

#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// ---- pins
static constexpr int kLcdSdaPin = 21;      // LCD on the first I2C controller
static constexpr int kLcdSclPin = 22;
static constexpr uint8_t kLcdAddr = 0x27;
static constexpr int kMpuSdaPin = 25;      // MPU6050 on its own controller
static constexpr int kMpuSclPin = 26;
static constexpr uint8_t kMpuAddr = 0x68;
static constexpr int kLedGreen = 12;
static constexpr int kLedBlue  = 13;
static constexpr int kLedRed   = 14;

// ---- settings (update FLEX_WARN_DEG from train_model.py output)
#define FLEX_WARN_DEG 20       // degrees above neutral = "slouching"
#define WARN_HOLD_S   60       // seconds above threshold before red
#define FLEX_SIGN     1        // same as FLEX_SIGN in common.py
#define GYRO_SIGN     1        // set -1 if the LCD angle overshoots or lags when you bend
const uint32_t PERIOD_US = 10000;   // 100 Hz
const float ALPHA = 0.98f;

TwoWire &mpuBus = Wire1;
LiquidCrystal_I2C lcd(kLcdAddr, 16, 2);

// shared between the sampling loop (core 1) and the display task (core 0)
volatile float    gFlex = 0;
volatile bool     gFeedback = false;
volatile bool     gMpuOk = false;
volatile bool     gZeroing = false;
volatile uint32_t gOverSinceMs = 0;     // 0 = not above threshold
volatile uint32_t gSeq = 0;

uint32_t nextT = 0;
float angle = 0, neutral = 0;

// ------------------------------------------------------------------ MPU6050
bool mpuWrite(uint8_t reg, uint8_t val) {
  mpuBus.beginTransmission(kMpuAddr);
  mpuBus.write(reg);
  mpuBus.write(val);
  return mpuBus.endTransmission() == 0;
}

bool mpuRead(float &ax, float &ay, float &az, float &gx, float &gy, float &gz) {
  mpuBus.beginTransmission(kMpuAddr);
  mpuBus.write(0x3B);
  if (mpuBus.endTransmission(false) != 0) return false;
  if (mpuBus.requestFrom(kMpuAddr, (uint8_t)14) != 14) return false;
  int16_t v[7];
  for (int i = 0; i < 7; i++) {
    uint8_t hi = mpuBus.read();
    uint8_t lo = mpuBus.read();
    v[i] = (int16_t)((hi << 8) | lo);
  }
  ax = v[0] / 16384.0f; ay = v[1] / 16384.0f; az = v[2] / 16384.0f;   // +-2 g
  gx = v[4] / 131.0f;   gy = v[5] / 131.0f;   gz = v[6] / 131.0f;     // +-250 deg/s
  return true;
}

bool mpuInit() {
  mpuBus.beginTransmission(kMpuAddr);
  mpuBus.write(0x75);                          // WHO_AM_I
  if (mpuBus.endTransmission(false) != 0) return false;
  if (mpuBus.requestFrom(kMpuAddr, (uint8_t)1) != 1) return false;
  mpuBus.read();
  return mpuWrite(0x6B, 0x00)                  // wake up
      && mpuWrite(0x1A, 0x03)                  // DLPF 44 Hz
      && mpuWrite(0x1B, 0x00)                  // gyro +-250 deg/s
      && mpuWrite(0x1C, 0x00);                 // accel +-2 g
}

float accAngle(float ax, float az) { return FLEX_SIGN * atan2f(az, ax) * 57.2958f; }  // x axis up

void zeroAngle() {
  gZeroing = true;
  float sum = 0, ax, ay, az, gx, gy, gz;
  int n = 0;
  for (int i = 0; i < 200; i++) {              // 2 s average
    if (mpuRead(ax, ay, az, gx, gy, gz)) { sum += accAngle(ax, az); n++; }
    delay(10);
  }
  if (n) { neutral = sum / n; angle = neutral; }
  gZeroing = false;
  nextT = micros();
}

void handleCmd(char c) {
  if (c == 'z') zeroAngle();
  if (c == 'f') { gFeedback = !gFeedback; gOverSinceMs = 0; }
}

// ------------------------------------------------- display task (core 0)
void setLeds(bool g, bool b, bool r) {
  digitalWrite(kLedGreen, g);
  digitalWrite(kLedBlue, b);
  digitalWrite(kLedRed, r);
}

void displayTask(void *) {
  uint32_t lastLcd = 0;
  char row0[17], row1[17];
  for (;;) {
    uint32_t now = millis();
    bool blink = (now / 500) % 2;
    uint32_t over = gOverSinceMs;
    bool alert = over && (now - over > WARN_HOLD_S * 1000UL);

    if (!gMpuOk)           setLeds(false, false, true);
    else if (gZeroing)     setLeds(false, true, false);
    else if (!gFeedback)   setLeds(blink, false, false);
    else if (alert)        setLeds(false, false, true);
    else if (over)         setLeds(false, true, false);
    else                   setLeds(true, false, false);

    if (now - lastLcd >= 500) {
      lastLcd = now;
      if (!gMpuOk) {
        snprintf(row0, sizeof(row0), "MPU ERROR       ");
        snprintf(row1, sizeof(row1), "Chk SDA25 SCL26 ");
      } else if (gZeroing) {
        snprintf(row0, sizeof(row0), "Sit upright...  ");
        snprintf(row1, sizeof(row1), "Zeroing angle   ");
      } else if (!gFeedback) {
        snprintf(row0, sizeof(row0), "REC %10lu  ", (unsigned long)gSeq);
        snprintf(row1, sizeof(row1), "Feedback OFF    ");
      } else {
        snprintf(row0, sizeof(row0), "Flex %5.1f deg  ", (float)gFlex);
        if (over) snprintf(row1, sizeof(row1), "%-7s %4lus   ", alert ? "SIT UP!" : "Slouch",
                           (unsigned long)((now - over) / 1000));
        else      snprintf(row1, sizeof(row1), "Posture OK      ");
      }
      lcd.setCursor(0, 0); lcd.print(row0);
      lcd.setCursor(0, 1); lcd.print(row1);
    }
    vTaskDelay(pdMS_TO_TICKS(50));
  }
}

// ------------------------------------------------------------------ setup
void setup() {
  Serial.begin(115200);
  pinMode(kLedGreen, OUTPUT);
  pinMode(kLedBlue, OUTPUT);
  pinMode(kLedRed, OUTPUT);
  setLeds(true, true, true);                   // LED test at power-up
  delay(300);
  setLeds(false, false, false);

  Wire.begin(kLcdSdaPin, kLcdSclPin);          // LCD bus
  lcd.init();
  lcd.backlight();
  lcd.print("Starting...");

  mpuBus.begin(kMpuSdaPin, kMpuSclPin, 400000); // MPU bus
  gMpuOk = mpuInit();

  xTaskCreatePinnedToCore(displayTask, "display", 4096, nullptr, 1, nullptr, 0);

  if (gMpuOk) {
    delay(500);
    zeroAngle();                               // sit upright at power-up
  }
  nextT = micros();
}

// ------------------------------------------------------- sampling (core 1)
void loop() {
  while (Serial.available()) handleCmd(Serial.read());

  if ((int32_t)(micros() - nextT) < 0) return;
  nextT += PERIOD_US;
  if ((int32_t)(micros() - nextT) > (int32_t)(5 * PERIOD_US)) nextT = micros();  // resync after a stall

  float ax, ay, az, gx, gy, gz;
  if (!mpuRead(ax, ay, az, gx, gy, gz)) {
    gMpuOk = false;
    mpuInit();                                 // try to recover (loose wire)
    return;
  }
  gMpuOk = true;

  char line[96];
  snprintf(line, sizeof(line), "%lu,%lu,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f\n",
           (unsigned long)gSeq, (unsigned long)millis(), ax, ay, az, gx, gy, gz);
  gSeq = gSeq + 1;
  Serial.print(line);

  // posture estimate on the ESP32 itself (drives LEDs/LCD without the PC)
  angle = ALPHA * (angle + GYRO_SIGN * FLEX_SIGN * gy * PERIOD_US / 1e6f)
        + (1 - ALPHA) * accAngle(ax, az);
  float flex = angle - neutral;
  gFlex = flex;

  if (gFeedback && flex > FLEX_WARN_DEG) {
    if (!gOverSinceMs) gOverSinceMs = millis() | 1;   // |1 so it is never 0
  } else {
    gOverSinceMs = 0;
  }
}