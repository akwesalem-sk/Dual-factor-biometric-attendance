#include <Arduino.h>
#include <WiFi.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Adafruit_Fingerprint.h>
#include "esp_camera.h"
#include "esp_http_server.h"

// ======================= WIFI CREDENTIALS =======================
const char* WIFI_SSID = "YOUR_WIFI_SSID";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";

// ======================= OLED DISPLAY (I2C) =====================
#define OLED_SDA 21
#define OLED_SCL 47
Adafruit_SSD1306 display(128, 64, &Wire, -1);
bool oledReady = false;

void showOled(const char* line1, const char* line2) {
  if (!oledReady) return;
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 12);
  display.println(line1);
  display.setCursor(0, 36);
  display.println(line2);
  display.display();
}

// ======================= FINGERPRINT UART PINS ==================
int PIN_RX = 44;          // ESP32-S3 GPIO 44 (RX) <- yellow wire
int PIN_TX = 43;          // ESP32-S3 GPIO 43 (TX) -> white wire
long SENSOR_BAUD = 57600;

HardwareSerial mySerial(1);
Adafruit_Fingerprint finger = Adafruit_Fingerprint(&mySerial);
bool fpReady = false;

// ======================= ESP32-S3-CAM PINOUT (OV2640/OV3660) ====
#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  15
#define SIOD_GPIO_NUM  4
#define SIOC_GPIO_NUM  5

#define Y9_GPIO_NUM    16
#define Y8_GPIO_NUM    17
#define Y7_GPIO_NUM    18
#define Y6_GPIO_NUM    12
#define Y5_GPIO_NUM    10
#define Y4_GPIO_NUM    8
#define Y3_GPIO_NUM    9
#define Y2_GPIO_NUM    11
#define VSYNC_GPIO_NUM 6
#define HREF_GPIO_NUM  7
#define PCLK_GPIO_NUM  13

httpd_handle_t stream_httpd = NULL;
httpd_handle_t api_httpd    = NULL;

#define PART_BOUNDARY "123456789000000000000987654321"
static const char* STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* STREAM_BOUNDARY     = "\r\n--" PART_BOUNDARY "\r\n";
static const char* STREAM_PART         = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

// ======================= URL DECODER FOR /oled ==================
static void url_decode(char *dst, const char *src, size_t dst_len) {
  size_t i = 0;
  while (*src && i + 1 < dst_len) {
    if (*src == '%' && src[1] && src[2]) {
      char hex[3] = {src[1], src[2], 0};
      dst[i++] = (char)strtol(hex, NULL, 16);
      src += 3;
    } else if (*src == '+') {
      dst[i++] = ' ';
      src++;
    } else {
      dst[i++] = *src++;
    }
  }
  dst[i] = '\0';
}

// ======================= SENSOR CONNECTION HELPERS ==============
bool connectSensor() {
  mySerial.end();
  mySerial.begin(SENSOR_BAUD, SERIAL_8N1, PIN_RX, PIN_TX);
  delay(1000);
  // Intentionally omit finger.begin() so PIN_RX / PIN_TX stay active
  return finger.verifyPassword();
}

bool autoDetectSensor() {
  const long bauds[] = {57600, 9600, 115200, 19200, 38400};
  const int pinPairs[2][2] = {{44, 43}, {43, 44}};

  for (int i = 0; i < 2; i++) {
    for (long b : bauds) {
      PIN_RX = pinPairs[i][0];
      PIN_TX = pinPairs[i][1];
      SENSOR_BAUD = b;
      if (connectSensor()) return true;
    }
  }
  return false;
}

// ======================= MJPEG STREAM HANDLER (PORT 80) =========
static esp_err_t stream_handler(httpd_req_t *req) {
  camera_fb_t *fb = NULL;
  esp_err_t res = ESP_OK;
  char part_buf[64];

  res = httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
  if (res != ESP_OK) return res;

  while (true) {
    fb = esp_camera_fb_get();
    if (!fb) {
      res = ESP_FAIL;
      break;
    }

    size_t hlen = snprintf(part_buf, sizeof(part_buf), STREAM_PART, fb->len);
    res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY));
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, part_buf, hlen);
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);

    esp_camera_fb_return(fb);
    if (res != ESP_OK) break;
  }
  return res;
}

// ======================= FINGERPRINT SCAN HANDLER (PORT 81) =====
static esp_err_t fp_scan_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "application/json");
  char json[128];

  if (!fpReady) {
    snprintf(json, sizeof(json), "{\"status\":\"error\",\"msg\":\"sensor_not_found\"}");
    return httpd_resp_send(req, json, strlen(json));
  }

  uint8_t p = finger.getImage();
  if (p == FINGERPRINT_NOFINGER) {
    snprintf(json, sizeof(json), "{\"status\":\"no_finger\"}");
    return httpd_resp_send(req, json, strlen(json));
  }
  if (p != FINGERPRINT_OK || finger.image2Tz() != FINGERPRINT_OK) {
    snprintf(json, sizeof(json), "{\"status\":\"error\",\"msg\":\"bad_image\"}");
    return httpd_resp_send(req, json, strlen(json));
  }

  if (finger.fingerSearch() == FINGERPRINT_OK) {
    snprintf(json, sizeof(json), "{\"status\":\"match\",\"id\":%d,\"confidence\":%d}",
             finger.fingerID, finger.confidence);
  } else {
    snprintf(json, sizeof(json), "{\"status\":\"no_match\"}");
  }
  return httpd_resp_send(req, json, strlen(json));
}

// ======================= FINGERPRINT ENROLL HANDLER (PORT 81) ===
static esp_err_t fp_enroll_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "application/json");
  char query[32];
  char id_str[8];
  int id = 1;

  if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK) {
    if (httpd_query_key_value(query, "id", id_str, sizeof(id_str)) == ESP_OK) {
      id = atoi(id_str);
    }
  }

  char json[128];
  if (!fpReady) {
    snprintf(json, sizeof(json), "{\"status\":\"error\",\"msg\":\"sensor_not_found\"}");
    return httpd_resp_send(req, json, strlen(json));
  }

  showOled("ENROLLING PRINT", "Place Finger #1");
  unsigned long start = millis();
  while (finger.getImage() != FINGERPRINT_OK) {
    if (millis() - start > 10000) {
      showOled("ENROLL TIMEOUT", "Try Again");
      snprintf(json, sizeof(json), "{\"status\":\"error\",\"msg\":\"timeout_scan_1\"}");
      return httpd_resp_send(req, json, strlen(json));
    }
    delay(50);
  }
  if (finger.image2Tz(1) != FINGERPRINT_OK) {
    snprintf(json, sizeof(json), "{\"status\":\"error\",\"msg\":\"convert_1_failed\"}");
    return httpd_resp_send(req, json, strlen(json));
  }

  showOled("REMOVE FINGER", "Lift Finger Now");
  delay(2000);
  while (finger.getImage() != FINGERPRINT_NOFINGER) delay(50);

  showOled("PLACE SAME FINGER", "Confirm Print #2");
  start = millis();
  while (finger.getImage() != FINGERPRINT_OK) {
    if (millis() - start > 10000) {
      showOled("ENROLL TIMEOUT", "Try Again");
      snprintf(json, sizeof(json), "{\"status\":\"error\",\"msg\":\"timeout_scan_2\"}");
      return httpd_resp_send(req, json, strlen(json));
    }
    delay(50);
  }
  if (finger.image2Tz(2) != FINGERPRINT_OK) {
    snprintf(json, sizeof(json), "{\"status\":\"error\",\"msg\":\"convert_2_failed\"}");
    return httpd_resp_send(req, json, strlen(json));
  }

  if (finger.createModel() == FINGERPRINT_OK && finger.storeModel(id) == FINGERPRINT_OK) {
    snprintf(json, sizeof(json), "{\"status\":\"enrolled\",\"id\":%d}", id);
    char idLine[24];
    snprintf(idLine, sizeof(idLine), "Student FP ID: %d", id);
    showOled("ENROLL SUCCESS", idLine);
  } else {
    showOled("ENROLL FAILED", "Prints Mismatched");
    snprintf(json, sizeof(json), "{\"status\":\"error\",\"msg\":\"store_failed\"}");
  }
  return httpd_resp_send(req, json, strlen(json));
}

// ======================= OLED DISPLAY HANDLER (PORT 81) =========
static esp_err_t oled_handler(httpd_req_t *req) {
  char query[128] = {0};
  char l1_raw[48] = {0}, l2_raw[48] = {0};
  char l1[48]     = {0}, l2[48]     = {0};

  if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK) {
    httpd_query_key_value(query, "l1", l1_raw, sizeof(l1_raw));
    httpd_query_key_value(query, "l2", l2_raw, sizeof(l2_raw));
    url_decode(l1, l1_raw, sizeof(l1));
    url_decode(l2, l2_raw, sizeof(l2));
  }

  showOled(l1, l2);
  httpd_resp_set_type(req, "application/json");
  return httpd_resp_send(req, "{\"status\":\"ok\"}", HTTPD_RESP_USE_STRLEN);
}

void startServers() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  httpd_uri_t stream_uri = { .uri = "/stream", .method = HTTP_GET, .handler = stream_handler, .user_ctx = NULL };
  if (httpd_start(&stream_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &stream_uri);
  }

  httpd_config_t api_config = HTTPD_DEFAULT_CONFIG();
  api_config.server_port = 81;
  api_config.ctrl_port += 1;
  httpd_uri_t scan_uri   = { .uri = "/fp/scan",   .method = HTTP_GET, .handler = fp_scan_handler,   .user_ctx = NULL };
  httpd_uri_t enroll_uri = { .uri = "/fp/enroll", .method = HTTP_GET, .handler = fp_enroll_handler, .user_ctx = NULL };
  httpd_uri_t oled_uri   = { .uri = "/oled",      .method = HTTP_GET, .handler = oled_handler,      .user_ctx = NULL };
  if (httpd_start(&api_httpd, &api_config) == ESP_OK) {
    httpd_register_uri_handler(api_httpd, &scan_uri);
    httpd_register_uri_handler(api_httpd, &enroll_uri);
    httpd_register_uri_handler(api_httpd, &oled_uri);
  }
}

void setup() {
  // Scan I2C bus and auto-initialize OLED at 0x3C or 0x3D
  Wire.begin(OLED_SDA, OLED_SCL);
  delay(100);

  byte foundAddr = 0;
  for (byte addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      foundAddr = addr;
      break;
    }
  }

  if (foundAddr != 0 && display.begin(SSD1306_SWITCHCAPVCC, foundAddr)) {
    oledReady = true;
    showOled("BOOTING SYSTEM...", "Init Camera & FP");
  }

  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size   = FRAMESIZE_VGA;
  config.jpeg_quality = 12;
  config.fb_count     = 2;
  config.grab_mode    = CAMERA_GRAB_LATEST;

  if (esp_camera_init(&config) != ESP_OK) {
    showOled("CAMERA ERROR", "Check Ribbon Cable");
    return;
  }

  fpReady = connectSensor() || autoDetectSensor();

  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
  }
  String ipStr = WiFi.localIP().toString();

  startServers();
  showOled("ATTENDANCE READY", ipStr.c_str());
}

void loop() {
  delay(1000);
}