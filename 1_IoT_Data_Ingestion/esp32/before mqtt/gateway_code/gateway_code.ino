#include <esp_now.h>
#include <WiFi.h>
#include <esp_wifi.h>
#include <SPI.h>
#include <SD.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <WiFiClientSecure.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <time.h>

// ================= 1. WI-FI SETTINGS =================
const char* ssid = "Sakuu";         
const char* password = "1111...."; 

// ================= 2. AWS SETTINGS =================
const char* awsEndpoint = "a1xagv3dqgk3m4-ats.iot.eu-north-1.amazonaws.com"; 
const char* awsTopic = "farm/gateway/sensors";

// ================= 3. CERTIFICATES =================
static const char AWS_CERT_CA[] PROGMEM = R"EOF(
-----BEGIN CERTIFICATE-----

-----END CERTIFICATE-----
)EOF";

static const char AWS_CERT_CRT[] PROGMEM = R"EOF(
-----BEGIN CERTIFICATE-----

-----END CERTIFICATE-----
)EOF";

static const char AWS_CERT_PRIVATE[] PROGMEM = R"EOF(
-----BEGIN RSA PRIVATE KEY-----
-----END RSA PRIVATE KEY-----
)EOF";

// ================= HARDWARE PINS =================
#define SD_CS_PIN 5
#define OLED_SDA 21
#define OLED_SCL 22
const char* filePath = "/offline_data.txt";

Adafruit_SSD1306 display(128, 64, &Wire, -1);
WiFiClientSecure net = WiFiClientSecure();
PubSubClient mqttClient(net);

typedef struct struct_message {
  float temp;
  int soil;
} struct_message;
struct_message incomingData;
bool newDataReceived = false;
int saveCount = 0;
bool timeSynced = false;
unsigned long lastWiFiCheck = 0;
bool isTempOutOfBounds = false; // Flag for the OLED

// ================= ESP-NOW CALLBACK =================
void OnDataRecv(const uint8_t * mac, const uint8_t *incomingDataBytes, int len) {
  memcpy(&incomingData, incomingDataBytes, sizeof(incomingData));
  newDataReceived = true;
  
  Serial.println("\n>>> Node Data Received! <<<");

  time_t now;
  time(&now);
  char timeStr[30];
  strftime(timeStr, sizeof(timeStr), "%Y-%m-%dT%H:%M:%SZ", gmtime(&now));

  // 🚨 EDGE ANOMALY DETECTION LOGIC 🚨
  StaticJsonDocument<200> doc;
  doc["device_id"] = "ESP32_Gateway"; 
  doc["timestamp"] = timeStr;         
  doc["soil_moisture"] = incomingData.soil; // Soil always goes through

  if (incomingData.temp >= 25.0 && incomingData.temp <= 35.0) {
    // Temperature is good
    doc["temperature"] = incomingData.temp;
    isTempOutOfBounds = false;
  } else {
    // Temperature is out of range: Send JSON null to AWS
    doc["temperature"] = nullptr; 
    isTempOutOfBounds = true;
    Serial.println("⚠️ Temp Out of Bounds! Sending NULL to AWS.");
  }

  String jsonPayload;
  serializeJson(doc, jsonPayload);

  if (mqttClient.connected()) {
    mqttClient.publish(awsTopic, jsonPayload.c_str());
    Serial.println("Cloud ONLINE. Sent to AWS: " + jsonPayload);
  } else {
    File file = SD.open(filePath, FILE_APPEND);
    if (file) {
      file.println(jsonPayload);
      file.close();
      saveCount++;
      Serial.println("Cloud OFFLINE. Saved to SD: " + jsonPayload);
    }
  }
}

void syncSDToCloud() {
  if (!mqttClient.connected()) return;
  File file = SD.open(filePath, FILE_READ);
  if (!file) return; 

  Serial.println("\n--- Internet Restored! Syncing SD to AWS ---");
  while (file.available()) {
    String line = file.readStringUntil('\n');
    if (line.length() > 0) {
      mqttClient.publish(awsTopic, line.c_str());
      Serial.println("Uploaded old data: " + line);
      delay(100); 
    }
  }
  file.close();
  SD.remove(filePath);
  saveCount = 0;
  Serial.println("--- Sync Complete. SD Card Cleared. ---");
}

void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("\n--- Booting AWS Gateway ---");

  Wire.begin(OLED_SDA, OLED_SCL);
  display.begin(SSD1306_SWITCHCAPVCC, 0x3C);
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 0);
  display.println("Gateway Booting...");
  display.display();

  SPI.begin(18, 19, 23, 5);
  if (!SD.begin(SD_CS_PIN)) Serial.println("SD Card Mount Failed!");
  else Serial.println("SD Card OK");

  WiFi.mode(WIFI_AP_STA);
  WiFi.softAP("ESP32_Gateway", "12345678", 1); 
  
  WiFi.setAutoReconnect(true);
  WiFi.begin(ssid, password);                  

  esp_now_init();
  esp_now_register_recv_cb(OnDataRecv);

  net.setCACert(AWS_CERT_CA);
  net.setCertificate(AWS_CERT_CRT);
  net.setPrivateKey(AWS_CERT_PRIVATE);
  mqttClient.setServer(awsEndpoint, 8883);

  Serial.print("Syncing NTP Time...");
  configTime(0, 0, "pool.ntp.org", "time.nist.gov");
  time_t now = time(nullptr);
  while (now < 1704067200) { 
    delay(500);
    Serial.print(".");
    now = time(nullptr);
  }
  Serial.println("\nTime Synced!");
  timeSynced = true;

  display.clearDisplay();
  display.setCursor(0, 0);
  display.println("--- GATEWAY ---");
  display.drawLine(0, 10, 128, 10, SSD1306_WHITE);
  display.setCursor(0, 30);
  display.println("Connecting to AWS...");
  display.display();
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    if (millis() - lastWiFiCheck > 10000) { 
      lastWiFiCheck = millis();
      Serial.println("Wi-Fi Disconnected. Reconnecting...");
      WiFi.disconnect();
      delay(100);
      WiFi.begin(ssid, password);
    }
  } else {
    if (!mqttClient.connected() && timeSynced) {
      String clientId = "ESP32_Gateway"; 
      if (mqttClient.connect(clientId.c_str())) {
        Serial.println("Connected to AWS IoT Core!");
        Serial.print("--- HOTSPOT WI-FI CHANNEL: "); 
        Serial.println(WiFi.channel()); 
        syncSDToCloud(); 
      } else {
        Serial.print("AWS Failed, rc=");
        Serial.println(mqttClient.state());
      }
    }
  }
  
  mqttClient.loop();

  if (newDataReceived) {
    newDataReceived = false; 
    display.clearDisplay();
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.println("--- GATEWAY ---");
    display.drawLine(0, 10, 128, 10, SSD1306_WHITE);
    
    char tempStr[10];
    dtostrf(incomingData.temp, 4, 1, tempStr);
    
    display.setTextSize(2);
    display.setCursor(0, 18);
    display.print(tempStr);
    display.print(" C");
    
    display.setCursor(0, 38);
    display.print(incomingData.soil);
    display.print(" %");
    
    display.setTextSize(1);
    display.setCursor(0, 56);
    
    // Show AWS status and if the data was nulled
    if (mqttClient.connected()) {
      if (isTempOutOfBounds) {
        display.print("AWS: ONLINE (NULL)"); // Indicates temp was filtered
      } else {
        display.print("AWS: ONLINE");
      }
    } else {
      display.print("AWS: OFFLINE (SD)");
    }
    
    display.display();
  }
}
