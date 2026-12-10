#include <esp_now.h>
#include <WiFi.h>
#include <esp_wifi.h> 
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <OneWire.h>
#include <DallasTemperature.h>

// ================= PINS & SETTINGS =================
#define OLED_SDA 21
#define OLED_SCL 22
#define SOIL_PIN 34
#define ONE_WIRE_BUS 5

// ⚠️ HOTSPOT NAME
#define HOTSPOT_SSID "Sakuu" 

uint8_t gatewayAddress[] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF}; 

Adafruit_SSD1306 display(128, 64, &Wire, -1);
OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature sensors(&oneWire);

typedef struct struct_message {
  float temp;
  int soil;
} struct_message;

struct_message myData;
bool currentlySending = false;

int currentChannel = 1; 
unsigned long lastScanTime = 0; // Timer for the background scan

void OnDataSent(const uint8_t *mac_addr, esp_now_send_status_t status) {
  currentlySending = false;
}

void setup() {
  Serial.begin(115200);
  delay(1000); 

  Wire.begin(OLED_SDA, OLED_SCL);
  display.begin(SSD1306_SWITCHCAPVCC, 0x3C);
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 0);
  display.println("Node Booting...");
  display.println("Scanning Hotspot...");
  display.display();

  sensors.begin();
  sensors.setResolution(9); 
  sensors.setWaitForConversion(false);
  pinMode(SOIL_PIN, INPUT);

  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  
  // --- INITIAL SCAN ON BOOT ---
  int n = WiFi.scanNetworks();
  for (int i = 0; i < n; ++i) {
    if (WiFi.SSID(i) == HOTSPOT_SSID) {
      currentChannel = WiFi.channel(i);
      Serial.print("Boot Channel: ");
      Serial.println(currentChannel);
      break;
    }
  }
  
  esp_wifi_set_channel(currentChannel, WIFI_SECOND_CHAN_NONE);

  // --- INIT ESP-NOW ---
  if (esp_now_init() != ESP_OK) {
    Serial.println("Error initializing ESP-NOW");
    return;
  }
  esp_now_register_send_cb(OnDataSent);

  esp_now_peer_info_t peerInfo;
  memset(&peerInfo, 0, sizeof(peerInfo)); 
  memcpy(peerInfo.peer_addr, gatewayAddress, 6);
  peerInfo.channel = currentChannel;  
  peerInfo.encrypt = false;
  esp_now_add_peer(&peerInfo);
  
  display.clearDisplay();
  display.setCursor(0,0);
  display.print("Locked to Ch: ");
  display.println(currentChannel);
  display.display();
  delay(1500);
}

void loop() {
  // =========================================================
  // 🚀 AUTO-HEAL: Check if the hotspot changed channels (Every 60s)
  // =========================================================
  if (millis() - lastScanTime > 60000) {
    lastScanTime = millis();
    int n = WiFi.scanNetworks();
    for (int i = 0; i < n; ++i) {
      if (WiFi.SSID(i) == HOTSPOT_SSID) {
        int newChan = WiFi.channel(i);
        if (newChan != currentChannel) {
          Serial.print("⚠️ Channel changed! Switching to Ch: ");
          Serial.println(newChan);
          currentChannel = newChan;
          
          // Update the radio
          esp_wifi_set_channel(currentChannel, WIFI_SECOND_CHAN_NONE);
          
          // Update ESP-NOW Peer with the new channel
          esp_now_del_peer(gatewayAddress);
          esp_now_peer_info_t peerInfo;
          memset(&peerInfo, 0, sizeof(peerInfo)); 
          memcpy(peerInfo.peer_addr, gatewayAddress, 6);
          peerInfo.channel = currentChannel;  
          peerInfo.encrypt = false;
          esp_now_add_peer(&peerInfo);
        }
        break;
      }
    }
    // Ensure we stay on the current channel after scanning
    esp_wifi_set_channel(currentChannel, WIFI_SECOND_CHAN_NONE);
  }
  // =========================================================

  // 1. Read Soil
  int rawSoil = analogRead(SOIL_PIN);
  int soilPct = constrain(map(rawSoil, 4095, 1500, 0, 100), 0, 100);
  
  // 2. Read Temp with Fault Tolerance
  static float lastValidTemp = 0.0; 
  float tempC = DEVICE_DISCONNECTED_C;
  int retries = 3;

  while (tempC == DEVICE_DISCONNECTED_C && retries > 0) {
    sensors.requestTemperatures();
    delay(100); 
    tempC = sensors.getTempCByIndex(0);
    retries--;
  }

  if (tempC == DEVICE_DISCONNECTED_C) tempC = lastValidTemp; 
  else lastValidTemp = tempC; 

  myData.temp = tempC;
  myData.soil = soilPct;

  // 3. Update OLED
  display.clearDisplay();
  display.setTextSize(1);              
  display.setCursor(0, 0);
  display.println("--- NODE (SENSORS) ---");
  display.drawLine(0, 10, 128, 10, SSD1306_WHITE);
  
  display.setTextSize(2);
  display.setCursor(0, 18);
  display.print(tempC, 1); 
  display.print(" C");
  
  display.setCursor(0, 38);
  display.print(soilPct);
  display.print(" %");
  
  display.setTextSize(1);
  display.setCursor(0, 56);
  display.print("Sending...");
  display.display();

  // 4. Send Data
  currentlySending = true;
  esp_now_send(gatewayAddress, (uint8_t *) &myData, sizeof(myData));

  unsigned long waitStart = millis();
  while(currentlySending && (millis() - waitStart < 500)) { delay(10); }

  display.fillRect(0, 56, 128, 8, SSD1306_BLACK); 
  display.setCursor(0, 56);
  display.print("Status: Sent OK");
  display.display();

  delay(15000); 
}
