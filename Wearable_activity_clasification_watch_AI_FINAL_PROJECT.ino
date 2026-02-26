// Wearable on-device inference (TF Lite Micro)
// - Reads MPU6050 (acc + gyro) at 50Hz
// - Collects WINDOW_SIZE samples x CHANNELS (128x9)
// - Runs TFLite Micro inference on the window
// - Shows predicted label on SSD1306 OLED and Serial
// - Prints sensor values and initialization info to Serial

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <MPU6050_light.h>
#include <TensorFlowLite_ESP32.h>

// TFLite Micro headers
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
//#include "tensorflow/lite/version.h"

#include "model.h" 

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET -1
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);

MPU6050 mpu(Wire);

// Config
#define SAMPLE_RATE_HZ 50
#define WINDOW_SIZE 128
#define CHANNELS 9

float sample_buffer[WINDOW_SIZE][CHANNELS];
int sample_index = 0;
unsigned long last_sample_time = 0;

// TFLite Micro globals
constexpr int kTensorArenaSize = 80 * 1024; 
static uint8_t tensor_arena[kTensorArenaSize];
extern const unsigned char g_model[];
extern const int model_len;

tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;

// Labels 
const char* labels[] = {"WALKING","WALKING_UPSTAIRS","WALKING_DOWNSTAIRS","SITTING","STANDING","LAYING"};
const int kNumLabels = sizeof(labels) / sizeof(labels[0]);

//prints a float with limited decimals to Serial
void printf4(float v) {
  Serial.print(v, 4);
}

// sensor read 
void read_mpu_once(float *out9) {
  mpu.update();
  out9[0] = mpu.getAccX();
  out9[1] = mpu.getAccY();
  out9[2] = mpu.getAccZ();
  out9[3] = mpu.getGyroX();
  out9[4] = mpu.getGyroY();
  out9[5] = mpu.getGyroZ();

  // duplicate acc channels to match CHANNELS==9 
  out9[6] = out9[0];
  out9[7] = out9[1];
  out9[8] = out9[2];

  // Serial debug
  Serial.print("Idx "); Serial.print(sample_index);
  Serial.print(" | Acc: ");
  printf4(out9[0]); Serial.print(","); printf4(out9[1]); Serial.print(","); printf4(out9[2]);
  Serial.print(" | Gyro: ");
  printf4(out9[3]); Serial.print(","); printf4(out9[4]); Serial.print(","); printf4(out9[5]);
  Serial.println();
}

//TFLM initialization 
bool tflite_setup() {
  // Map the model
  const tflite::Model* model = tflite::GetModel(g_model);
   if (model == nullptr) {
    Serial.println("ERROR: GetModel() returned null. Check model.h.");
    return false;
  }

  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema version mismatch!");
    return false;
  }

  static tflite::MicroErrorReporter micro_error_reporter;
  tflite::ErrorReporter* error_reporter = &micro_error_reporter;

  static tflite::AllOpsResolver resolver; // register all ops your model needs
  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;

  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    Serial.println("AllocateTensors() failed");
    return false;
  }

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);

  if (!input_tensor || !output_tensor) {
    Serial.println("ERROR: input or output tensor is null");
    return false;
  }

  // Debug shapes
  Serial.print("Input tensor dims: ");
  for (int i = 0; i < input_tensor->dims->size; i++) {
    Serial.print(input_tensor->dims->data[i]);
    if (i < input_tensor->dims->size - 1) Serial.print("x");
  }
  Serial.println();

  Serial.print("Output tensor dims: ");
  for (int i = 0; i < output_tensor->dims->size; i++) {
    Serial.print(output_tensor->dims->data[i]);
    if (i < output_tensor->dims->size - 1) Serial.print("x");
  }
  Serial.println();

  // Expect input->type == kTfLiteFloat32 
  Serial.print("Input type enum: ");
  Serial.println(input_tensor->type);

  if (input_tensor->type != kTfLiteFloat32) {
    Serial.println("WARNING: model input is not float32. You must quantize/adjust this code.");
  }

  return true;
  }

// Run inference for the filled window, return label string (or empty on fail)
String run_inference_and_get_label() {
  if (!interpreter || !input_tensor || !output_tensor) return "";

  // Pointer to input buffer as floats
  float* model_input = input_tensor->data.f;

  // Flatten:- for i in 0->WINDOW_SIZE-1, for c in 0->CHANNELS-1:- model_input[i*CHANNELS + c] = sample_buffer[i][c]
  int expected_count = 1;
  for (int d = 0; d < input_tensor->dims->size; d++) expected_count *= input_tensor->dims->data[d];
  // basic sanity check
  if (expected_count != (WINDOW_SIZE * CHANNELS)) {
    Serial.print("Model expects ");
    Serial.print(expected_count);
    Serial.print(" values but we have ");
    Serial.println(WINDOW_SIZE * CHANNELS);
    // still try to copy but can fail
  }

  int idx = 0;
  for (int i = 0; i < WINDOW_SIZE; i++) {
    for (int c = 0; c < CHANNELS; c++) {
      float v = sample_buffer[i][c];
      // v = (v - mean) / std; 
      model_input[idx++] = v;
      if (idx >= expected_count) break;
    }
    if (idx >= expected_count) break;
  }

  // Run
  TfLiteStatus invoke_status = interpreter->Invoke();
  if (invoke_status != kTfLiteOk) {
    Serial.println("Invoke failed!");
    return "";
  }

  // handle output: assume float probabilities size N
  int out_count = 1;
  for (int d = 0; d < output_tensor->dims->size; d++) out_count *= output_tensor->dims->data[d];

  // If model output is float:
  int best_index = -1;
  float best_score = -1e9;
  if (output_tensor->type == kTfLiteFloat32) {
    float* out = output_tensor->data.f;
    for (int i = 0; i < out_count; i++) {
      Serial.print("Out["); Serial.print(i); Serial.print("]="); Serial.println(out[i], 6);
      if (out[i] > best_score) {
        best_score = out[i];
        best_index = i;
      }
    }
  } else if (output_tensor->type == kTfLiteUInt8) {
    // quantized uint8 -> dequantize
    uint8_t* out = output_tensor->data.uint8;
    float scale = output_tensor->params.scale;
    int zero_point = output_tensor->params.zero_point;
    for (int i = 0; i < out_count; i++) {
      float val = (out[i] - zero_point) * scale;
      Serial.print("Out["); Serial.print(i); Serial.print("]="); Serial.println(val, 6);
      if (val > best_score) {
        best_score = val;
        best_index = i;
      }
    }
  } else {
    Serial.println("Unknown output tensor type");
    return "";
  }

  String label = "UNK";
  if (best_index >= 0 && best_index < kNumLabels) label = String(labels[best_index]);
  Serial.print("Best index: "); Serial.print(best_index); Serial.print(" score: "); Serial.println(best_score, 6);
  return label;
}

// Setup 
void setup() {
  Serial.begin(115200);
  delay(200);

  Serial.println("=== Device boot ===");
  Serial.println("Initializing Wire, OLED, MPU6050 and TF Lite...");

  Wire.begin();

  // OLED
  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println("OLED init failed");
  } else {
    display.clearDisplay();
    display.setTextSize(1);
    display.setCursor(0,0);
    display.println("HAR device (On-device TF)");
    display.display();
  }

  // MPU6050
  mpu.begin();
  Serial.println("MPU6050 initialized.");
  Serial.println("Calibrating gyro (this may take ~1s)...");
  mpu.calcGyroOffsets();
  Serial.println("Calibration done.");

  // TFLite setup
  if (!tflite_setup()) {
    Serial.println("TFLite setup failed - halting.");
    while (1) delay(1000);
  } else {
    Serial.println("TFLite interpreter ready.");
  }

  last_sample_time = millis();
  sample_index = 0;
}


void loop() {
  unsigned long now = millis();
  if (now - last_sample_time >= (1000UL / SAMPLE_RATE_HZ)) {
    last_sample_time = now;

    float s[CHANNELS];
    read_mpu_once(s);

    // copy into circular buffer window (we reset sample_index to zero after inference)
    for (int c = 0; c < CHANNELS; c++) sample_buffer[sample_index][c] = s[c];
    sample_index++;

    // when window full -> run inference
    if (sample_index >= WINDOW_SIZE) {
      Serial.println("Window filled -> running inference...");

      // Display "processing"
      display.clearDisplay();
      display.setTextSize(1);
      display.setCursor(0, 0);
      display.println("Processing...");
      display.display();

      // Run inference
      String label = run_inference_and_get_label();

      // Display result
      display.clearDisplay();
      display.setTextSize(2);
      display.setCursor(0, 10);
      if (label.length()) {
        display.println(label);
      } else {
        display.println("No result");
      }
      display.display();

      // Reset window
      sample_index = 0;
    }
  }

  // yield to background tasks
  delay(0);
}
