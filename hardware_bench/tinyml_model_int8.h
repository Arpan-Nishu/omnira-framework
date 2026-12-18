// Auto-generated RA-Framework Objective 2 INT8 TinyML Header (seed=2026)
#ifndef RA_FRAMEWORK_TINYML_INT8_H
#define RA_FRAMEWORK_TINYML_INT8_H
#include <stdint.h>
static const int8_t RA_FRAMEWORK_W_INT8[8] = {78, -97, 114, 102, 94, -121, 127, 96};
static const int8_t RA_FRAMEWORK_B_INT8 = -22;
static const float RA_FRAMEWORK_MU[8] = {75.3937f, 38.6682f, 36.6469f, 0.3132f, 0.4318f, 0.7294f, 261.4726f, 0.6290f};
static const float RA_FRAMEWORK_SD[8] = {8.6555f, 10.5756f, 0.6512f, 0.1439f, 0.2522f, 0.2057f, 109.9659f, 0.4469f};

static inline int ra_framework_predict_flare_int8(const float x[8]) {
    int32_t acc = (int32_t)RA_FRAMEWORK_B_INT8 * 32;
    for (int i = 0; i < 8; ++i) {
        float z = (x[i] - RA_FRAMEWORK_MU[i]) / RA_FRAMEWORK_SD[i];
        int32_t xq = (int32_t)(z * 32.0f);
        if (xq > 127) xq = 127;
        if (xq < -127) xq = -127;
        acc += xq * (int32_t)RA_FRAMEWORK_W_INT8[i];
    }
    return acc >= 0 ? 1 : 0;
}
#endif
