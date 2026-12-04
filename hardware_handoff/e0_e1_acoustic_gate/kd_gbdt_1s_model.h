#ifndef KD_GBDT_1S_MODEL_H
#define KD_GBDT_1S_MODEL_H

#include <stdint.h>

#define KD_GBDT_1S_NUM_FEATURES 896
#define KD_GBDT_1S_NUM_TREES    100
#define KD_GBDT_1S_TOTAL_NODES  1438
#define KD_GBDT_1S_THETA_A      0.340466393f   /* 1-s low-latency variant, Budget FPR <= 35% (fold 1, seed 42) */

/* Returns clipped gate score in [0.0f, 1.0f] */
float kd_gbdt_1s_predict(const float x[896]);

/* Returns 1 (WAKE) if score >= THETA_A, else 0 (SLEEP) */
int kd_gbdt_1s_decide(const float x[896]);

#endif /* KD_GBDT_1S_MODEL_H */
