#ifndef KD_GBDT_MODEL_H
#define KD_GBDT_MODEL_H

#include <stdint.h>

#define KD_GBDT_NUM_FEATURES 896
#define KD_GBDT_NUM_TREES    100
#define KD_GBDT_TOTAL_NODES  1008
#define KD_GBDT_THETA_A      0.21923897f   /* 10-s main paper model, Budget FPR <= 35% (fold 1, seed 42) */

/* Returns clipped gate score in [0.0f, 1.0f] */
float kd_gbdt_predict(const float x[896]);

/* Returns 1 (WAKE) if score >= THETA_A, else 0 (SLEEP) */
int kd_gbdt_decide(const float x[896]);

#endif /* KD_GBDT_MODEL_H */
