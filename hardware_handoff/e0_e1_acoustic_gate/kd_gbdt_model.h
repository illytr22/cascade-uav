#ifndef KD_GBDT_MODEL_H
#define KD_GBDT_MODEL_H

#include <stdint.h>

#define KD_GBDT_NUM_FEATURES 896
#define KD_GBDT_NUM_TREES    100
#define KD_GBDT_TOTAL_NODES  1008
#define KD_GBDT_THETA_A      0.21923897f   /* Budget FPR <= 35% (fold 1, seed 42) */

/* Returns clipped gate score in [0.0f, 1.0f] */
float kd_gbdt_predict(const float x[KD_GBDT_NUM_FEATURES]);

/* Returns 1 (WAKE RF/CAM) if score >= KD_GBDT_THETA_A, else 0 (SLEEP) */
int kd_gbdt_decide(const float x[KD_GBDT_NUM_FEATURES]);

#endif /* KD_GBDT_MODEL_H */
