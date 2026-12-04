#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "kd_gbdt_model.h"

int main(int argc, char **argv) {
    const char *feat_path = (argc > 1) ? argv[1] : "_verify_feats_100.bin";
    const char *score_path = (argc > 2) ? argv[2] : "_verify_scores_100.bin";

    FILE *ff = fopen(feat_path, "rb");
    FILE *fs = fopen(score_path, "rb");
    if (!ff || !fs) {
        fprintf(stderr, "Failed to open binary test files.\n");
        return 1;
    }

    float feats[100][KD_GBDT_NUM_FEATURES];
    float py_scores[100];
    if (fread(feats, sizeof(float), 100 * KD_GBDT_NUM_FEATURES, ff) != 100 * KD_GBDT_NUM_FEATURES) return 2;
    if (fread(py_scores, sizeof(float), 100, fs) != 100) return 3;
    fclose(ff);
    fclose(fs);

    float max_diff = 0.0f;
    int dec_match = 0;
    for (int i = 0; i < 100; ++i) {
        float c_sc = kd_gbdt_predict(feats[i]);
        int c_dec = kd_gbdt_decide(feats[i]);
        int py_dec = (py_scores[i] >= KD_GBDT_THETA_A) ? 1 : 0;
        float diff = fabsf(c_sc - py_scores[i]);
        if (diff > max_diff) max_diff = diff;
        if (c_dec == py_dec) dec_match++;
    }

    printf("C99 Verification on 100 test vectors: max_abs_diff=%.3e, decision_match=%d/100\n",
           max_diff, dec_match);
    return (max_diff < 1e-5f && dec_match == 100) ? 0 : 4;
}
