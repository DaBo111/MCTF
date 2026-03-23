#include <time.h>
#include <stdlib.h>
#include "ctf.h"

void demo() {
    CTF env = {
        .field_w          = 160.0f,   /* fix [1]: spec field size */
        .field_h          = 80.0f,
        .max_speed        = 2.0f,
        .dt               = 0.1f,
        .sim_speedup      = 8,
        .catch_radius     = 10.0f,
        .flag_keepout     = 3.0f,
        .tagging_cooldown = 10.0f,
        .max_score        = 3,
        .max_time         = 600.0f,   /* fix [2]: 10 minutes per spec */
    };

    /* Allocate PufferLib interface buffers */
    env.observations = (float*)calloc(NUM_AGENTS * OBS_SIZE, sizeof(float));
    env.actions      = (int*)calloc(NUM_AGENTS, sizeof(int));
    env.rewards      = (float*)calloc(NUM_AGENTS, sizeof(float));
    env.terminals    = (unsigned char*)calloc(NUM_AGENTS, sizeof(unsigned char));

    init_ctf(&env);
    c_reset(&env);

    env.client = make_client(&env);

    while (!WindowShouldClose()) {
        /* fix [4] + [5]: all agents get random actions; c_render's keyboard
         * handler overrides agents 3 and 4 (red) when human override is on. */
        for (int i = 0; i < NUM_AGENTS; i++) {   /* fix [5]: start at 0 */
            env.actions[i] = rand() % NUM_ACTIONS;
        }

        c_step(&env);
        c_render(&env);
    }

    c_close(&env);
    free(env.observations);
    free(env.actions);
    free(env.rewards);
    free(env.terminals);
}

void test_performance(int timeout) {
    CTF env = {
        .field_w          = 160.0f,   /* fix [1] */
        .field_h          = 80.0f,
        .max_speed        = 2.0f,
        .dt               = 0.1f,
        .sim_speedup      = 8,
        .catch_radius     = 10.0f,
        .flag_keepout     = 3.0f,
        .tagging_cooldown = 10.0f,
        .max_score        = 1,
        .max_time         = 600.0f,   /* fix [2] */
    };

    env.observations = (float*)calloc(NUM_AGENTS * OBS_SIZE, sizeof(float));
    env.actions      = (int*)calloc(NUM_AGENTS, sizeof(int));
    env.rewards      = (float*)calloc(NUM_AGENTS, sizeof(float));
    env.terminals    = (unsigned char*)calloc(NUM_AGENTS, sizeof(unsigned char));

    init_ctf(&env);
    c_reset(&env);

    int start = time(NULL);
    int num_steps = 0;
    while (time(NULL) - start < timeout) {
        for (int i = 0; i < NUM_AGENTS; i++) {
            env.actions[i] = rand() % NUM_ACTIONS;
        }
        c_step(&env);
        num_steps++;
    }

    int end = time(NULL);
    float sps = (float)num_steps / (float)(end - start);
    printf("CTF Environment SPS: %f\n", sps);

    free(env.observations);
    free(env.actions);
    free(env.rewards);
    free(env.terminals);
}

int main() {
    // demo();
    test_performance(10);
}