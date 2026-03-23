#include "ctf.h"

#define Env CTF
#include "../env_binding.h"

static int my_init(Env* env, PyObject* args, PyObject* kwargs) {
    env->field_w          = unpack(kwargs, "field_w");
    env->field_h          = unpack(kwargs, "field_h");
    env->max_speed        = unpack(kwargs, "max_speed");
    env->dt               = unpack(kwargs, "dt");
    env->sim_speedup      = (int)unpack(kwargs, "sim_speedup");
    env->catch_radius     = unpack(kwargs, "catch_radius");
    env->home_radius      = unpack(kwargs, "home_radius");
    env->flag_keepout     = unpack(kwargs, "flag_keepout");
    env->tagging_cooldown = unpack(kwargs, "tagging_cooldown");
    env->max_score        = (int)unpack(kwargs, "max_score");
    env->max_time         = unpack(kwargs, "max_time");
    init_ctf(env);
    return 0;
}

static int my_log(PyObject* dict, Log* log) {
    assign_to_dict(dict, "score", (log->blue_score + log->red_score) / 2.0f);
    assign_to_dict(dict, "perf", (log->blue_score + log->red_score) / 2.0f);
    assign_to_dict(dict, "blue_score", log->blue_score);
    assign_to_dict(dict, "red_score", log->red_score);
    assign_to_dict(dict, "episode_return", log->episode_return);
    assign_to_dict(dict, "episode_length", log->episode_length);
    return 0;
}