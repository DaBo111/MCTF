/*
 * Minimal Capture-The-Flag environment for PufferLib
 * Reimplements core PyQuaticus 3v3 CTF mechanics in C.
 *
 * Fixes applied vs original:
 *   [1] 3v3 (6 agents) instead of 2v2
 *   [2] Two corner home bases per team instead of one central point
 *   [3] home_radius = 5 m (10 m diameter per spec) for untag/capture;
 *       catch_radius = 10 m retained for flag grabs and tagging
 *   [4] Flag capture requires reaching own corner home base, not crossing scrimmage
 *   [5] Flag start at 3/4 depth into each team's half (field_w*0.125 / field_w*0.875)
 *   [6] OOB → instant teleport to closest home base (auto-tag + flag drop)
 *   [7] Tagged drive-back targets closest own home base, not a single center point
 */

#ifndef CTF_H
#define CTF_H

#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include "raylib.h"

/* ─── constants ─────────────────────────────────────────────────── */

#define NUM_AGENTS  6   /* fix [1]: 3v3 */
#define TEAM_SIZE   3
#define NUM_TEAMS   2

#define TEAM_BLUE   0
#define TEAM_RED    1

#define NUM_ACTIONS 17   /* 8 headings x 2 speeds + 1 no-op */

/* Local per-agent obs layout (non-lidar, 3v3):
 *   opponent_home_bearing, opponent_home_dist         (2)  [closest opp corner base]
 *   own_home_bearing, own_home_dist                   (2)  [closest own corner base]
 *   wall_0..3 bearing, wall_0..3 dist                 (8)
 *   scrimmage_bearing, scrimmage_dist                 (2)
 *   speed                                             (1)
 *   has_flag                                          (1)
 *   on_side                                           (1)
 *   tagging_cooldown                                  (1)
 *   is_tagged                                         (1)
 *   team_score                                        (1)
 *   opponent_score                                    (1)
 *   --- per other agent (2 teammates + 3 opponents) x 8 = 40 ---
 *   bearing, distance, relative_heading, speed,
 *   has_flag, on_side, tagging_cooldown, is_tagged
 *
 *   Local total = 21 + 5*8 = 61
 *
 * Global state appended after local obs (identical for every agent in the env):
 *   per agent 0-5: pos_x, pos_y, heading, speed,
 *                  has_flag, on_own_side, tagging_cooldown, is_tagged  (8 each -> 48)
 *   per team 0-1:  flag_pos_x, flag_pos_y, flag_taken                 (3 each ->  6)
 *   team scores:   blue_score, red_score                               (          2)
 *
 *   Global total = 48 + 6 + 2 = 56
 *
 *   OBS_SIZE = LOCAL_OBS_SIZE + GLOBAL_STATE_SIZE = 61 + 56 = 117
 */
#define LOCAL_OBS_SIZE    61
#define GLOBAL_STATE_SIZE 56
#define OBS_SIZE          117   /* LOCAL_OBS_SIZE + GLOBAL_STATE_SIZE */   /* per-agent local observation */


#define PI_F  3.14159265358979323846f

/* ─── action map (speed_frac, relative_heading_deg) ─────────────── */

static const float ACTION_MAP[NUM_ACTIONS][2] = {
    {1.0f,  180.0f}, {1.0f,  135.0f}, {1.0f,   90.0f}, {1.0f,   45.0f},
    {1.0f,    0.0f}, {1.0f,  -45.0f}, {1.0f,  -90.0f}, {1.0f, -135.0f},
    {0.5f,  180.0f}, {0.5f,  135.0f}, {0.5f,   90.0f}, {0.5f,   45.0f},
    {0.5f,    0.0f}, {0.5f,  -45.0f}, {0.5f,  -90.0f}, {0.5f, -135.0f},
    {0.0f,    0.0f}
};

/* ─── utility ───────────────────────────────────────────────────── */

static inline float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline float angle180(float deg) {
    while (deg > 180.0f) deg -= 360.0f;
    while (deg <= -180.0f) deg += 360.0f;
    return deg;
}

static inline float deg2rad(float d) { return d * (PI_F / 180.0f); }
static inline float rad2deg(float r) { return r * (180.0f / PI_F); }

/* Random float in [0, 1) using stdlib rand() */
static inline float randf(void) {
    return (float)rand() / ((float)RAND_MAX + 1.0f);
}

/* Return (magnitude, bearing in [-180,180]).
 * bearing uses nautical convention: 0=N, 90=E */
static inline void mag_bearing(float ax, float ay, float bx, float by,
                                float *out_dist, float *out_bearing)
{
    float dx = bx - ax;
    float dy = by - ay;
    float dist = sqrtf(dx * dx + dy * dy);
    float bearing = rad2deg(atan2f(dx, dy));
    *out_dist = dist;
    *out_bearing = angle180(bearing);
}

/* Bearing relative to agent's heading */
static inline void mag_bearing_rel(float ax, float ay, float heading,
                                    float bx, float by,
                                    float *out_dist, float *out_bearing)
{
    float dist, abs_bearing;
    mag_bearing(ax, ay, bx, by, &dist, &abs_bearing);
    *out_dist = dist;
    *out_bearing = angle180(abs_bearing - heading);
}

/* Closest point on segment (Ax,Ay)-(Bx,By) to point P */
static inline void closest_point_on_seg(float Ax, float Ay, float Bx, float By,
                                         float Px, float Py,
                                         float *cx, float *cy)
{
    float abx = Bx - Ax, aby = By - Ay;
    float apx = Px - Ax, apy = Py - Ay;
    float len2 = abx * abx + aby * aby;
    if (len2 < 1e-12f) { *cx = Ax; *cy = Ay; return; }
    float t = (apx * abx + apy * aby) / len2;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    *cx = Ax + t * abx;
    *cy = Ay + t * aby;
}

/* ─── PID controller ────────────────────────────────────────────── */

typedef struct {
    float kp, kd, ki;
    float integral;
    float integral_limit;
    float output_limit;
    float prev_error;
    int   has_prev;
    float dt;
} PID;

static inline void pid_init(PID *p, float dt, float kp, float kd, float ki,
                             float integral_limit, float output_limit)
{
    p->kp = kp;  p->kd = kd;  p->ki = ki;
    p->integral = 0.0f;
    p->integral_limit = integral_limit;
    p->output_limit = output_limit;
    p->prev_error = 0.0f;
    p->has_prev = 0;
    p->dt = dt;
}

static inline float pid_update(PID *p, float error) {
    float deriv = 0.0f;
    if (p->has_prev) {
        deriv = (error - p->prev_error) / p->dt;
    }
    p->integral += p->ki * error * p->dt;
    p->integral = clampf(p->integral, -p->integral_limit, p->integral_limit);
    float out = p->kp * error + p->kd * deriv + p->integral;
    out = clampf(out, -p->output_limit, p->output_limit);
    p->prev_error = error;
    p->has_prev = 1;
    return out;
}

static inline void pid_reset(PID *p) {
    p->integral = 0.0f;
    p->prev_error = 0.0f;
    p->has_prev = 0;
}

/* ─── Agent state ───────────────────────────────────────────────── */

typedef struct {
    float pos[2];
    float prev_pos[2];
    float speed;
    float heading;      /* degrees, nautical: 0=N, 90=E */
    int   team;
    int   has_flag;
    int   on_own_side;
    float tagging_cooldown;
    int   is_tagged;
    int   oob;
    float thrust;
    float rudder;
    PID   speed_pid;
    PID   heading_pid;
} Agent;

/* ─── Log ───────────────────────────────────────────────────────── */

typedef struct Log Log;
struct Log {
    float episode_return;
    float episode_length;
    float blue_score;
    float red_score;
    float n;
};

/* ─── Environment ───────────────────────────────────────────────── */

typedef struct Client Client;

typedef struct {
    /* PufferLib interface */
    float         *observations;
    int           *actions;
    float         *rewards;
    unsigned char *terminals;

    Log log;
    Client *client;

    /* Config */
    float field_w, field_h;
    float max_speed;
    float dt;
    int   sim_speedup;
    float catch_radius;     /* 10 m: flag grab + tagging distance        */
    float home_radius;      /* 5 m:  untag / capture proximity (fix [3]) */
    float flag_keepout;
    float tagging_cooldown;
    int   max_score;
    float max_time;

    /* Heron dynamics */
    float thrust_map_x[3];
    float thrust_map_y[3];
    float max_thrust;
    float max_rudder;
    float turn_rate;
    float turn_loss;
    float max_dec;

    /* Geometry */
    /* fix [2]: two corner bases per team: [team][base_idx][x,y]
     *   Blue: (0, 0) and (0, field_h)
     *   Red : (field_w, 0) and (field_w, field_h)              */
    float home_bases[2][2][2];

    /* fix [5]: flag start at 3/4 depth into each team's half   */
    float flag_start[2][2];

    float flag_pos[2][2];   /* current flag positions (may differ when carried) */
    int   flag_taken[2];

    float scrimmage_x;
    float walls[4][4];      /* [wall_id][x1,y1,x2,y2] */
    float env_diag;

    /* Game state */
    Agent agents[NUM_AGENTS];
    int   score[2];
    int   grabs[2];
    int   prev_score[2];
    int   prev_grabs[2];
    int   prev_oob[NUM_AGENTS];
    float current_time;
    int   done;

    float agent_returns[NUM_AGENTS];

    /* Keyboard control */
    int   human_action_1;
    int   human_action_2;
    int   human_override_enabled;

    /* Team symmetry: toggled each episode so agent slots 0-2 alternate
     * between TEAM_BLUE and TEAM_RED across episodes.                   */
    int   team_swap;
} CTF;

/* ─── Home-base helpers (fix [2], [3], [6], [7]) ───────────────── */

/* Return coordinates of the closest home base for the given team. */
static inline void closest_home_base(CTF *env, int team, float px, float py,
                                      float *out_hx, float *out_hy)
{
    float best = 1e30f;
    *out_hx = env->home_bases[team][0][0];
    *out_hy = env->home_bases[team][0][1];
    for (int b = 0; b < 2; b++) {
        float dx = px - env->home_bases[team][b][0];
        float dy = py - env->home_bases[team][b][1];
        float d2 = dx*dx + dy*dy;
        if (d2 < best) {
            best = d2;
            *out_hx = env->home_bases[team][b][0];
            *out_hy = env->home_bases[team][b][1];
        }
    }
}

/* True when (px,py) is within home_radius of any home base for team. */
static inline int at_any_home(CTF *env, int team, float px, float py) {
    for (int b = 0; b < 2; b++) {
        float dx = px - env->home_bases[team][b][0];
        float dy = py - env->home_bases[team][b][1];
        if (sqrtf(dx*dx + dy*dy) <= env->home_radius + 0.05f)
            return 1;
    }
    return 0;
}

/* Return the point on the edge of home base `base_idx` for `team`,
 * offset inward from the corner by home_radius along the diagonal
 * toward the field centre.  This is the spawn/teleport target so
 * agents land just inside the home zone rather than on the corner. */
static inline void home_base_edge(CTF *env, int team, int base_idx,
                                   float *out_x, float *out_y)
{
    float cx = env->home_bases[team][base_idx][0];
    float cy = env->home_bases[team][base_idx][1];
    float dx = env->field_w * 0.5f - cx;
    float dy = env->field_h * 0.5f - cy;
    float len = sqrtf(dx*dx + dy*dy);
    *out_x = cx + (dx / len) * env->home_radius * 0.9f;
    *out_y = cy + (dy / len) * env->home_radius * 0.9f;
}

/* Find the closest home base for `team` and return its edge point. */
static inline void closest_home_edge(CTF *env, int team, float px, float py,
                                      float *out_x, float *out_y)
{
    float best = 1e30f;
    int best_b = 0;
    for (int b = 0; b < 2; b++) {
        float dx = px - env->home_bases[team][b][0];
        float dy = py - env->home_bases[team][b][1];
        float d2 = dx*dx + dy*dy;
        if (d2 < best) { best = d2; best_b = b; }
    }
    home_base_edge(env, team, best_b, out_x, out_y);
}

/* ─── Heron-like dynamics ───────────────────────────────────────── */

static inline float thrust_to_speed(CTF *env, float thrust) {
    float *xs = env->thrust_map_x;
    float *ys = env->thrust_map_y;
    if (thrust <= xs[0]) return ys[0];
    for (int i = 1; i < 3; i++) {
        if (thrust <= xs[i]) {
            float t = (thrust - xs[i-1]) / (xs[i] - xs[i-1]);
            return ys[i-1] + t * (ys[i] - ys[i-1]);
        }
    }
    return ys[2];
}

static void move_agent(CTF *env, Agent *a, float desired_speed, float heading_error) {
    float speed_err = desired_speed - a->speed;
    float delta_thrust = pid_update(&a->speed_pid, speed_err);
    float new_thrust = a->thrust + delta_thrust;
    if (new_thrust < 0.01f) new_thrust = 0.0f;
    new_thrust = clampf(new_thrust, -env->max_thrust, env->max_thrust);
    a->thrust = new_thrust;

    float new_rudder = 0.0f;
    if (new_thrust > 0.0f) {
        new_rudder = pid_update(&a->heading_pid, heading_error);
        new_rudder = clampf(new_rudder, -100.0f, 100.0f);
    }
    a->rudder = new_rudder;

    float next_speed = thrust_to_speed(env, new_thrust);
    next_speed *= 1.0f - (fabsf(new_rudder) / 100.0f) * env->turn_loss;
    if (env->max_dec > 0.0f && (a->speed - next_speed) / env->dt > env->max_dec)
        next_speed = a->speed - env->max_dec * env->dt;

    float delta_deg = new_rudder * (env->turn_rate / 100.0f) * env->dt;
    delta_deg *= 1.0f + (fabsf(new_thrust) - 50.0f) / 50.0f;
    if (new_thrust < 0.0f) delta_deg = -delta_deg;
    float new_heading = angle180(a->heading + delta_deg);

    float avg_speed = (next_speed + a->speed) / 2.0f;
    float hdg_rad = deg2rad(a->heading);
    float new_hdg_rad = deg2rad(new_heading);
    float s = sinf(new_hdg_rad) + sinf(hdg_rad);
    float c = cosf(new_hdg_rad) + cosf(hdg_rad);
    float avg_hdg = atan2f(s, c);
    float new_x = a->pos[0] + sinf(avg_hdg) * avg_speed * env->dt;
    float new_y = a->pos[1] + cosf(avg_hdg) * avg_speed * env->dt;

    a->prev_pos[0] = a->pos[0];
    a->prev_pos[1] = a->pos[1];
    a->pos[0] = new_x;
    a->pos[1] = new_y;
    a->speed = clampf(next_speed, 0.0f, env->max_speed);
    a->heading = new_heading;
}

/* ─── On-side check ─────────────────────────────────────────────── */

static inline int check_on_side(CTF *env, Agent *a) {
    if (a->team == TEAM_BLUE)
        return a->pos[0] <= env->scrimmage_x;
    else
        return a->pos[0] >= env->scrimmage_x;
}

/* ─── Initialization ────────────────────────────────────────────── */

static void init_agent(CTF *env, Agent *a, int idx) {
    a->team = (idx < TEAM_SIZE) ? TEAM_BLUE : TEAM_RED;
    a->speed = 0.0f;
    a->has_flag = 0;
    a->is_tagged = 0;
    a->oob = 0;
    a->tagging_cooldown = env->tagging_cooldown;
    a->thrust = 0.0f;
    a->rudder = 0.0f;

    pid_init(&a->speed_pid,   env->dt, 1.0f, 0.0f, 0.0f, 0.07f, env->max_thrust);
    pid_init(&a->heading_pid, env->dt, 0.9f, 0.6f, 0.0f, 0.3f,  env->max_rudder);
}

static void init_ctf(CTF *env) {
    env->scrimmage_x = env->field_w / 2.0f;

    /* fix [2]: corner home bases
     *   Blue: SW corner (0,0) and NW corner (0,field_h)
     *   Red : SE corner (field_w,0) and NE corner (field_w,field_h) */
    env->home_bases[TEAM_BLUE][0][0] = 0.0f;
    env->home_bases[TEAM_BLUE][0][1] = 0.0f;
    env->home_bases[TEAM_BLUE][1][0] = 0.0f;
    env->home_bases[TEAM_BLUE][1][1] = env->field_h;
    env->home_bases[TEAM_RED][0][0]  = env->field_w;
    env->home_bases[TEAM_RED][0][1]  = 0.0f;
    env->home_bases[TEAM_RED][1][0]  = env->field_w;
    env->home_bases[TEAM_RED][1][1]  = env->field_h;

    /* fix [5]: flag at 3/4 depth from scrimmage into each team's half,
     *          vertically centered.
     *   Blue half: x in [0, field_w/2].  3/4 depth from scrimmage → x = field_w/8
     *   Red  half: x in [field_w/2, field_w]. 3/4 depth → x = 7*field_w/8       */
    env->flag_start[TEAM_BLUE][0] = env->field_w * 0.125f;
    env->flag_start[TEAM_BLUE][1] = env->field_h * 0.5f;
    env->flag_start[TEAM_RED][0]  = env->field_w * 0.875f;
    env->flag_start[TEAM_RED][1]  = env->field_h * 0.5f;

    /* fix [3]: separate home radius (5 m radius = 10 m diameter per spec) */
    env->home_radius = 5.0f;

    /* Walls (as segments) */
    env->walls[0][0] = 0;            env->walls[0][1] = 0;
    env->walls[0][2] = env->field_w; env->walls[0][3] = 0;
    env->walls[1][0] = env->field_w; env->walls[1][1] = 0;
    env->walls[1][2] = env->field_w; env->walls[1][3] = env->field_h;
    env->walls[2][0] = env->field_w; env->walls[2][1] = env->field_h;
    env->walls[2][2] = 0;            env->walls[2][3] = env->field_h;
    env->walls[3][0] = 0;            env->walls[3][1] = env->field_h;
    env->walls[3][2] = 0;            env->walls[3][3] = 0;

    env->env_diag = sqrtf(env->field_w * env->field_w + env->field_h * env->field_h);

    /* Heron defaults */
    env->thrust_map_x[0] = 0.0f;   env->thrust_map_x[1] = 40.0f;  env->thrust_map_x[2] = 100.0f;
    env->thrust_map_y[0] = 0.0f;   env->thrust_map_y[1] = 1.0f;   env->thrust_map_y[2] = 2.0f;
    env->max_thrust = 100.0f;
    env->max_rudder = 100.0f;
    env->turn_rate  = 60.0f;
    env->turn_loss  = 0.85f;
    env->max_dec    = 0.5f;

    for (int i = 0; i < NUM_AGENTS; i++)
        init_agent(env, &env->agents[i], i);

    env->client = NULL;
    env->human_override_enabled = 0;
    env->team_swap = 0;
}

/* ─── Global state builder (MAPPO centralized critic input) ─────── */

/* Fills the GLOBAL_STATE_SIZE slice that follows the local obs for every
 * agent.  The vector is team-agnostic (always agent-index order 0-5) so
 * the critic sees the full env state without any perspective transform.
 * Called at the end of compute_obs after all local obs are finalized.   */
static void compute_global_state(CTF *env) {
    float gs[GLOBAL_STATE_SIZE];
    int idx = 0;

    /* 8 floats per agent, ordered 0-5 (slot order, not team order) */
    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        gs[idx++] = a->pos[0] / env->field_w;
        gs[idx++] = a->pos[1] / env->field_h;
        gs[idx++] = a->heading / 180.0f;
        gs[idx++] = a->speed / env->max_speed;
        gs[idx++] = a->has_flag     ? 1.0f : -1.0f;
        gs[idx++] = a->on_own_side  ? 1.0f : -1.0f;
        gs[idx++] = a->tagging_cooldown / env->tagging_cooldown;
        gs[idx++] = a->is_tagged    ? 1.0f : -1.0f;
    }
    /* 3 floats per team: flag pos (normalized) + flag_taken.
     * Always written in absolute team-index order (BLUE first, RED second)
     * so the encoding is consistent with the agent position data above,
     * which the critic uses to infer team identity via the team_swap.    */
    for (int t = 0; t < 2; t++) {
        gs[idx++] = env->flag_pos[t][0] / env->field_w;
        gs[idx++] = env->flag_pos[t][1] / env->field_h;
        gs[idx++] = env->flag_taken[t]  ? 1.0f : -1.0f;
    }
    /* Scores in same absolute team-index order */
    gs[idx++] = (float)env->score[TEAM_BLUE] / (float)env->max_score;
    gs[idx++] = (float)env->score[TEAM_RED]  / (float)env->max_score;
    /* idx == GLOBAL_STATE_SIZE (56) here */

    /* Broadcast the same vector into every agent's obs slot */
    for (int i = 0; i < NUM_AGENTS; i++) {
        float *dest = env->observations + i * OBS_SIZE + LOCAL_OBS_SIZE;
        memcpy(dest, gs, GLOBAL_STATE_SIZE * sizeof(float));
    }
}

/* ─── Observation builder ───────────────────────────────────────── */

static void compute_obs(CTF *env) {
    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        float *obs = env->observations + i * OBS_SIZE;
        int own_team  = a->team;
        int opp_team  = 1 - own_team;

        float px = a->pos[0], py = a->pos[1];
        float hdg = a->heading;

        int idx = 0;
        float dist, bear;

        /* Opponent home: closest opponent corner base (fix [2]) */
        {
            float hx, hy;
            closest_home_base(env, opp_team, px, py, &hx, &hy);
            mag_bearing_rel(px, py, hdg, hx, hy, &dist, &bear);
            obs[idx++] = bear / 180.0f;
            obs[idx++] = dist / env->env_diag;
        }

        /* Own home: closest own corner base (fix [2]) */
        {
            float hx, hy;
            closest_home_base(env, own_team, px, py, &hx, &hy);
            mag_bearing_rel(px, py, hdg, hx, hy, &dist, &bear);
            obs[idx++] = bear / 180.0f;
            obs[idx++] = dist / env->env_diag;
        }

        /* 4 walls – swap left/right for red for mirror symmetry */
        static const int RED_WALL_MAP[4] = {0, 3, 2, 1};
        for (int w = 0; w < 4; w++) {
            int wall_idx = (own_team == TEAM_RED) ? RED_WALL_MAP[w] : w;
            float cx, cy;
            closest_point_on_seg(env->walls[wall_idx][0], env->walls[wall_idx][1],
                                  env->walls[wall_idx][2], env->walls[wall_idx][3],
                                  px, py, &cx, &cy);
            mag_bearing_rel(px, py, hdg, cx, cy, &dist, &bear);
            obs[idx++] = bear / 180.0f;
            obs[idx++] = dist / env->env_diag;
        }

        /* Scrimmage line */
        {
            float cx, cy;
            closest_point_on_seg(env->scrimmage_x, 0, env->scrimmage_x, env->field_h,
                                  px, py, &cx, &cy);
            mag_bearing_rel(px, py, hdg, cx, cy, &dist, &bear);
            obs[idx++] = bear / 180.0f;
            obs[idx++] = dist / env->env_diag;
        }

        obs[idx++] = a->speed / env->max_speed;
        obs[idx++] = a->has_flag ? 1.0f : -1.0f;
        obs[idx++] = a->on_own_side ? 1.0f : -1.0f;
        obs[idx++] = a->tagging_cooldown / env->tagging_cooldown;
        obs[idx++] = a->is_tagged ? 1.0f : -1.0f;
        obs[idx++] = (float)env->score[own_team] / (float)env->max_score;
        obs[idx++] = (float)env->score[opp_team] / (float)env->max_score;
        /* idx == 21 here */

        /* Other agents: 2 teammates then 3 opponents (fix [1]: was 1+2) */
        int other_order[5];
        int cnt = 0;
        for (int j = 0; j < NUM_AGENTS; j++)
            if (j != i && env->agents[j].team == own_team)
                other_order[cnt++] = j;
        for (int j = 0; j < NUM_AGENTS; j++)
            if (env->agents[j].team != own_team)
                other_order[cnt++] = j;
        /* cnt == 5 */

        for (int k = 0; k < 5; k++) {
            Agent *o = &env->agents[other_order[k]];
            float odist, obear;
            mag_bearing_rel(px, py, hdg, o->pos[0], o->pos[1], &odist, &obear);

            float abs_bear_them_to_us;
            { float d_tmp; mag_bearing(o->pos[0], o->pos[1], px, py, &d_tmp, &abs_bear_them_to_us); }
            float rel_heading = angle180(fmodf(o->heading - abs_bear_them_to_us + 360.0f, 360.0f));

            obs[idx++] = obear / 180.0f;
            obs[idx++] = odist / env->env_diag;
            obs[idx++] = rel_heading / 180.0f;
            obs[idx++] = o->speed / env->max_speed;
            obs[idx++] = o->has_flag ? 1.0f : -1.0f;
            obs[idx++] = o->on_own_side ? 1.0f : -1.0f;
            obs[idx++] = o->tagging_cooldown / env->tagging_cooldown;
            obs[idx++] = o->is_tagged ? 1.0f : -1.0f;
        }
        /* idx == OBS_SIZE (61) */

        /* Mirror bearings for red team.
         * Self slots:    0(opp_home), 2(own_home), 4,6,8,10(walls), 12(scrim)
         * Per-agent slots (bearing@+0, rel_heading@+2) for 5 agents:
         *   21,23  29,31  37,39  45,47  53,55                                */
        if (own_team == TEAM_RED) {
            static const int BEARING_IDX[] = {
                0, 2, 4, 6, 8, 10, 12,
                21, 23, 29, 31, 37, 39, 45, 47, 53, 55
            };
            for (int b = 0; b < 17; b++) {
                int bi = BEARING_IDX[b];
                obs[bi] = -obs[bi];
                if (obs[bi] <= -1.0f) obs[bi] = 1.0f;  /* wrap -180° → +180° */
            }
        }
    }
    /* Append identical global state to every agent's obs slot */
    compute_global_state(env);
}

/* ─── Reset ─────────────────────────────────────────────────────── */

static void c_reset(CTF *env) {
    env->current_time = 0.0f;
    env->done = 0;
    env->human_action_1 = -1;
    env->human_action_2 = -1;
    env->score[TEAM_BLUE] = 0;  env->score[TEAM_RED] = 0;
    env->grabs[TEAM_BLUE] = 0;  env->grabs[TEAM_RED] = 0;
    env->prev_score[TEAM_BLUE] = 0; env->prev_score[TEAM_RED] = 0;
    env->prev_grabs[TEAM_BLUE] = 0; env->prev_grabs[TEAM_RED] = 0;
    for (int i = 0; i < NUM_AGENTS; i++) env->prev_oob[i] = 0;

    /* Toggle team assignment each episode.
     * When team_swap=0: agents 0-2 = BLUE, 3-5 = RED  (normal)
     * When team_swap=1: agents 0-2 = RED,  3-5 = BLUE (swapped)
     * Combined with the red-team bearing negation in compute_obs, the
     * network sees semantically identical observations regardless of
     * which physical slot it occupies, preventing slot-based shortcuts. */
    env->team_swap ^= 1;
    for (int i = 0; i < NUM_AGENTS; i++) {
        int on_first_half = (i < TEAM_SIZE);
        env->agents[i].team = (on_first_half ^ env->team_swap)
                              ? TEAM_BLUE : TEAM_RED;
    }

    /* Reset flags to their start positions (fix [5]) */
    for (int t = 0; t < 2; t++) {
        env->flag_pos[t][0] = env->flag_start[t][0];
        env->flag_pos[t][1] = env->flag_start[t][1];
        env->flag_taken[t] = 0;
    }

    /* Spawn agents on own side, avoiding flag keepout */
    float margin = 2.0f;
    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        a->has_flag = 0;
        a->is_tagged = 0;
        a->oob = 0;
        a->speed = 0.0f;
        a->thrust = 0.0f;
        a->rudder = 0.0f;
        a->tagging_cooldown = env->tagging_cooldown;
        pid_reset(&a->speed_pid);
        pid_reset(&a->heading_pid);

        int team = a->team;
        float min_x, max_x;
        if (team == TEAM_BLUE) {
            min_x = margin;
            max_x = env->scrimmage_x - margin;
        } else {
            min_x = env->scrimmage_x + margin;
            max_x = env->field_w - margin;
        }
        float min_y = margin;
        float max_y = env->field_h - margin;

        float spawn_x, spawn_y;
        for (int attempt = 0; attempt < 50; attempt++) {
            spawn_x = min_x + randf() * (max_x - min_x);
            spawn_y = min_y + randf() * (max_y - min_y);
            float dx = spawn_x - env->flag_start[team][0];
            float dy = spawn_y - env->flag_start[team][1];
            if (sqrtf(dx*dx + dy*dy) >= env->flag_keepout)
                break;
        }

        a->pos[0] = spawn_x;     a->pos[1] = spawn_y;
        a->prev_pos[0] = spawn_x; a->prev_pos[1] = spawn_y;
        a->heading = angle180(randf() * 360.0f - 180.0f);
        a->on_own_side = 1;
    }

    for (int i = 0; i < NUM_AGENTS; i++) {
        env->rewards[i] = 0.0f;
        env->terminals[i] = 0;
        env->agent_returns[i] = 0.0f;
    }

    compute_obs(env);
}

/* ─── Reward computation ───────────────────────────────────────── */

/* Euclidean distance from (px,py) to (tx,ty) */
static inline float dist2d(float px, float py, float tx, float ty) {
    float dx = tx - px, dy = ty - py;
    return sqrtf(dx*dx + dy*dy);
}

/* Distance from point to the closest home base of the given team */
static inline float dist_to_closest_home(CTF *env, int team, float px, float py) {
    float best = 1e30f;
    for (int b = 0; b < 2; b++) {
        float d = dist2d(px, py, env->home_bases[team][b][0], env->home_bases[team][b][1]);
        if (d < best) best = d;
    }
    return best;
}

static void compute_rewards(CTF *env) {
    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        float reward = 0.0f;

        /* ── Sparse: OOB penalty ── */
        if (a->oob && !env->prev_oob[i])
            reward -= 0.25f;

        /* ── Sparse: grabs and captures ── */
        for (int t = 0; t < 2; t++) {
            int new_grabs = env->grabs[t] - env->prev_grabs[t];
            if (new_grabs > 0)
                reward += (t == a->team) ? 0.25f * new_grabs : -0.25f * new_grabs;

            int new_caps = env->score[t] - env->prev_score[t];
            if (new_caps > 0)
                reward += (t == a->team) ? 1.0f * new_caps : -1.0f * new_caps;
        }

        int   opp_team = 1 - a->team;
        float cx = a->pos[0],      cy = a->pos[1];
        float px = a->prev_pos[0], py = a->prev_pos[1];

        /* ── Shape 1: approach opponent flag when no teammate holds it ──
         * Active when: no flag held by self, flag not yet grabbed by team,
         * not tagged.  Deactivates the moment a teammate grabs the flag.  */
        if (!a->has_flag && !env->flag_taken[opp_team] && !a->is_tagged) {
            float fx     = env->flag_pos[opp_team][0];
            float fy     = env->flag_pos[opp_team][1];
            float d_prev = dist2d(px, py, fx, fy);
            float d_curr = dist2d(cx, cy, fx, fy);
            reward += 0.3f * (d_prev - d_curr) / env->env_diag;
        }

        /* ── Shape 2: approach own home when carrying flag ── */
        if (a->has_flag && !a->is_tagged) {
            float d_prev = dist_to_closest_home(env, a->team, px, py);
            float d_curr = dist_to_closest_home(env, a->team, cx, cy);
            reward += 0.4f * (d_prev - d_curr) / env->env_diag;
        }

        /* ── Shape 2b: evade nearest opponent when carrying flag on opp side ── */
        if (a->has_flag && !a->on_own_side && !a->is_tagged) {
            float best_prev = 1e30f, best_curr = 1e30f;
            for (int j = 0; j < NUM_AGENTS; j++) {
                if (env->agents[j].team == a->team) continue;
                float dp = dist2d(px, py, env->agents[j].prev_pos[0], env->agents[j].prev_pos[1]);
                float dc = dist2d(cx, cy, env->agents[j].pos[0],      env->agents[j].pos[1]);
                if (dp < best_prev) best_prev = dp;
                if (dc < best_curr) best_curr = dc;
            }
            if (best_prev < 1e29f)
                reward += 0.2f * (best_curr - best_prev) / env->env_diag;
        }

        /* ── Shape 3: pressure nearest opponent while on own side ── */
        if (a->on_own_side && !a->has_flag && !a->is_tagged) {
            float best_prev = 1e30f, best_curr = 1e30f;
            for (int j = 0; j < NUM_AGENTS; j++) {
                if (env->agents[j].team == a->team) continue;
                float dp = dist2d(px, py, env->agents[j].prev_pos[0], env->agents[j].prev_pos[1]);
                float dc = dist2d(cx, cy, env->agents[j].pos[0],      env->agents[j].pos[1]);
                if (dp < best_prev) best_prev = dp;
                if (dc < best_curr) best_curr = dc;
            }
            if (best_prev < 1e29f)
                reward += 0.15f * (best_prev - best_curr) / env->env_diag;
        }

        /* ── Shape 4: penalty for being on opponent side without flag ──
         * ONLY active when a teammate already has the flag (flag_taken).
         * When the flag is still free, Shape 1 is guiding the agent toward
         * it — applying Shape 4 simultaneously would create a direct
         * conflict that prevents agents from ever crossing the scrimmage
         * line.  Once a teammate grabs, remaining agents on the opp side
         * serve no purpose and should return.                             */
        if (!a->has_flag && !a->on_own_side && !a->is_tagged
                && env->flag_taken[opp_team]) {
            float dist_past;
            if (a->team == TEAM_BLUE)
                dist_past = cx - env->scrimmage_x;
            else
                dist_past = env->scrimmage_x - cx;
            if (dist_past > 0.0f)
                reward -= 0.1f * dist_past / (env->field_w * 0.5f);
        }

        env->rewards[i] = reward;
        env->agent_returns[i] += reward;
    }
}

/* ─── Step ──────────────────────────────────────────────────────── */

static void c_step(CTF *env) {
    if (env->done) {
        env->log.episode_return += env->agent_returns[0];
        env->log.episode_length += env->current_time;
        env->log.blue_score += (float)env->score[TEAM_BLUE];
        env->log.red_score  += (float)env->score[TEAM_RED];
        env->log.n += 1.0f;
        c_reset(env);
        compute_obs(env);
        return;
    }

    /* ── Save prev state ── */
    env->prev_score[TEAM_BLUE] = env->score[TEAM_BLUE];
    env->prev_score[TEAM_RED]  = env->score[TEAM_RED];
    env->prev_grabs[TEAM_BLUE] = env->grabs[TEAM_BLUE];
    env->prev_grabs[TEAM_RED]  = env->grabs[TEAM_RED];
    for (int i = 0; i < NUM_AGENTS; i++) {
        env->prev_oob[i] = env->agents[i].oob;
        env->agents[i].oob = 0;    /* cleared here; step 4 sets it if newly OOB */
    }

    /* ── 1. Tagging cooldown ── */
    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        if (a->tagging_cooldown < env->tagging_cooldown) {
            a->tagging_cooldown += (float)env->sim_speedup * env->dt;
            if (a->tagging_cooldown > env->tagging_cooldown)
                a->tagging_cooldown = env->tagging_cooldown;
        }
    }

    /* ── 2. Process actions & move agents ── */
    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        int act = env->actions[i];

        int is_human = 0;
        if (env->human_override_enabled) {
            /* fix [1]: red agents are now indices 3 and 4 */
            if (i == 3) {
                act = (env->human_action_1 >= 0 && env->human_action_1 < NUM_ACTIONS)
                      ? env->human_action_1 : NUM_ACTIONS - 1;
                is_human = 1;
            }
            if (i == 4) {
                act = (env->human_action_2 >= 0 && env->human_action_2 < NUM_ACTIONS)
                      ? env->human_action_2 : NUM_ACTIONS - 1;
                is_human = 1;
            }
        }
        if (act < 0 || act >= NUM_ACTIONS) act = NUM_ACTIONS - 1;

        float speed_frac  = ACTION_MAP[act][0];
        float rel_heading = ACTION_MAP[act][1];
        float desired_speed = speed_frac * env->max_speed;

        if (a->team == TEAM_RED && !is_human)
            rel_heading = -rel_heading;

        /* fix [7]: tagged agent drives toward edge of closest own home base */
        if (a->is_tagged) {
            float hx, hy;
            closest_home_edge(env, a->team, a->pos[0], a->pos[1], &hx, &hy);
            float dist_home, bear_home;
            mag_bearing_rel(a->pos[0], a->pos[1], a->heading,
                            hx, hy, &dist_home, &bear_home);
            desired_speed = env->max_speed;
            rel_heading = bear_home;
        }

        /* NOTE: OOB action override removed (fix [6]): OOB agents are
         * teleported to their closest home base in step 4.              */

        for (int s = 0; s < env->sim_speedup; s++)
            move_agent(env, a, desired_speed, rel_heading);
    }

    env->current_time += (float)env->sim_speedup * env->dt;

    /* ── 3. Update on-side status ── */
    for (int i = 0; i < NUM_AGENTS; i++)
        env->agents[i].on_own_side = check_on_side(env, &env->agents[i]);

    /* ── 4. Check OOB: teleport to closest home base (fix [6]) ── */
    /* Use strict inequality so that corner home bases (which sit exactly
     * on the field boundary) are treated as in-bounds.  An agent that
     * PID-drives to a corner to untag must not re-trigger OOB. */
    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        if (a->pos[0] < 0.0f || a->pos[0] > env->field_w ||
            a->pos[1] < 0.0f || a->pos[1] > env->field_h)
        {
            a->oob = 1;           /* triggers reward penalty via compute_rewards */
            a->is_tagged = 1;     /* auto-tag */

            if (a->has_flag) {
                a->has_flag = 0;
                int opp_team = 1 - a->team;
                env->flag_pos[opp_team][0] = env->flag_start[opp_team][0];
                env->flag_pos[opp_team][1] = env->flag_start[opp_team][1];
                env->flag_taken[opp_team] = 0;
            }

            /* Teleport to the inward edge of the closest home base
             * (home_radius away from the corner) so the agent lands
             * cleanly inside the home zone, not on the boundary.    */
            float hx, hy;
            closest_home_edge(env, a->team, a->pos[0], a->pos[1], &hx, &hy);
            a->pos[0] = hx;       a->pos[1] = hy;
            a->prev_pos[0] = hx;  a->prev_pos[1] = hy;
            a->speed = 0.0f;
            a->thrust = 0.0f;
            a->rudder = 0.0f;
            pid_reset(&a->speed_pid);
            pid_reset(&a->heading_pid);
        }
    }

    /* ── 5. Flag pickups ── */
    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        int opp_team = 1 - a->team;
        if (a->has_flag || env->flag_taken[opp_team] || a->on_own_side || a->is_tagged || a->oob)
            continue;
        float dx = a->pos[0] - env->flag_pos[opp_team][0];
        float dy = a->pos[1] - env->flag_pos[opp_team][1];
        if (sqrtf(dx*dx + dy*dy) < env->catch_radius) {
            a->has_flag = 1;
            env->flag_taken[opp_team] = 1;
            env->flag_pos[opp_team][0] = a->pos[0];
            env->flag_pos[opp_team][1] = a->pos[1];
            env->grabs[a->team]++;
        }
    }

    /* ── 6. Tagging ── */
    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *tagger = &env->agents[i];
        if (!tagger->on_own_side || tagger->oob || tagger->is_tagged) continue;
        if (tagger->tagging_cooldown < env->tagging_cooldown) continue;

        for (int j = 0; j < NUM_AGENTS; j++) {
            Agent *target = &env->agents[j];
            if (target->team == tagger->team) continue;
            if (target->on_own_side || target->is_tagged) continue;

            float dx = tagger->pos[0] - target->pos[0];
            float dy = tagger->pos[1] - target->pos[1];
            if (sqrtf(dx*dx + dy*dy) < env->catch_radius) {
                target->is_tagged = 1;
                if (target->has_flag) {
                    target->has_flag = 0;
                    int tagger_team = tagger->team;
                    env->flag_pos[tagger_team][0] = env->flag_start[tagger_team][0];
                    env->flag_pos[tagger_team][1] = env->flag_start[tagger_team][1];
                    env->flag_taken[tagger_team] = 0;
                }
                tagger->tagging_cooldown = 0.0f;
                break;
            }
        }
    }

    /* ── 7. Flag captures: reach own home base (fixes [3] and [4]) ── */
    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        if (!a->has_flag || a->is_tagged) continue;
        if (at_any_home(env, a->team, a->pos[0], a->pos[1])) {
            int opp_team = 1 - a->team;
            a->has_flag = 0;
            env->flag_pos[opp_team][0] = env->flag_start[opp_team][0];
            env->flag_pos[opp_team][1] = env->flag_start[opp_team][1];
            env->flag_taken[opp_team] = 0;
            env->score[a->team]++;
        }
    }

    /* ── 8. Untag: reach any own home base (fixes [2] and [3]) ── */
    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        if (a->is_tagged && at_any_home(env, a->team, a->pos[0], a->pos[1]))
            a->is_tagged = 0;
    }

    /* ── 9. Update flag positions for carried flags ── */
    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        if (a->has_flag) {
            int opp_team = 1 - a->team;
            env->flag_pos[opp_team][0] = a->pos[0];
            env->flag_pos[opp_team][1] = a->pos[1];
        }
    }

    /* ── 10. Check done ── */
    int terminated = (env->score[TEAM_BLUE] >= env->max_score ||
                      env->score[TEAM_RED]  >= env->max_score ||
                      env->current_time     >= env->max_time);
    if (terminated) env->done = 1;
    for (int i = 0; i < NUM_AGENTS; i++)
        env->terminals[i] = terminated ? 1 : 0;

    /* ── 11. Compute rewards ── */
    compute_rewards(env);

    /* ── 12. Compute observations ── */
    compute_obs(env);
}

/* ─── Close ─────────────────────────────────────────────────────── */

static void c_close(CTF *env) {
    if (env->client != NULL) {
        CloseWindow();
        free(env->client);
        env->client = NULL;
    }
}

/* ─── Rendering ─────────────────────────────────────────────────── */

typedef struct Client {
    int screen_w, screen_h;
    float scale;
    float offset_x, offset_y;
} Client;

static Client* make_client(CTF *env) {
    int target_w = 1280, target_h = 720;
    float scale_x = (float)target_w / env->field_w;
    float scale_y = (float)target_h / env->field_h;
    float scale = ((scale_x < scale_y) ? scale_x : scale_y) * 0.9f;
    int sw = (int)(env->field_w * scale) + 80;
    int sh = (int)(env->field_h * scale) + 80;
    float ox = (sw - env->field_w * scale) / 2.0f;
    float oy = (sh - env->field_h * scale) / 2.0f;

    Client *c = (Client*)malloc(sizeof(Client));
    c->screen_w = sw;  c->screen_h = sh;
    c->scale = scale;  c->offset_x = ox;  c->offset_y = oy;

    InitWindow(sw, sh, "PufferLib CTF");
    SetTargetFPS(30);
    return c;
}

static inline int sx(Client *c, float fx) { return (int)(c->offset_x + fx * c->scale); }
static inline int sy(Client *c, CTF *env, float fy) { return (int)(c->offset_y + (env->field_h - fy) * c->scale); }

static void c_render(CTF *env) {
    if (env->client == NULL)
        env->client = make_client(env);
    Client *c = env->client;

    env->human_action_1 = -1;
    env->human_action_2 = -1;
    if (IsKeyDown(KEY_ESCAPE)) exit(0);
    if (IsKeyPressed(KEY_SPACE))
        env->human_override_enabled = !env->human_override_enabled;

    if (env->human_override_enabled) {
        /* Arrow keys → agent 3 (red, fix [1]) */
        int u1 = IsKeyDown(KEY_UP),    d1 = IsKeyDown(KEY_DOWN);
        int l1 = IsKeyDown(KEY_LEFT),  r1 = IsKeyDown(KEY_RIGHT);
        if      (u1 && !d1 && !l1 && !r1) env->human_action_1 = 4;
        else if (u1 && r1)                 env->human_action_1 = 3;
        else if (r1 && !u1 && !d1)        env->human_action_1 = 2;
        else if (d1 && r1)                 env->human_action_1 = 1;
        else if (d1 && !l1 && !r1)        env->human_action_1 = 0;
        else if (d1 && l1)                 env->human_action_1 = 7;
        else if (l1 && !u1 && !d1)        env->human_action_1 = 6;
        else if (u1 && l1)                 env->human_action_1 = 5;

        /* WASD → agent 4 (red, fix [1]) */
        int u2 = IsKeyDown(KEY_W),  d2 = IsKeyDown(KEY_S);
        int l2 = IsKeyDown(KEY_A),  r2 = IsKeyDown(KEY_D);
        if      (u2 && !d2 && !l2 && !r2) env->human_action_2 = 4;
        else if (u2 && r2)                 env->human_action_2 = 3;
        else if (r2 && !u2 && !d2)        env->human_action_2 = 2;
        else if (d2 && r2)                 env->human_action_2 = 1;
        else if (d2 && !l2 && !r2)        env->human_action_2 = 0;
        else if (d2 && l2)                 env->human_action_2 = 7;
        else if (l2 && !u2 && !d2)        env->human_action_2 = 6;
        else if (u2 && l2)                 env->human_action_2 = 5;
    }

    BeginDrawing();
    ClearBackground((Color){6, 24, 24, 255});

    int fx0 = sx(c, 0), fy0 = sy(c, env, env->field_h);
    int fw = (int)(env->field_w * c->scale);
    int fh = (int)(env->field_h * c->scale);
    DrawRectangle(fx0, fy0, fw, fh, (Color){30, 60, 30, 255});
    DrawRectangle(fx0,        fy0, fw/2, fh, (Color){20, 40, 70, 128});
    DrawRectangle(fx0 + fw/2, fy0, fw/2, fh, (Color){70, 30, 30, 128});

    /* Scrimmage line */
    int scrim_sx = sx(c, env->scrimmage_x);
    DrawLine(scrim_sx, sy(c, env, 0), scrim_sx, sy(c, env, env->field_h), WHITE);

    /* Corner home bases: filled translucent disc + thick outline */
    for (int t = 0; t < 2; t++) {
        Color hc      = (t == TEAM_BLUE) ? (Color){0, 100, 255, 255} : (Color){255, 50, 50, 255};
        Color hc_fill = (t == TEAM_BLUE) ? (Color){0, 100, 255,  40} : (Color){255, 50, 50,  40};
        float hr = env->home_radius * c->scale;
        for (int b = 0; b < 2; b++) {
            int hsx = sx(c, env->home_bases[t][b][0]);
            int hsy = sy(c, env, env->home_bases[t][b][1]);
            DrawCircle(hsx, hsy, hr, hc_fill);          /* filled tint   */
            for (int ring = 0; ring < 3; ring++)         /* thick outline */
                DrawCircleLines(hsx, hsy, hr - ring, hc);
        }
    }

    /* Flags: grab-radius circle + triangle marker */
    for (int t = 0; t < 2; t++) {
        Color fc      = (t == TEAM_BLUE) ? (Color){0, 100, 255, 255} : (Color){255, 50, 50, 255};
        Color fc_fill = (t == TEAM_BLUE) ? (Color){0, 100, 255,  30} : (Color){255, 50, 50,  30};
        int flag_sx = sx(c, env->flag_pos[t][0]);
        int flag_sy = sy(c, env, env->flag_pos[t][1]);
        float gr = env->catch_radius * c->scale;        /* grab radius circle */
        DrawCircle(flag_sx, flag_sy, gr, fc_fill);
        for (int ring = 0; ring < 2; ring++)
            DrawCircleLines(flag_sx, flag_sy, gr - ring, fc);
        /* Triangle marker on top */
        DrawTriangle(
            (Vector2){flag_sx,      flag_sy - 14},
            (Vector2){flag_sx -  9, flag_sy +  9},
            (Vector2){flag_sx +  9, flag_sy +  9},
            fc
        );
    }

    /* fix [1]: 6 agent colors (0-2 blue, 3-5 red) */
    Color agent_colors[NUM_AGENTS] = {
        {30,  120, 255, 255},   /* Blue 0 */
        {70,  160, 255, 255},   /* Blue 1 */
        {110, 190, 255, 255},   /* Blue 2 */
        {255, 60,  60,  255},   /* Red  0 */
        {255, 110, 80,  255},   /* Red  1 */
        {255, 160, 110, 255},   /* Red  2 */
    };

    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        int ax = sx(c, a->pos[0]);
        int ay = sy(c, env, a->pos[1]);
        float r = 2.0f * c->scale;
        if (r < 5) r = 5;

        Color col = agent_colors[i];
        if (a->is_tagged) col.a = 128;

        DrawCircle(ax, ay, (int)r, col);

        float hdg_rad = deg2rad(a->heading);
        int tip_x = ax + (int)(sinf(hdg_rad) * r * 2.0f);
        int tip_y = ay - (int)(cosf(hdg_rad) * r * 2.0f);
        DrawLine(ax, ay, tip_x, tip_y, WHITE);

        if (a->has_flag)
            DrawCircle(ax, ay, (int)(r * 0.5f), YELLOW);

        char label[4];
        snprintf(label, sizeof(label), "%d", i);
        DrawText(label, ax - 4, ay - (int)r - 14, 12, WHITE);

        if (a->is_tagged) {
            Color tag_color = {230, 41, 55, 255};
            DrawLine(ax-(int)r, ay-(int)r, ax+(int)r, ay+(int)r, tag_color);
            DrawLine(ax-(int)r, ay+(int)r, ax+(int)r, ay-(int)r, tag_color);
        }
    }

    /* HUD */
    char hud[128];
    snprintf(hud, sizeof(hud), "Blue %d - %d Red  |  Time: %.0f / %.0f",
             env->score[TEAM_BLUE], env->score[TEAM_RED],
             env->current_time, env->max_time);
    DrawText(hud, 10, 10, 20, WHITE);

    char status[128];
    snprintf(status, sizeof(status),
             "Override: %s (SPACE)  |  Arrows=agent3  WASD=agent4  |  ESC: quit",
             env->human_override_enabled ? "ON " : "OFF");
    DrawText(status, 10, sy(c, env, 0) + 20, 14,
             env->human_override_enabled ? GREEN : GRAY);

    EndDrawing();
}

#endif /* CTF_H */