/*
 * Minimal Capture-The-Flag environment for PufferLib
 * Reimplements core PyQuaticus 2v2 CTF mechanics in C.
 *
 * Assumptions / simplifications vs full PyQuaticus:
 *   - Fixed 2v2 (4 agents total, indices 0-1 blue, 2-3 red)
 *   - Rectangular field, no GPS, no obstacles
 *   - Simplified USV dynamics (PID speed + heading control inspired by Heron)
 *   - 17 discrete actions (8 headings x 2 speeds + no-op)
 *   - Default (non-lidar) observation space
 *   - caps_and_grabs reward function
 *   - No observation history stacking (single frame)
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

#define NUM_AGENTS  4
#define TEAM_SIZE   2
#define NUM_TEAMS   2

#define TEAM_BLUE   0
#define TEAM_RED    1

#define NUM_ACTIONS 17   /* 8 headings x 2 speeds + 1 no-op */

/* Per-agent obs layout (non-lidar, 2v2):
 *   opponent_home_bearing, opponent_home_dist         (2)
 *   own_home_bearing, own_home_dist                   (2)
 *   wall_0..3 bearing, wall_0..3 dist                 (8)
 *   scrimmage_bearing, scrimmage_dist                 (2)
 *   speed                                             (1)
 *   has_flag                                          (1)
 *   on_side                                           (1)
 *   tagging_cooldown                                  (1)
 *   is_tagged                                         (1)
 *   team_score                                        (1)
 *   opponent_score                                    (1)
 *   --- per other agent (1 teammate + 2 opponents) x 8 = 24 ---
 *   bearing, distance, relative_heading, speed,
 *   has_flag, on_side, tagging_cooldown, is_tagged
 *   --- role one-hot encoding ---                     (2)
 *   role_attacker (1.0 if attacker, -1.0 if defender)
 *   role_defender (1.0 if defender, -1.0 if attacker)
 *
 *   Total = 21 + 3*8 + 2 = 47
 *
 *   Role assignment: agent_index % 2 == 0 → attacker
 *                    agent_index % 2 == 1 → defender
 */
#define OBS_SIZE        47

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

static inline float heading_to_angle(float hdg) {
    return (90.0f - hdg);
}

/* Random float in [0, 1) using stdlib rand() (seeded by env_binding) */
static inline float randf(void) {
    return (float)rand() / ((float)RAND_MAX + 1.0f);
}

/* Fisher-Yates shuffle for agent processing order (fixes blue-first bias) */
static inline void shuffle_agents(int *order, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }
}

/* Return (magnitude, bearing in [-180,180]).
 * bearing uses nautical convention: 0=N, 90=E */
static inline void mag_bearing(float ax, float ay, float bx, float by,
                                float *out_dist, float *out_bearing)
{
    float dx = bx - ax;
    float dy = by - ay;
    float dist = sqrtf(dx * dx + dy * dy);
    /* atan2(dx,dy) gives angle from N (y+) clockwise */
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
    float pos[2];       /* x, y */
    float prev_pos[2];
    float speed;        /* m/s */
    float heading;      /* degrees, nautical: 0=N, 90=E */
    int   team;         /* TEAM_BLUE or TEAM_RED */
    int   has_flag;
    int   on_own_side;
    float tagging_cooldown; /* counts up from 0 to max_cooldown */
    int   is_tagged;
    int   oob;
    /* Heron-like dynamics state */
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
    /* PufferLib interface (required) */
    float *observations;         /* float obs: OBS_SIZE per agent */
    int   *actions;              /* discrete actions */
    float *rewards;
    unsigned char *terminals;

    Log log;
    Client *client;

    /* Config (set once) */
    float field_w, field_h;     /* env_bounds */
    float max_speed;            /* Heron max speed = 2.0 */
    float dt;                   /* 0.1 */
    int   sim_speedup;          /* sim_speedup_factor */
    float catch_radius;         /* 10.0 */
    float flag_keepout;         /* 3.0 */
    float tagging_cooldown;     /* configured max cooldown */
    int   max_score;
    float max_time;
    float oob_speed_frac;       /* 0.5 */
    int   use_dense_reward;     /* 0 = sparse only (baseline), 1 = dense+sparse */
    int   use_role_obs;          /* 0 = no role encoding (baseline), 1 = role one-hot */

    /* Heron dynamics params */
    float thrust_map_x[3];     /* [0, 40, 100] */
    float thrust_map_y[3];     /* [0, 1, 2]    */
    float max_thrust;
    float max_rudder;
    float turn_rate;            /* 0-100 */
    float turn_loss;
    float max_dec;

    /* Derived geometry */
    float flag_home[2][2];      /* [team][x,y] */
    float flag_pos[2][2];       /* current flag positions */
    int   flag_taken[2];        /* 1 if opposing team grabbed it */
    float scrimmage_x;          /* x of vertical scrimmage line */
    /* Walls as segments: 4 walls */
    float walls[4][4];          /* [wall_id][x1,y1,x2,y2] */
    float env_diag;             /* diagonal of env for normalizing */

    /* Game state */
    Agent agents[NUM_AGENTS];
    int   score[2];             /* captures per team */
    int   grabs[2];             /* grabs per team */
    int   prev_score[2];
    int   prev_grabs[2];
    int   prev_oob[NUM_AGENTS];
    float current_time;
    int   done;

    /* Per-agent logged returns */
    float agent_returns[NUM_AGENTS];

    /* Keyboard control for manual play */
    int   human_action_1;         /* agent 2 (red) – arrow keys */
    int   human_action_2;         /* agent 3 (red) – WASD        */
    int   human_override_enabled; /* toggled by SPACE */
} CTF;

/* ─── Heron-like dynamics ───────────────────────────────────────── */

/* Piecewise linear interpolation (thrust_map) */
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
    /* ── Speed PID → thrust ── */
    float speed_err = desired_speed - a->speed;
    float delta_thrust = pid_update(&a->speed_pid, speed_err);
    float new_thrust = a->thrust + delta_thrust;
    if (new_thrust < 0.01f) new_thrust = 0.0f;
    new_thrust = clampf(new_thrust, -env->max_thrust, env->max_thrust);
    a->thrust = new_thrust;

    /* ── Heading PID → rudder ── */
    float new_rudder = 0.0f;
    if (new_thrust > 0.0f) {
        new_rudder = pid_update(&a->heading_pid, heading_error);
        new_rudder = clampf(new_rudder, -100.0f, 100.0f);
    }
    a->rudder = new_rudder;

    /* ── Propagate speed ── */
    float next_speed = thrust_to_speed(env, new_thrust);
    next_speed *= 1.0f - (fabsf(new_rudder) / 100.0f) * env->turn_loss;
    /* Deceleration limit */
    if (env->max_dec > 0.0f && (a->speed - next_speed) / env->dt > env->max_dec) {
        next_speed = a->speed - env->max_dec * env->dt;
    }

    /* ── Propagate heading ── */
    float delta_deg = new_rudder * (env->turn_rate / 100.0f) * env->dt;
    delta_deg *= 1.0f + (fabsf(new_thrust) - 50.0f) / 50.0f;
    if (new_thrust < 0.0f) delta_deg = -delta_deg;
    float new_heading = angle180(a->heading + delta_deg);

    /* ── Propagate position ── */
    float avg_speed = (next_speed + a->speed) / 2.0f;
    float hdg_rad = deg2rad(a->heading);
    float new_hdg_rad = deg2rad(new_heading);
    float s = sinf(new_hdg_rad) + sinf(hdg_rad);
    float c = cosf(new_hdg_rad) + cosf(hdg_rad);
    float avg_hdg = atan2f(s, c);
    /* nautical: x += sin(hdg)*speed, y += cos(hdg)*speed */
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
/* Vertical scrimmage: blue is on side when x < scrimmage_x, red when x >= */
static inline int check_on_side(CTF *env, Agent *a) {
    if (a->team == TEAM_BLUE)
        return a->pos[0] < env->scrimmage_x;
    else
        return a->pos[0] > env->scrimmage_x;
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
    /* Geometry */
    env->scrimmage_x = env->field_w / 2.0f;

    /* Flag homes: blue on left quarter, red on right quarter, both at mid-y */
    env->flag_home[TEAM_BLUE][0] = env->field_w * 0.25f;
    env->flag_home[TEAM_BLUE][1] = env->field_h * 0.5f;
    env->flag_home[TEAM_RED][0]  = env->field_w * 0.75f;
    env->flag_home[TEAM_RED][1]  = env->field_h * 0.5f;

    /* Walls (as segments) */
    /* Wall 0: bottom  y=0 */
    env->walls[0][0] = 0;          env->walls[0][1] = 0;
    env->walls[0][2] = env->field_w; env->walls[0][3] = 0;
    /* Wall 1: right  x=field_w */
    env->walls[1][0] = env->field_w; env->walls[1][1] = 0;
    env->walls[1][2] = env->field_w; env->walls[1][3] = env->field_h;
    /* Wall 2: top  y=field_h */
    env->walls[2][0] = env->field_w; env->walls[2][1] = env->field_h;
    env->walls[2][2] = 0;          env->walls[2][3] = env->field_h;
    /* Wall 3: left  x=0 */
    env->walls[3][0] = 0;          env->walls[3][1] = env->field_h;
    env->walls[3][2] = 0;          env->walls[3][3] = 0;

    env->env_diag = sqrtf(env->field_w * env->field_w + env->field_h * env->field_h);

    /* Heron defaults */
    env->thrust_map_x[0] = 0.0f;  env->thrust_map_x[1] = 40.0f;   env->thrust_map_x[2] = 100.0f;
    env->thrust_map_y[0] = 0.0f;  env->thrust_map_y[1] = 1.0f;    env->thrust_map_y[2] = 2.0f;
    env->max_thrust = 100.0f;
    env->max_rudder = 100.0f;
    env->turn_rate  = 60.0f;
    env->turn_loss  = 0.85f;
    env->max_dec    = 0.5f;

    for (int i = 0; i < NUM_AGENTS; i++)
        init_agent(env, &env->agents[i], i);

    env->client = NULL;
    env->human_override_enabled = 0;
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

        /* Opponent home */
        mag_bearing_rel(px, py, hdg, env->flag_home[opp_team][0], env->flag_home[opp_team][1], &dist, &bear);
        obs[idx++] = bear / 180.0f;
        obs[idx++] = dist / env->env_diag;

        /* Own home */
        mag_bearing_rel(px, py, hdg, env->flag_home[own_team][0], env->flag_home[own_team][1], &dist, &bear);
        obs[idx++] = bear / 180.0f;
        obs[idx++] = dist / env->env_diag;

        /* 4 walls – for red, swap left/right wall indices (1↔3)
         * so the same semantic wall (own-side lateral, opponent-side
         * lateral) occupies the same obs slot.  Top/bottom (0,2)
         * stay unchanged because the field mirror is left-right only. */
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

        /* Scrimmage line (vertical at scrimmage_x, from y=0 to y=field_h) */
        {
            float cx, cy;
            closest_point_on_seg(env->scrimmage_x, 0, env->scrimmage_x, env->field_h,
                                  px, py, &cx, &cy);
            mag_bearing_rel(px, py, hdg, cx, cy, &dist, &bear);
            obs[idx++] = bear / 180.0f;
            obs[idx++] = dist / env->env_diag;
        }

        /* Speed (normalized by max_speed) */
        obs[idx++] = a->speed / env->max_speed;

        /* Has flag */
        obs[idx++] = a->has_flag ? 1.0f : -1.0f;

        /* On side */
        obs[idx++] = a->on_own_side ? 1.0f : -1.0f;

        /* Tagging cooldown (normalized) */
        obs[idx++] = a->tagging_cooldown / env->tagging_cooldown;

        /* Is tagged */
        obs[idx++] = a->is_tagged ? 1.0f : -1.0f;

        /* Team score (normalized by max_score) */
        obs[idx++] = (float)env->score[own_team] / (float)env->max_score;

        /* Opponent score */
        obs[idx++] = (float)env->score[opp_team] / (float)env->max_score;

        /* Other agents: teammates first, then opponents */
        /* Build ordered list: same-team agents (excl self), then other-team */
        int other_order[3];
        int cnt = 0;
        /* teammates (excluding self) */
        for (int j = 0; j < NUM_AGENTS; j++) {
            if (j != i && env->agents[j].team == own_team)
                other_order[cnt++] = j;
        }
        /* opponents */
        for (int j = 0; j < NUM_AGENTS; j++) {
            if (env->agents[j].team != own_team)
                other_order[cnt++] = j;
        }

        for (int k = 0; k < 3; k++) {
            Agent *o = &env->agents[other_order[k]];
            float odist, obear;
            mag_bearing_rel(px, py, hdg, o->pos[0], o->pos[1], &odist, &obear);

            /* Other agent's heading relative to vector pointing from them back to us */
            float abs_bear_them_to_us;
            {
                float d_tmp;
                mag_bearing(o->pos[0], o->pos[1], px, py, &d_tmp, &abs_bear_them_to_us);
            }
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
        /* idx should be 45 at this point (base OBS_SIZE before role) */

        /* For red agents, negate all bearing/heading components to
         * achieve left-right mirror symmetry with blue's perspective.
         * After negation, re-wrap: -180° and +180° are the same angle,
         * but angle180() maps to (-180, +180], so clamp -1 → +1. */
        if (own_team == TEAM_RED) {
            static const int BEARING_IDX[] = {
                0, 2, 4, 6, 8, 10, 12,   /* home, walls, scrimmage */
                21, 23, 29, 31, 37, 39    /* other-agent bearing & rel_heading */
            };
            for (int b = 0; b < 13; b++) {
                int bi = BEARING_IDX[b];
                obs[bi] = -obs[bi];
                if (obs[bi] <= -1.0f) obs[bi] = 1.0f;  /* wrap -180° → +180° */
            }
        }

        /*
         * Role one-hot encoding (obs[45], obs[46]):
         *   attacker signal: +1.0 if agent is attacker, -1.0 if defender
         *   defender signal: +1.0 if agent is defender, -1.0 if attacker
         *
         * Role assignment: agent_index % 2 == 0 → attacker
         *                  agent_index % 2 == 1 → defender
         *
         * Using ±1 instead of 0/1 to match the normalization range
         * of all other binary obs features (has_flag, on_side, etc.)
         *
         * This two-slot encoding lets the policy learn different strategies
         * for attackers vs defenders within a single shared network — no need
         * for separate networks.
         */
        if (env->use_role_obs) {
            int is_attacker_role = (i % 2 == 0) ? 1 : 0;
            obs[idx++] = is_attacker_role ?  1.0f : -1.0f;  /* role_attacker */
            obs[idx++] = is_attacker_role ? -1.0f :  1.0f;  /* role_defender */
        } else {
            obs[idx++] = 0.0f;  /* role_attacker — disabled (baseline) */
            obs[idx++] = 0.0f;  /* role_defender — disabled (baseline) */
        }
        /* idx should now be OBS_SIZE (47) */
    }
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

    /* Reset flags */
    for (int t = 0; t < 2; t++) {
        env->flag_pos[t][0] = env->flag_home[t][0];
        env->flag_pos[t][1] = env->flag_home[t][1];
        env->flag_taken[t] = 0;
    }

    /* Reset agents: random spawn on own side (mirrors original on_sides_init) */
    float margin = 2.0f;  /* buffer from walls */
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

        /* Random spawn position on own side, avoiding flag keepout */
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
            float dx = spawn_x - env->flag_home[team][0];
            float dy = spawn_y - env->flag_home[team][1];
            if (sqrtf(dx*dx + dy*dy) >= env->flag_keepout)
                break;
        }

        a->pos[0] = spawn_x;
        a->pos[1] = spawn_y;
        a->prev_pos[0] = spawn_x;
        a->prev_pos[1] = spawn_y;

        /* Random heading */
        a->heading = angle180(randf() * 360.0f - 180.0f);
        a->on_own_side = 1;
    }

    /* Zero reward & terminal buffers */
    for (int i = 0; i < NUM_AGENTS; i++) {
        env->rewards[i] = 0.0f;
        env->terminals[i] = 0;
        env->agent_returns[i] = 0.0f;
    }

    /* Compute initial observations */
    compute_obs(env);
}

/* ─── Reward computation ───────────────────────────────────────── */

/*
 * Reward shaping constants — easy to tune without recompiling policy.
 *
 * SPARSE rewards (original caps_and_grabs):
 *   r_oob      = -1.0  on first step out-of-bounds
 *   r_grab     = ±0.25 when a team grabs the opponent flag
 *   r_capture  = ±1.0  when a team scores
 *
 * DENSE shaping (added for faster credit assignment):
 *   r_attacker_carry  per-step bonus for the attacker carrying the flag
 *                     toward home → encourages flag-return behaviour
 *   r_defender_guard  per-step bonus for a defender staying on own side
 *                     while an opponent is on their side → guard incentive
 *   r_tagged_penalty  per-step penalty while tagged → avoid being tagged
 *
 * Role assignment: agent_index % 2 == 0 → attacker
 *                  agent_index % 2 == 1 → defender
 */
#define REWARD_OOB              (-1.0f)
#define REWARD_GRAB             (0.25f)
#define REWARD_CAPTURE          (1.0f)
#define REWARD_ATTACKER_CARRY   (0.02f)
#define REWARD_DEFENDER_GUARD   (0.005f)
#define REWARD_TAGGED_PENALTY   (-0.005f)

/**
 * compute_rewards — fills env->rewards[i] for each agent.
 *
 * Components:
 *   1. OOB penalty (sparse, on first crossing)
 *   2. Team grab / capture (sparse)
 *   3. Attacker carry bonus (dense) — only for attacker role
 *   4. Defender guard bonus (dense) — only for defender role
 *   5. Tagged per-step penalty (dense)
 */
static void compute_rewards(CTF *env) {
    /* --- Pre-compute: how many opponents are on each team's side (for dense only) --- */
    int opp_on_blue_side = 0;  /* red agents on blue side (x < scrimmage_x) */
    int opp_on_red_side  = 0;  /* blue agents on red side (x >= scrimmage_x) */
    for (int j = 0; j < NUM_AGENTS; j++) {
        Agent *aj = &env->agents[j];
        if (aj->oob || aj->is_tagged) continue;
        if (aj->team == TEAM_RED && aj->pos[0] < env->scrimmage_x)
            opp_on_blue_side++;
        if (aj->team == TEAM_BLUE && aj->pos[0] >= env->scrimmage_x)
            opp_on_red_side++;
    }

    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        float reward = 0.0f;

        /* ── 1. OOB penalty (on first step going OOB) ── */
        if (a->oob && !env->prev_oob[i])
            reward += REWARD_OOB;

        /* ── 2. Sparse: grabs and captures ── */
        for (int t = 0; t < 2; t++) {
            int new_grabs = env->grabs[t] - env->prev_grabs[t];
            if (new_grabs > 0)
                reward += (t == a->team)
                    ? REWARD_GRAB * new_grabs
                    : -REWARD_GRAB * new_grabs;

            int new_caps = env->score[t] - env->prev_score[t];
            if (new_caps > 0)
                reward += (t == a->team)
                    ? REWARD_CAPTURE * new_caps
                    : -REWARD_CAPTURE * new_caps;
        }

        /* ── 3, 4, 5. Dense reward shaping (only when use_dense_reward == 1) ── */
        if (env->use_dense_reward) {
            /* Role: even agent index within the env → attacker, odd → defender */
            int local_idx = i % 2;   /* 0 = attacker, 1 = defender per team pair */
            int is_attacker = (local_idx == 0);

            if (is_attacker) {
                /*
                 * Attacker carry bonus:
                 * Reward attacker for carrying the flag closer to home each step.
                 * This provides a dense progress signal instead of waiting for
                 * the full capture event.
                 */
                if (a->has_flag && !a->is_tagged && !a->oob) {
                    float dx = a->pos[0] - env->flag_home[a->team][0];
                    float dy = a->pos[1] - env->flag_home[a->team][1];
                    float dist_to_home = sqrtf(dx*dx + dy*dy);
                    float prev_dx = a->prev_pos[0] - env->flag_home[a->team][0];
                    float prev_dy = a->prev_pos[1] - env->flag_home[a->team][1];
                    float prev_dist = sqrtf(prev_dx*prev_dx + prev_dy*prev_dy);
                    /* Positive reward for getting closer to home */
                    float progress = (prev_dist - dist_to_home) / env->env_diag;
                    if (progress > 0.0f)
                        reward += REWARD_ATTACKER_CARRY * progress * 100.0f;
                }
            } else {
                /*
                 * Defender guard bonus:
                 * Reward defender for staying on own side when opponents invade.
                 * Encourages spatial specialization without hard-coding positions.
                 */
                int invaders = (a->team == TEAM_BLUE) ? opp_on_blue_side : opp_on_red_side;
                if (invaders > 0 && a->on_own_side && !a->oob)
                    reward += REWARD_DEFENDER_GUARD;
            }

            /* ── Tagged per-step penalty ── */
            if (a->is_tagged)
                reward += REWARD_TAGGED_PENALTY;
        }

        env->rewards[i] = reward;
        env->agent_returns[i] += reward;
    }
}

/* ─── Step ──────────────────────────────────────────────────────── */

static void c_step(CTF *env) {
    /* If already done, auto-reset */
    if (env->done) {
        /* Log episode */
        env->log.episode_return += env->agent_returns[0]; /* log agent_0 return */
        env->log.episode_length += env->current_time;
        env->log.blue_score += (float)env->score[TEAM_BLUE];
        env->log.red_score  += (float)env->score[TEAM_RED];
        env->log.n += 1.0f;
        c_reset(env);
        compute_obs(env);
        return;
    }

    /* Save prev state for reward computation */
    env->prev_score[TEAM_BLUE] = env->score[TEAM_BLUE];
    env->prev_score[TEAM_RED]  = env->score[TEAM_RED];
    env->prev_grabs[TEAM_BLUE] = env->grabs[TEAM_BLUE];
    env->prev_grabs[TEAM_RED]  = env->grabs[TEAM_RED];
    for (int i = 0; i < NUM_AGENTS; i++) {
        env->prev_oob[i] = env->agents[i].oob;
    }

    /* Save pre-step positions for reward shaping */
    float prev_positions[NUM_AGENTS][2];
    for (int i = 0; i < NUM_AGENTS; i++) {
        prev_positions[i][0] = env->agents[i].pos[0];
        prev_positions[i][1] = env->agents[i].pos[1];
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
        /* In play mode, keyboard overrides red team agents */
        int is_human = 0;
        if (env->human_override_enabled) {
            if (i == 2) {
                act = (env->human_action_1 >= 0 && env->human_action_1 < NUM_ACTIONS)
                      ? env->human_action_1 : NUM_ACTIONS - 1;
                is_human = 1;
            }
            if (i == 3) {
                act = (env->human_action_2 >= 0 && env->human_action_2 < NUM_ACTIONS)
                      ? env->human_action_2 : NUM_ACTIONS - 1;
                is_human = 1;
            }
        }
        if (act < 0 || act >= NUM_ACTIONS) act = NUM_ACTIONS - 1; /* default no-op */

        float speed_frac   = ACTION_MAP[act][0];
        float rel_heading  = ACTION_MAP[act][1];
        float desired_speed = speed_frac * env->max_speed;

        /* Negate heading for red agents to mirror left/right turns,
         * matching the bearing-negated observations.
         * Skip for human-controlled agents so keys feel natural. */
        if (a->team == TEAM_RED && !is_human)
            rel_heading = -rel_heading;

        /* If tagged, force agent to drive toward own flag home */
        if (a->is_tagged) {
            float dist_home, bear_home;
            mag_bearing_rel(a->pos[0], a->pos[1], a->heading,
                            env->flag_home[a->team][0], env->flag_home[a->team][1],
                            &dist_home, &bear_home);
            desired_speed = env->max_speed;
            rel_heading = bear_home;
        }

        /* If OOB, force agent toward center */
        if (a->oob) {
            /* Drive toward nearest in-bounds point */
            float tgt_x = clampf(a->pos[0], 1.0f, env->field_w - 1.0f);
            float tgt_y = clampf(a->pos[1], 1.0f, env->field_h - 1.0f);
            float dist_tgt, bear_tgt;
            mag_bearing_rel(a->pos[0], a->pos[1], a->heading,
                            tgt_x, tgt_y, &dist_tgt, &bear_tgt);
            desired_speed = env->oob_speed_frac * env->max_speed;
            rel_heading = bear_tgt;
        }

        /* Apply dynamics sim_speedup times */
        for (int s = 0; s < env->sim_speedup; s++) {
            move_agent(env, a, desired_speed, rel_heading);
        }
    }

    /* Advance time */
    env->current_time += (float)env->sim_speedup * env->dt;

    /* ── 3. Update on-side status ── */
    for (int i = 0; i < NUM_AGENTS; i++) {
        env->agents[i].on_own_side = check_on_side(env, &env->agents[i]);
    }

    /* ── 4. Check OOB ── */
    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        a->oob = (a->pos[0] <= 0 || a->pos[0] >= env->field_w ||
                  a->pos[1] <= 0 || a->pos[1] >= env->field_h) ? 1 : 0;

        if (a->oob) {
            a->is_tagged = 1;  /* tag_on_oob */
            if (a->has_flag) {
                a->has_flag = 0;
                int opp_team = 1 - a->team;
                env->flag_pos[opp_team][0] = env->flag_home[opp_team][0];
                env->flag_pos[opp_team][1] = env->flag_home[opp_team][1];
                env->flag_taken[opp_team] = 0;
            }
        }
    }

    /* ── 5. Flag pickups (shuffled order to avoid blue-first bias) ── */
    int pickup_order[NUM_AGENTS] = {0, 1, 2, 3};
    shuffle_agents(pickup_order, NUM_AGENTS);
    for (int ii = 0; ii < NUM_AGENTS; ii++) {
        int i = pickup_order[ii];
        Agent *a = &env->agents[i];
        int opp_team = 1 - a->team;
        if (a->has_flag || env->flag_taken[opp_team] || a->on_own_side || a->is_tagged || a->oob)
            continue;
        float dx = a->pos[0] - env->flag_pos[opp_team][0];
        float dy = a->pos[1] - env->flag_pos[opp_team][1];
        float dist = sqrtf(dx*dx + dy*dy);
        if (dist < env->catch_radius) {
            a->has_flag = 1;
            env->flag_taken[opp_team] = 1;
            env->flag_pos[opp_team][0] = a->pos[0];
            env->flag_pos[opp_team][1] = a->pos[1];
            env->grabs[a->team]++;
        }
    }

    /* ── 6. Tagging (shuffled order) ── */
    int tag_order[NUM_AGENTS] = {0, 1, 2, 3};
    shuffle_agents(tag_order, NUM_AGENTS);
    for (int ii = 0; ii < NUM_AGENTS; ii++) {
        int i = tag_order[ii];
        Agent *tagger = &env->agents[i];
        if (!tagger->on_own_side || tagger->oob || tagger->is_tagged)
            continue;
        if (tagger->tagging_cooldown < env->tagging_cooldown)
            continue;

        for (int j = 0; j < NUM_AGENTS; j++) {
            Agent *target = &env->agents[j];
            if (target->team == tagger->team) continue;
            if (target->on_own_side || target->is_tagged) continue;

            float dx = tagger->pos[0] - target->pos[0];
            float dy = tagger->pos[1] - target->pos[1];
            float dist = sqrtf(dx*dx + dy*dy);
            if (dist < env->catch_radius) {
                target->is_tagged = 1;
                if (target->has_flag) {
                    target->has_flag = 0;
                    int tagger_team = tagger->team;
                    env->flag_pos[tagger_team][0] = env->flag_home[tagger_team][0];
                    env->flag_pos[tagger_team][1] = env->flag_home[tagger_team][1];
                    env->flag_taken[tagger_team] = 0;
                }
                tagger->tagging_cooldown = 0.0f;
                break; /* one tag per cooldown recharge */
            }
        }
    }

    /* ── 7. Flag captures (shuffled order) ── */
    int cap_order[NUM_AGENTS] = {0, 1, 2, 3};
    shuffle_agents(cap_order, NUM_AGENTS);
    for (int ii = 0; ii < NUM_AGENTS; ii++) {
        int i = cap_order[ii];
        Agent *a = &env->agents[i];
        if (a->on_own_side && a->has_flag) {
            int opp_team = 1 - a->team;
            a->has_flag = 0;
            env->flag_pos[opp_team][0] = env->flag_home[opp_team][0];
            env->flag_pos[opp_team][1] = env->flag_home[opp_team][1];
            env->flag_taken[opp_team] = 0;
            env->score[a->team]++;
        }
    }

    /* ── 8. Untag (return to own flag home) ── */
    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        if (a->is_tagged) {
            float dx = a->pos[0] - env->flag_home[a->team][0];
            float dy = a->pos[1] - env->flag_home[a->team][1];
            float dist = sqrtf(dx*dx + dy*dy);
            if (dist < env->catch_radius) {
                a->is_tagged = 0;
            }
        }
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
    int terminated = 0;
    if (env->score[TEAM_BLUE] >= env->max_score || env->score[TEAM_RED] >= env->max_score) {
        terminated = 1;
    }
    if (env->current_time >= env->max_time) {
        terminated = 1;
    }

    /* ── 11. Compute terminals ── */
    if (terminated) {
        env->done = 1;
    }
    for (int i = 0; i < NUM_AGENTS; i++) {
        env->terminals[i] = terminated ? 1 : 0;
    }

    /* ── 12. Compute rewards ── */
    compute_rewards(env);

    /* ── 13. Compute observations ── */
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
    float scale;     /* pixels per meter */
    float offset_x, offset_y;
} Client;

static Client* make_client(CTF *env) {
    int target_w = 1280;
    int target_h = 720;
    float scale_x = (float)target_w / env->field_w;
    float scale_y = (float)target_h / env->field_h;
    float scale = (scale_x < scale_y) ? scale_x : scale_y;
    scale *= 0.9f; /* margin */
    int sw = (int)(env->field_w * scale) + 80;
    int sh = (int)(env->field_h * scale) + 80;
    float ox = (sw - env->field_w * scale) / 2.0f;
    float oy = (sh - env->field_h * scale) / 2.0f;

    Client *c = (Client*)malloc(sizeof(Client));
    c->screen_w = sw;
    c->screen_h = sh;
    c->scale = scale;
    c->offset_x = ox;
    c->offset_y = oy;

    InitWindow(sw, sh, "PufferLib CTF");
    SetTargetFPS(30);
    return c;
}

/* Convert field coordinates to screen coordinates */
static inline int sx(Client *c, float fx) { return (int)(c->offset_x + fx * c->scale); }
static inline int sy(Client *c, CTF *env, float fy) { return (int)(c->offset_y + (env->field_h - fy) * c->scale); }

static void c_render(CTF *env) {
    if (env->client == NULL) {
        env->client = make_client(env);
    }
    Client *c = env->client;

    /* Keyboard input for human control */
    env->human_action_1 = -1;   /* no key pressed this frame */
    env->human_action_2 = -1;
    if (IsKeyDown(KEY_ESCAPE)) {
        exit(0);
    }
    /* SPACE toggles human override on/off */
    if (IsKeyPressed(KEY_SPACE)) {
        env->human_override_enabled = !env->human_override_enabled;
    }

    if (env->human_override_enabled) {
        /* Arrow keys → agent 2 (red) */
        int up_1    = IsKeyDown(KEY_UP);
        int down_1  = IsKeyDown(KEY_DOWN);
        int left_1  = IsKeyDown(KEY_LEFT);
        int right_1 = IsKeyDown(KEY_RIGHT);

        if (up_1 && !down_1 && !left_1 && !right_1) env->human_action_1 = 4;
        else if (up_1 && right_1) env->human_action_1 = 3;
        else if (right_1 && !up_1 && !down_1) env->human_action_1 = 2;
        else if (down_1 && right_1) env->human_action_1 = 1;
        else if (down_1 && !left_1 && !right_1) env->human_action_1 = 0;
        else if (down_1 && left_1) env->human_action_1 = 7;
        else if (left_1 && !up_1 && !down_1) env->human_action_1 = 6;
        else if (up_1 && left_1) env->human_action_1 = 5;

        /* WASD → agent 3 (red) */
        int up_2    = IsKeyDown(KEY_W);
        int down_2  = IsKeyDown(KEY_S);
        int left_2  = IsKeyDown(KEY_A);
        int right_2 = IsKeyDown(KEY_D);

        if (up_2 && !down_2 && !left_2 && !right_2) env->human_action_2 = 4;
        else if (up_2 && right_2) env->human_action_2 = 3;
        else if (right_2 && !up_2 && !down_2) env->human_action_2 = 2;
        else if (down_2 && right_2) env->human_action_2 = 1;
        else if (down_2 && !left_2 && !right_2) env->human_action_2 = 0;
        else if (down_2 && left_2) env->human_action_2 = 7;
        else if (left_2 && !up_2 && !down_2) env->human_action_2 = 6;
        else if (up_2 && left_2) env->human_action_2 = 5;
    }

    /* Drawing */
    BeginDrawing();
    ClearBackground((Color){6, 24, 24, 255});

    /* Field background */
    int fx0 = sx(c, 0), fy0 = sy(c, env, env->field_h);
    int fw = (int)(env->field_w * c->scale);
    int fh = (int)(env->field_h * c->scale);
    DrawRectangle(fx0, fy0, fw, fh, (Color){30, 60, 30, 255});

    /* Blue half */
    DrawRectangle(fx0, fy0, fw/2, fh, (Color){20, 40, 70, 128});
    /* Red half */
    DrawRectangle(fx0 + fw/2, fy0, fw/2, fh, (Color){70, 30, 30, 128});

    /* Scrimmage line */
    int scrim_sx = sx(c, env->scrimmage_x);
    DrawLine(scrim_sx, sy(c, env, 0), scrim_sx, sy(c, env, env->field_h), WHITE);

    /* Flags */
    for (int t = 0; t < 2; t++) {
        Color fc = (t == TEAM_BLUE) ? (Color){0, 100, 255, 255} : (Color){255, 50, 50, 255};
        int flag_sx = sx(c, env->flag_pos[t][0]);
        int flag_sy = sy(c, env, env->flag_pos[t][1]);
        /* Draw flag as a triangle */
        DrawTriangle(
            (Vector2){flag_sx, flag_sy - 12},
            (Vector2){flag_sx - 8, flag_sy + 8},
            (Vector2){flag_sx + 8, flag_sy + 8},
            fc
        );
        /* Flag home circle (outline) */
        int home_sx = sx(c, env->flag_home[t][0]);
        int home_sy = sy(c, env, env->flag_home[t][1]);
        DrawCircleLines(home_sx, home_sy, env->catch_radius * c->scale, fc);
    }

    /* Agents */
    Color agent_colors[NUM_AGENTS];
    agent_colors[0] = (Color){50, 150, 255, 255};   /* Blue 0 (human) */
    agent_colors[1] = (Color){100, 180, 255, 255};   /* Blue 1 */
    agent_colors[2] = (Color){255, 80, 80, 255};     /* Red 0 */
    agent_colors[3] = (Color){255, 140, 100, 255};   /* Red 1 */

    for (int i = 0; i < NUM_AGENTS; i++) {
        Agent *a = &env->agents[i];
        int ax = sx(c, a->pos[0]);
        int ay = sy(c, env, a->pos[1]);
        float r = 2.0f * c->scale; /* agent_radius = 2m */
        if (r < 5) r = 5;

        Color col = agent_colors[i];

        /* Tagged: draw X over agent */
        if (a->is_tagged) {
            col.a = 128;
        }

        DrawCircle(ax, ay, (int)r, col);

        /* Heading indicator */
        float hdg_rad = deg2rad(a->heading);
        int tip_x = ax + (int)(sinf(hdg_rad) * r * 2.0f);
        int tip_y = ay - (int)(cosf(hdg_rad) * r * 2.0f);
        DrawLine(ax, ay, tip_x, tip_y, WHITE);

        /* Has flag indicator */
        if (a->has_flag) {
            DrawCircle(ax, ay, (int)(r * 0.5f), YELLOW);
        }

        /* Agent label */
        char label[16];
        snprintf(label, sizeof(label), "%d", i);
        DrawText(label, ax - 4, ay - (int)r - 14, 12, WHITE);

        /* Tagged X */
        if (a->is_tagged) {
            Color tag_color = (Color){230, 41, 55, 255};
            DrawLine(ax - (int)r, ay - (int)r, ax + (int)r, ay + (int)r, tag_color);
            DrawLine(ax - (int)r, ay + (int)r, ax + (int)r, ay - (int)r, tag_color);
        }
    }

    /* HUD */
    char hud[128];
    snprintf(hud, sizeof(hud), "Blue %d - %d Red  |  Time: %.0f / %.0f",
             env->score[TEAM_BLUE], env->score[TEAM_RED], env->current_time, env->max_time);
    DrawText(hud, 10, 10, 20, WHITE);

    char status[128];
    snprintf(status, sizeof(status),
             "Override: %s (SPACE)  |  Arrows/WASD: red agents  |  ESC: quit",
             env->human_override_enabled ? "ON " : "OFF");
    DrawText(status, 10, sy(c, env, 0) + 20, 14,
             env->human_override_enabled ? GREEN : GRAY);

    EndDrawing();
}

#endif /* CTF_H */
