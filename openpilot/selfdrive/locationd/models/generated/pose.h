#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_2525054476995030214);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_3524379171995049040);
void pose_H_mod_fun(double *state, double *out_5998515527166999222);
void pose_f_fun(double *state, double dt, double *out_1540423318167925700);
void pose_F_fun(double *state, double dt, double *out_3981966771709234907);
void pose_h_4(double *state, double *unused, double *out_192795718153199337);
void pose_H_4(double *state, double *unused, double *out_6600146739790593673);
void pose_h_10(double *state, double *unused, double *out_4476636880714142997);
void pose_H_10(double *state, double *unused, double *out_4705614041147092491);
void pose_h_13(double *state, double *unused, double *out_8191018793011151099);
void pose_H_13(double *state, double *unused, double *out_8634323508586625142);
void pose_h_14(double *state, double *unused, double *out_6346125666240629171);
void pose_H_14(double *state, double *unused, double *out_7883356477579473414);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}