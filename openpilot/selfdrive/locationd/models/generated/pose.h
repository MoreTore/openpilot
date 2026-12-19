#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_707919179412226572);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_1489142148611298393);
void pose_H_mod_fun(double *state, double *out_8140316963657787911);
void pose_f_fun(double *state, double dt, double *out_5672950649596249416);
void pose_F_fun(double *state, double dt, double *out_3569578250079638783);
void pose_h_4(double *state, double *unused, double *out_3564816223901196973);
void pose_H_4(double *state, double *unused, double *out_2987798578618707176);
void pose_h_10(double *state, double *unused, double *out_2353847136483614617);
void pose_H_10(double *state, double *unused, double *out_8424175728743766115);
void pose_h_13(double *state, double *unused, double *out_2079557723964882202);
void pose_H_13(double *state, double *unused, double *out_224475246713625625);
void pose_h_14(double *state, double *unused, double *out_3236828849086403441);
void pose_H_14(double *state, double *unused, double *out_975442277720777353);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}