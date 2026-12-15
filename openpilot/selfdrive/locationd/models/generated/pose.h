#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_2169963347835767248);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_8717741372568958082);
void pose_H_mod_fun(double *state, double *out_4552675984873656925);
void pose_f_fun(double *state, double dt, double *out_797316175315009189);
void pose_F_fun(double *state, double dt, double *out_8851536651187644350);
void pose_h_4(double *state, double *unused, double *out_7492665059917478828);
void pose_H_4(double *state, double *unused, double *out_551349039793705221);
void pose_h_10(double *state, double *unused, double *out_6008892163147424451);
void pose_H_10(double *state, double *unused, double *out_2003727754766761951);
void pose_h_13(double *state, double *unused, double *out_1957214797422680194);
void pose_H_13(double *state, double *unused, double *out_8161980248110406150);
void pose_h_14(double *state, double *unused, double *out_7138668061445931323);
void pose_H_14(double *state, double *unused, double *out_4514589896133189750);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}