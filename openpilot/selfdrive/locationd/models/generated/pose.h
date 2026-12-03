#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_4320987662340207166);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_1065439559370965758);
void pose_H_mod_fun(double *state, double *out_6418326397125127219);
void pose_f_fun(double *state, double dt, double *out_2816120773590946091);
void pose_F_fun(double *state, double dt, double *out_5629121875171356024);
void pose_h_4(double *state, double *unused, double *out_7470514158210035363);
void pose_H_4(double *state, double *unused, double *out_2447401617416026467);
void pose_h_10(double *state, double *unused, double *out_8680450913485215545);
void pose_H_10(double *state, double *unused, double *out_7860514953881531429);
void pose_h_13(double *state, double *unused, double *out_9067528420830316117);
void pose_H_13(double *state, double *unused, double *out_764872207916306334);
void pose_h_14(double *state, double *unused, double *out_3639972959308839950);
void pose_H_14(double *state, double *unused, double *out_1515839238923458062);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}