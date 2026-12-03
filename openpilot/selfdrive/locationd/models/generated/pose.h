#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_2733090674691635033);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_4824945243742134);
void pose_H_mod_fun(double *state, double *out_4568817892774934664);
void pose_f_fun(double *state, double dt, double *out_86357426592023282);
void pose_F_fun(double *state, double dt, double *out_2773089758876236815);
void pose_h_4(double *state, double *unused, double *out_5072321414203317624);
void pose_H_4(double *state, double *unused, double *out_7576438927050101100);
void pose_h_10(double *state, double *unused, double *out_8806213563993108117);
void pose_H_10(double *state, double *unused, double *out_5420184309961241813);
void pose_h_13(double *state, double *unused, double *out_7542667669284609753);
void pose_H_13(double *state, double *unused, double *out_3259673938342749587);
void pose_h_14(double *state, double *unused, double *out_6018915235607293434);
void pose_H_14(double *state, double *unused, double *out_4493650494754728804);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}